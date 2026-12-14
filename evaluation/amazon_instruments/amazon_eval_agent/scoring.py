"""Rating scoring for real ``simulation_run.v1`` runs and prediction files.

Inputs
------

- **Labels** (held-out targets), JSON Lines, one object per example::

      {"example_id": "task-0000", "stars": 2,
       "task_index": 0, "context_sha256": "<64 hex>"}

  ``example_id`` and integer ``stars`` (1..5) are required. ``task_index`` and
  ``context_sha256`` are required only when a ``simulation_run.v1`` artifact is
  scored against the labels.

- **simulation_run.v1 artifact** (a file, or a directory that contains
  ``simulation_run.v1.json``). It is parsed by the strict canonical reader in
  :mod:`amazon_eval_agent.contracts.simulation_run_v1`; an invalid artifact is
  never scored. Records carry no example id, so each record is aligned to a
  label by ``task_index`` and the label's ``context_sha256`` must equal the
  record's exactly. Any mismatch, unknown task or duplicate stops scoring.

- **Prediction file**, JSON Lines. Each row is either
  ``{"example_id": ..., "prediction": {"status": ..., "stars": ..., "review": ...}}``
  (the row shape written by the separate 4B pilot batch tool) or the flat form
  ``{"example_id": ..., "status": ..., "stars": ..., "review": ...}``. Rows are
  aligned to labels by exact ``example_id``; unknown or duplicate ids stop
  scoring.

Metrics (all over the label set as the denominator unless stated)
------------------------------------------------------------------

- ``rating_coverage``: share of labels that received a numeric 1..5 rating.
  Refused/failed/missing predictions are not scored and are never turned into
  a zero error.
- ``mae``, ``rmse``, ``mean_signed_bias`` (prediction minus label),
  ``exact_accuracy`` (prediction rounded half up equals the label) and
  ``within_one_accuracy``: computed over the scored subset only, so always
  read them together with ``rating_coverage``.
- ``review_nonempty_rate``: share of labels whose prediction has a non-empty
  review string. This is the only review-side number reported; it says the
  text exists, not that it is good. No text-similarity or quality metric is
  computed here.
- ``paired``: when two or more inputs are scored together, MAE/RMSE/exact
  accuracy are also reported on the example ids that every input scored, so a
  system cannot look better only by skipping hard examples.

Nothing here verifies that a real model produced the predictions: a
``source.kind`` of ``real_model_declared`` remains a declaration.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contracts.simulation_run_v1 import SCHEMA_VERSION, validate_payload

ARTIFACT_FILENAME = "simulation_run.v1.json"
MAX_INPUT_BYTES = 16 * 1024 * 1024
SCORE_SCHEMA = "rating_score.v1"


class ScoringError(ValueError):
    """Safe, categorized scoring failure (stable code, no field values)."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class Label:
    example_id: str
    stars: int
    task_index: int | None = None
    context_sha256: str | None = None


@dataclass
class ScoredInput:
    """Per-example predictions aligned to label ids."""

    name: str
    kind: str
    alignment: str
    # example_id -> (status, stars or None, review or None)
    predictions: dict[str, tuple[str, float | None, str | None]] = field(
        default_factory=dict
    )
    declared_source_kind: str | None = None


def _read_bytes(path: Path) -> bytes:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ScoringError("input_unavailable") from exc
    if size > MAX_INPUT_BYTES:
        raise ScoringError("input_too_large")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ScoringError("input_unavailable") from exc


def _read_jsonl(path: Path, what: str) -> list[dict[str, Any]]:
    try:
        text = _read_bytes(path).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ScoringError(f"{what}_encoding_error") from exc
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line, parse_constant=_reject_constant)
        except ValueError as exc:
            raise ScoringError(f"{what}_invalid_json") from exc
        if not isinstance(row, dict):
            raise ScoringError(f"{what}_row_not_object")
        rows.append(row)
    return rows


def _reject_constant(_name: str) -> Any:
    raise ValueError("non-finite constant")


def _is_star_label(value: Any) -> bool:
    return type(value) is int and 1 <= value <= 5


def _numeric_star(value: Any) -> float | None:
    if type(value) is int and 1 <= value <= 5:
        return float(value)
    if type(value) is float and math.isfinite(value) and 1.0 <= value <= 5.0:
        return value
    return None


def load_labels(path: str | Path) -> dict[str, Label]:
    labels: dict[str, Label] = {}
    for row in _read_jsonl(Path(path), "labels"):
        example_id = row.get("example_id")
        if not isinstance(example_id, str) or not example_id:
            raise ScoringError("label_example_id_invalid")
        if example_id in labels:
            raise ScoringError("label_example_id_duplicate")
        if not _is_star_label(row.get("stars")):
            raise ScoringError("label_stars_invalid")
        task_index = row.get("task_index")
        if task_index is not None and type(task_index) is not int:
            raise ScoringError("label_task_index_invalid")
        context = row.get("context_sha256")
        if context is not None and not isinstance(context, str):
            raise ScoringError("label_context_invalid")
        labels[example_id] = Label(example_id, row["stars"], task_index, context)
    if not labels:
        raise ScoringError("labels_empty")
    return labels


def load_simulation_run(
    path: str | Path, labels: Mapping[str, Label], name: str
) -> ScoredInput:
    target = Path(path)
    if target.is_dir():
        target = target / ARTIFACT_FILENAME
    validation = validate_payload(_read_bytes(target))
    if not validation.valid or validation.document is None:
        raise ScoringError("simulation_run_invalid:" + ",".join(validation.errors))
    by_task: dict[int, Label] = {}
    for label in labels.values():
        if label.task_index is None or label.context_sha256 is None:
            raise ScoringError("labels_lack_task_alignment_fields")
        if label.task_index in by_task:
            raise ScoringError("label_task_index_duplicate")
        by_task[label.task_index] = label
    scored = ScoredInput(
        name=name,
        kind=SCHEMA_VERSION,
        alignment="task_index+context_sha256",
        declared_source_kind=validation.document.source_kind,
    )
    for record in validation.document.records:
        label = by_task.get(record["task_index"])
        if label is None:
            raise ScoringError("record_without_label")
        if label.context_sha256 != record["context_sha256"]:
            raise ScoringError("record_context_mismatch")
        stars = _numeric_star(record["stars"])
        scored.predictions[label.example_id] = (
            record["status"],
            stars,
            record["review"],
        )
    return scored


def load_predictions(
    path: str | Path, labels: Mapping[str, Label], name: str
) -> ScoredInput:
    scored = ScoredInput(name=name, kind="predictions_jsonl", alignment="exact_example_id")
    for row in _read_jsonl(Path(path), "predictions"):
        example_id = row.get("example_id")
        if not isinstance(example_id, str) or not example_id:
            raise ScoringError("prediction_example_id_invalid")
        if example_id not in labels:
            raise ScoringError("prediction_unknown_example_id")
        if example_id in scored.predictions:
            raise ScoringError("prediction_example_id_duplicate")
        body = row.get("prediction", row)
        if not isinstance(body, dict):
            raise ScoringError("prediction_not_object")
        stars_value = body.get("stars")
        stars = _numeric_star(stars_value)
        if stars_value is not None and stars is None:
            raise ScoringError("prediction_stars_invalid")
        review = body.get("review")
        if review is not None and not isinstance(review, str):
            raise ScoringError("prediction_review_invalid")
        status = body.get("status")
        status = status if isinstance(status, str) and status else "unspecified"
        scored.predictions[example_id] = (status, stars, review)
    return scored


def load_input(
    path: str | Path, labels: Mapping[str, Label], name: str
) -> ScoredInput:
    target = Path(path)
    if target.is_dir() or target.suffix == ".json":
        return load_simulation_run(target, labels, name)
    return load_predictions(target, labels, name)


def _round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def _error_metrics(errors: Sequence[float], exact: Sequence[bool]) -> dict[str, Any]:
    n = len(errors)
    if not n:
        return {
            "n": 0,
            "mae": None,
            "rmse": None,
            "mean_signed_bias": None,
            "exact_accuracy": None,
            "within_one_accuracy": None,
        }
    return {
        "n": n,
        "mae": sum(abs(e) for e in errors) / n,
        "rmse": math.sqrt(sum(e * e for e in errors) / n),
        "mean_signed_bias": sum(errors) / n,
        "exact_accuracy": sum(exact) / n,
        "within_one_accuracy": sum(abs(e) <= 1.0 for e in errors) / n,
    }


def _errors_for(
    scored: ScoredInput, labels: Mapping[str, Label], ids: Sequence[str]
) -> tuple[list[float], list[bool]]:
    errors: list[float] = []
    exact: list[bool] = []
    for example_id in ids:
        stars = scored.predictions[example_id][1]
        assert stars is not None
        target = labels[example_id].stars
        errors.append(stars - target)
        exact.append(_round_half_up(stars) == target)
    return errors, exact


def score_input(scored: ScoredInput, labels: Mapping[str, Label]) -> dict[str, Any]:
    total = len(labels)
    status_counts: dict[str, int] = {}
    rated_ids: list[str] = []
    review_nonempty = 0
    for example_id in sorted(labels):
        prediction = scored.predictions.get(example_id)
        if prediction is None:
            status_counts["missing"] = status_counts.get("missing", 0) + 1
            continue
        status, stars, review = prediction
        status_counts[status] = status_counts.get(status, 0) + 1
        if stars is not None:
            rated_ids.append(example_id)
        if isinstance(review, str) and review.strip():
            review_nonempty += 1
    errors, exact = _errors_for(scored, labels, rated_ids)
    result: dict[str, Any] = {
        "name": scored.name,
        "input_kind": scored.kind,
        "id_alignment": scored.alignment,
        "label_count": total,
        "prediction_count": len(scored.predictions),
        "missing_prediction_count": total - len(scored.predictions),
        "rated_count": len(rated_ids),
        "rating_coverage": len(rated_ids) / total,
        "review_nonempty_rate": review_nonempty / total,
        "status_counts": dict(sorted(status_counts.items())),
    }
    result.update({k: v for k, v in _error_metrics(errors, exact).items() if k != "n"})
    if scored.declared_source_kind is not None:
        result["declared_source_kind"] = scored.declared_source_kind
    return result


def score_inputs(
    inputs: Sequence[ScoredInput], labels: Mapping[str, Label]
) -> dict[str, Any]:
    names = [item.name for item in inputs]
    if len(set(names)) != len(names):
        raise ScoringError("duplicate_input_name")
    report: dict[str, Any] = {
        "schema": SCORE_SCHEMA,
        "label_count": len(labels),
        "systems": [score_input(item, labels) for item in inputs],
        "notes": [
            "error metrics use only rated examples; read them with rating_coverage",
            "review_nonempty_rate only checks that review text exists",
            "a declared source kind is not evidence that a real model ran",
        ],
    }
    if len(inputs) >= 2:
        common = sorted(
            example_id
            for example_id in labels
            if all(
                example_id in item.predictions
                and item.predictions[example_id][1] is not None
                for item in inputs
            )
        )
        paired: dict[str, Any] = {"common_rated_count": len(common), "systems": {}}
        for item in inputs:
            errors, exact = _errors_for(item, labels, common)
            metrics = _error_metrics(errors, exact)
            paired["systems"][item.name] = {
                key: metrics[key] for key in ("mae", "rmse", "exact_accuracy")
            }
        report["paired_on_common_examples"] = paired
    return report


def _fmt(value: Any, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    if percent:
        return f"{value:.0%}"
    return f"{value:.3f}"


def format_table(report: Mapping[str, Any]) -> str:
    lines = [
        "| system | labels | rated | coverage | MAE | RMSE | exact acc | within 1 | bias | review non-empty |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["systems"]:
        lines.append(
            f"| {row['name']} | {row['label_count']} | {row['rated_count']} | "
            f"{_fmt(row['rating_coverage'], True)} | {_fmt(row['mae'])} | "
            f"{_fmt(row['rmse'])} | {_fmt(row['exact_accuracy'], True)} | "
            f"{_fmt(row['within_one_accuracy'], True)} | "
            f"{_fmt(row['mean_signed_bias'])} | "
            f"{_fmt(row['review_nonempty_rate'], True)} |"
        )
    paired = report.get("paired_on_common_examples")
    if paired is not None:
        lines.append("")
        lines.append(
            f"Paired on the {paired['common_rated_count']} examples every system rated:"
        )
        for name, metrics in paired["systems"].items():
            lines.append(
                f"- {name}: MAE {_fmt(metrics['mae'])}, RMSE {_fmt(metrics['rmse'])}, "
                f"exact acc {_fmt(metrics['exact_accuracy'], True)}"
            )
    lines.append("")
    lines.append(
        "Status counts: "
        + "; ".join(
            f"{row['name']}: "
            + ", ".join(f"{k}={v}" for k, v in row["status_counts"].items())
            for row in report["systems"]
        )
    )
    return "\n".join(lines)
