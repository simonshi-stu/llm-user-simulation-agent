"""Tests for rating scoring of simulation_run.v1 runs and prediction files."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from amazon_eval_agent.cli import main
from amazon_eval_agent.scoring import (
    ScoringError,
    load_input,
    load_labels,
    score_inputs,
)
from tests import helpers

CTX0 = "0" * 64
CTX1 = "1" * 64
CTX2 = "2" * 64


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return path


def _labels(tmp_path: Path) -> Path:
    return _jsonl(
        tmp_path / "labels.jsonl",
        [
            {"example_id": "e0", "stars": 2, "task_index": 0, "context_sha256": CTX0},
            {"example_id": "e1", "stars": 5, "task_index": 1, "context_sha256": CTX1},
            {"example_id": "e2", "stars": 4, "task_index": 2, "context_sha256": CTX2},
        ],
    )


def _run(tmp_path: Path, records: list[dict]) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "simulation_run.v1.json").write_bytes(
        helpers.payload_bytes(helpers.artifact(records))
    )
    return run_dir


def _three_records() -> list[dict]:
    return [
        helpers.success_record(task_index=0, execution_order=0, context_sha256=CTX0, stars=4),
        helpers.success_record(task_index=1, execution_order=1, context_sha256=CTX1, stars=5),
        helpers.refused_record(task_index=2, execution_order=2, context_sha256=CTX2),
    ]


def test_simulation_run_scored_by_task_and_context(tmp_path: Path) -> None:
    labels = load_labels(_labels(tmp_path))
    scored = load_input(_run(tmp_path, _three_records()), labels, "model")
    report = score_inputs([scored], labels)
    row = report["systems"][0]
    assert row["id_alignment"] == "task_index+context_sha256"
    assert row["rated_count"] == 2
    assert row["rating_coverage"] == pytest.approx(2 / 3)
    assert row["mae"] == pytest.approx(1.0)  # errors +2, 0
    assert row["rmse"] == pytest.approx(math.sqrt(2.0))
    assert row["exact_accuracy"] == pytest.approx(0.5)
    assert row["within_one_accuracy"] == pytest.approx(0.5)
    assert row["mean_signed_bias"] == pytest.approx(1.0)
    assert row["review_nonempty_rate"] == pytest.approx(2 / 3)
    assert row["status_counts"] == {"refused": 1, "success": 2}


def test_context_mismatch_stops_scoring(tmp_path: Path) -> None:
    labels = load_labels(_labels(tmp_path))
    records = _three_records()
    records[1]["context_sha256"] = "f" * 64
    with pytest.raises(ScoringError) as exc:
        load_input(_run(tmp_path, records), labels, "model")
    assert exc.value.code == "record_context_mismatch"


def test_invalid_artifact_is_never_scored(tmp_path: Path) -> None:
    labels = load_labels(_labels(tmp_path))
    records = _three_records()
    records[0]["stars"] = 9
    with pytest.raises(ScoringError) as exc:
        load_input(_run(tmp_path, records), labels, "model")
    assert exc.value.code.startswith("simulation_run_invalid:")


def test_predictions_file_pilot_shape_and_paired_metrics(tmp_path: Path) -> None:
    labels_path = _labels(tmp_path)
    labels = load_labels(labels_path)
    preds = _jsonl(
        tmp_path / "p.jsonl",
        [
            {"example_id": "e0", "prediction": {"status": "ok", "stars": 2, "review": "fine"}},
            {"example_id": "e1", "prediction": {"status": "failed", "stars": None, "review": None}},
            {"example_id": "e2", "stars": 3.5, "review": ""},
        ],
    )
    model = load_input(_run(tmp_path, _three_records()), labels, "model")
    other = load_input(preds, labels, "other")
    report = score_inputs([model, other], labels)
    other_row = report["systems"][1]
    assert other_row["id_alignment"] == "exact_example_id"
    assert other_row["rated_count"] == 2
    assert other_row["exact_accuracy"] == pytest.approx(1.0)  # 3.5 rounds half up to 4
    assert other_row["review_nonempty_rate"] == pytest.approx(1 / 3)
    paired = report["paired_on_common_examples"]
    assert paired["common_rated_count"] == 1  # only e0 rated by both
    assert paired["systems"]["model"]["mae"] == pytest.approx(2.0)
    assert paired["systems"]["other"]["mae"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "rows,code",
    [
        ([{"example_id": "zz", "stars": 3}], "prediction_unknown_example_id"),
        ([{"example_id": "e0", "stars": 3}, {"example_id": "e0", "stars": 3}],
         "prediction_example_id_duplicate"),
        ([{"example_id": "e0", "stars": 6}], "prediction_stars_invalid"),
        ([{"example_id": "e0", "stars": True}], "prediction_stars_invalid"),
    ],
)
def test_prediction_alignment_errors(tmp_path: Path, rows, code) -> None:
    labels = load_labels(_labels(tmp_path))
    with pytest.raises(ScoringError) as exc:
        load_input(_jsonl(tmp_path / "p.jsonl", rows), labels, "p")
    assert exc.value.code == code


def test_cli_score_prints_table_and_writes_report(tmp_path: Path, capsys) -> None:
    labels = _labels(tmp_path)
    run_dir = _run(tmp_path, _three_records())
    output = tmp_path / "score.json"
    code = main(
        ["score", "--labels", str(labels), "--input", f"model={run_dir}",
         "--output", str(output)]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "| model | 3 | 2 | 67% | 1.000 | 1.414 | 50% | 50% | 1.000 | 67% |" in out
    assert json.loads(output.read_text("utf-8"))["schema"] == "rating_score.v1"


def test_cli_score_reports_safe_error(tmp_path: Path, capsys) -> None:
    labels = _labels(tmp_path)
    code = main(["score", "--labels", str(labels), "--input", "no-equals-sign"])
    assert code == 2
    assert "score failed: input_spec_invalid" in capsys.readouterr().err
