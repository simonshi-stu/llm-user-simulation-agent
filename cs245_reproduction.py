"""Leakage-safe CS245 user-simulation and recommendation reproduction harness.

The fixture backend is intentionally deterministic and exists only to validate
data contracts, prompts, parsing, and metrics without claiming model quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HARNESS_VERSION = "cs245-reproduction-harness-v2"
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
USER_DIRECT_PROMPT_VERSION = "cs245.user.direct.v1"
USER_REFLECT_PROMPT_VERSION = "cs245.user.reflect.v1"
REC_PROMPT_VERSIONS = {
    "direct": "cs245.rec.direct.v1",
    "batch_score": "cs245.rec.batch-score-5.v1",
    "friend": "cs245.rec.friend.v1",
}
REFERENCE_REVISION = "4f295742bb6fc83672bba7e5c45838959ac90326"
AMAZON_BASELINE_ID = "deterministic-token-affinity-v1"
AMAZON_SCORING_SPEC_VERSION = "cs245.amazon.rec.token-affinity.v1"
AMAZON_CANDIDATE_COUNT = 20
FORBIDDEN_CONTEXT_KEYS = {
    "actual_rating",
    "actual_review",
    "actual_stars",
    "answer",
    "ground_truth",
    "groundtruth",
    "label",
    "target_rating",
    "target_review",
    "target_stars",
}
TOKEN_RE = re.compile(r"[a-z0-9]+")


class ContractError(ValueError):
    """Raised when input, output, or evaluation contracts are violated."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    return _sha256_bytes(_canonical_json(value).encode("utf-8"))


def _parse_time(value: Any) -> float:
    if isinstance(value, bool):
        raise ContractError("timestamp_boolean")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ContractError("timestamp_non_finite")
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        if not text:
            raise ContractError("timestamp_empty")
        try:
            return datetime.fromisoformat(text).timestamp()
        except ValueError as exc:
            raise ContractError("timestamp_invalid") from exc
    raise ContractError("timestamp_invalid_type")


def _walk_forbidden_keys(value: Any, path: str = "item_context") -> None:
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key).strip().lower()
            if key in FORBIDDEN_CONTEXT_KEYS or key in {"rating", "review", "stars"}:
                raise ContractError(f"target_leakage_key:{path}.{raw_key}")
            _walk_forbidden_keys(child, f"{path}.{raw_key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _walk_forbidden_keys(child, f"{path}[{index}]")


def validate_user_example(example: Mapping[str, Any]) -> None:
    required = {"task_id", "user_id", "target_timestamp", "history", "item_context"}
    missing = sorted(required - set(example))
    if missing:
        raise ContractError(f"missing_fields:{','.join(missing)}")
    target_time = _parse_time(example["target_timestamp"])
    history = example["history"]
    if not isinstance(history, list) or not history:
        raise ContractError("history_missing")
    for index, event in enumerate(history):
        if not isinstance(event, Mapping):
            raise ContractError(f"history_not_object:{index}")
        event_time = _parse_time(event.get("timestamp"))
        if event_time >= target_time:
            raise ContractError(f"history_not_strictly_prior:{index}")
        stars = event.get("stars")
        if isinstance(stars, bool) or not isinstance(stars, (int, float)):
            raise ContractError(f"history_stars_invalid:{index}")
        if float(stars) < 1 or float(stars) > 5:
            raise ContractError(f"history_stars_out_of_range:{index}")
        if not isinstance(event.get("review"), str):
            raise ContractError(f"history_review_invalid:{index}")
    item_context = example["item_context"]
    if not isinstance(item_context, Mapping):
        raise ContractError("item_context_not_object")
    _walk_forbidden_keys(item_context)


def validate_user_output(output: Mapping[str, Any]) -> None:
    if set(output) != {"stars", "review"}:
        raise ContractError("user_output_fields")
    stars = output["stars"]
    if isinstance(stars, bool) or not isinstance(stars, int) or not 1 <= stars <= 5:
        raise ContractError("user_output_stars")
    review = output["review"]
    if not isinstance(review, str) or not review.strip():
        raise ContractError("user_output_review")


def _tokens(value: Any) -> list[str]:
    if isinstance(value, str):
        return TOKEN_RE.findall(value.lower())
    if isinstance(value, Mapping):
        result: list[str] = []
        for key in sorted(value):
            result.extend(_tokens(value[key]))
        return result
    if isinstance(value, list):
        result = []
        for item in value:
            result.extend(_tokens(item))
        return result
    return []


def _round_star(value: float) -> int:
    return max(1, min(5, math.floor(value + 0.5)))


def build_user_prompt(example: Mapping[str, Any], mode: str) -> str:
    validate_user_example(example)
    if mode not in {"direct", "reflect"}:
        raise ContractError(f"unknown_user_mode:{mode}")
    version = USER_DIRECT_PROMPT_VERSION if mode == "direct" else USER_REFLECT_PROMPT_VERSION
    history = [
        {
            "timestamp": event["timestamp"],
            "stars": event["stars"],
            "review": event["review"],
            "item": event.get("item", {}),
        }
        for event in example["history"]
    ]
    instruction = (
        "Predict once from strictly prior history."
        if mode == "direct"
        else "Revise a direct prediction only for consistency with the prior-history profile and item context."
    )
    return "\n".join(
        [
            f"PROMPT_VERSION={version}",
            f"MODEL={MODEL_ID}@{MODEL_REVISION}",
            instruction,
            "Never use a target rating or target review.",
            f"HISTORY={_canonical_json(history)}",
            f"ITEM_CONTEXT={_canonical_json(example['item_context'])}",
            'Return JSON with exactly {"stars": integer 1..5, "review": non-empty string}.',
        ]
    )


def fixture_user_predict(example: Mapping[str, Any], mode: str) -> dict[str, Any]:
    """Deterministic fixture predictor using prior history and item context only."""

    build_user_prompt(example, mode)
    history = example["history"]
    mean_stars = sum(float(event["stars"]) for event in history) / len(history)
    direct_star = _round_star(mean_stars)

    preference: Counter[str] = Counter()
    for event in history:
        weight = float(event["stars"]) - 3.0
        for token in set(_tokens(event.get("review", "")) + _tokens(event.get("item", {}))):
            preference[token] += weight
    item_tokens = set(_tokens(example["item_context"]))
    match_score = sum(preference[token] for token in item_tokens)
    stars = direct_star
    if mode == "reflect":
        if match_score >= 2:
            stars = min(5, direct_star + 1)
        elif match_score <= -2:
            stars = max(1, direct_star - 1)

    title = str(example["item_context"].get("title", "this item")).strip() or "this item"
    matched = sorted(token for token in item_tokens if preference[token] > 0)
    evidence = ", ".join(matched[:3]) if matched else "the available item details"
    review = (
        f"{title} fits my prior preferences around {evidence}; "
        f"this deterministic fixture assigns {stars} stars."
    )
    output = {"stars": stars, "review": review}
    validate_user_output(output)
    return output


def evaluate_user_modes(
    examples: Sequence[Mapping[str, Any]],
    labels: Mapping[str, Mapping[str, Any]],
    predictor: Callable[[Mapping[str, Any], str], Mapping[str, Any]],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for mode in ("direct", "reflect"):
        rows = []
        absolute_errors: list[float] = []
        within_one = 0
        failures: Counter[str] = Counter()
        for example in examples:
            task_id = str(example["task_id"])
            try:
                validate_user_example(example)
                label = labels[task_id]
                actual = float(label["stars"])
                output = dict(predictor(example, mode))
                validate_user_output(output)
                error = abs(float(output["stars"]) - actual)
                absolute_errors.append(error)
                within_one += int(error <= 1)
                rows.append(
                    {
                        "task_id": task_id,
                        "status": "success",
                        "predicted_stars": output["stars"],
                        "generated_review": output["review"],
                        "absolute_error": error,
                    }
                )
            except (ContractError, KeyError, TypeError, ValueError) as exc:
                reason = str(exc) or type(exc).__name__
                failures[reason] += 1
                rows.append(
                    {
                        "task_id": task_id,
                        "status": "failed",
                        "predicted_stars": None,
                        "generated_review": None,
                        "failure_reason": reason,
                    }
                )
        total = len(examples)
        success = len(absolute_errors)
        results[mode] = {
            "samples": total,
            "successes": success,
            "failures": total - success,
            "coverage": success / total if total else 0.0,
            "mae": sum(absolute_errors) / success if success else None,
            "within_one_star": within_one / success if success else None,
            "metric_denominator": success,
            "failure_reasons": dict(sorted(failures.items())),
            "records": rows,
        }
    return results


def validate_rec_example(example: Mapping[str, Any]) -> None:
    required = {"task_id", "domain", "user_history", "candidates"}
    missing = sorted(required - set(example))
    if missing:
        raise ContractError(f"missing_fields:{','.join(missing)}")
    candidates = example["candidates"]
    if not isinstance(candidates, list) or not candidates:
        raise ContractError("candidates_missing")
    ids = [candidate.get("item_id") for candidate in candidates if isinstance(candidate, Mapping)]
    if len(ids) != len(candidates) or any(not isinstance(item_id, str) or not item_id for item_id in ids):
        raise ContractError("candidate_id_invalid")
    if len(set(ids)) != len(ids):
        raise ContractError("candidate_id_duplicate")
    for candidate in candidates:
        _walk_forbidden_keys(
            {key: value for key, value in candidate.items() if key != "item_id"},
            f"candidate:{candidate['item_id']}",
        )


def build_rec_prompt(example: Mapping[str, Any], scheme: str) -> str:
    validate_rec_example(example)
    if scheme not in REC_PROMPT_VERSIONS:
        raise ContractError(f"unknown_rec_scheme:{scheme}")
    candidate_ids = [candidate["item_id"] for candidate in example["candidates"]]
    return "\n".join(
        [
            f"PROMPT_VERSION={REC_PROMPT_VERSIONS[scheme]}",
            f"MODEL={MODEL_ID}@{MODEL_REVISION}",
            f"DOMAIN={example['domain']}",
            f"SCHEME={scheme}",
            f"USER_HISTORY={_canonical_json(example['user_history'])}",
            f"FRIEND_HISTORY={_canonical_json(example.get('friend_history', []))}",
            f"CANDIDATES={_canonical_json(example['candidates'])}",
            f"Rank every candidate ID exactly once: {_canonical_json(candidate_ids)}",
            "Do not infer the target from input list position.",
        ]
    )


def _profile_weights(history: Iterable[Mapping[str, Any]]) -> Counter[str]:
    weights: Counter[str] = Counter()
    for event in history:
        stars = float(event.get("stars", 3))
        weight = stars - 3.0
        for token in set(_tokens(event)):
            if token not in {"stars"}:
                weights[token] += weight
    return weights


def _candidate_score(candidate: Mapping[str, Any], weights: Mapping[str, float]) -> float:
    return sum(float(weights.get(token, 0.0)) for token in set(_tokens(candidate)))


def validate_ranking(ranking: Sequence[Any], candidate_ids: Sequence[str]) -> list[str]:
    if isinstance(ranking, (str, bytes)) or not isinstance(ranking, Sequence):
        raise ContractError("ranking_not_list")
    result = list(ranking)
    if any(not isinstance(item_id, str) for item_id in result):
        raise ContractError("ranking_id_invalid")
    if len(result) != len(candidate_ids):
        raise ContractError("ranking_length_mismatch")
    if len(set(result)) != len(result):
        raise ContractError("ranking_duplicate")
    if set(result) != set(candidate_ids):
        raise ContractError("ranking_candidate_mismatch")
    return result


def parse_ranking(text: str, candidate_ids: Sequence[str]) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        raise ContractError("ranking_output_empty")
    match = re.search(
        r"<final_ranking>\s*(.*?)\s*</final_ranking>",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    payload = match.group(1) if match else text
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ContractError("ranking_json_invalid") from exc
    return validate_ranking(parsed, candidate_ids)


def fixture_rec_rank(example: Mapping[str, Any], scheme: str) -> list[str]:
    """Deterministic fixture ranking with complete candidate accounting."""

    build_rec_prompt(example, scheme)
    candidates = list(example["candidates"])
    weights = _profile_weights(example["user_history"])
    if scheme == "friend":
        friend_weights = _profile_weights(example.get("friend_history", []))
        for token, weight in friend_weights.items():
            weights[token] += 0.35 * weight

    scored: list[tuple[str, float]] = []
    if scheme == "batch_score":
        for start in range(0, len(candidates), 5):
            batch = candidates[start : start + 5]
            batch_scores = [
                (candidate["item_id"], _candidate_score(candidate, weights))
                for candidate in batch
            ]
            if len(batch_scores) != len(batch):
                raise ContractError("batch_score_coverage")
            scored.extend(batch_scores)
    else:
        scored = [
            (candidate["item_id"], _candidate_score(candidate, weights))
            for candidate in candidates
        ]
    ranking = [item_id for item_id, _ in sorted(scored, key=lambda row: (-row[1], row[0]))]
    return validate_ranking(ranking, [candidate["item_id"] for candidate in candidates])


def deterministic_rec_rank(example: Mapping[str, Any], scheme: str) -> list[str]:
    """Rank real-data candidates without an LLM or access to target labels."""

    validate_rec_example(example)
    if scheme not in {"direct", "batch_score"}:
        raise ContractError(f"unsupported_deterministic_scheme:{scheme}")
    candidates = list(example["candidates"])
    weights = _profile_weights(example["user_history"])
    scored: list[tuple[str, float]] = []
    if scheme == "batch_score":
        for start in range(0, len(candidates), 5):
            batch = candidates[start : start + 5]
            batch_scores = [
                (candidate["item_id"], _candidate_score(candidate, weights))
                for candidate in batch
            ]
            if len(batch_scores) != len(batch):
                raise ContractError("batch_score_coverage")
            scored.extend(batch_scores)
    else:
        scored = [
            (candidate["item_id"], _candidate_score(candidate, weights))
            for candidate in candidates
        ]
    ranking = [
        item_id
        for item_id, _ in sorted(scored, key=lambda row: (-row[1], row[0]))
    ]
    return validate_ranking(
        ranking, [candidate["item_id"] for candidate in candidates]
    )


def evaluate_recommendation(
    examples: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
    ranker: Callable[[Mapping[str, Any], str], Sequence[str]],
    *,
    schemes: Sequence[str] = ("direct", "batch_score", "friend"),
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for scheme in schemes:
        hits = {1: 0, 3: 0, 5: 0}
        successes = 0
        failures: Counter[str] = Counter()
        rows = []
        for example in examples:
            task_id = str(example["task_id"])
            candidate_ids = [candidate["item_id"] for candidate in example.get("candidates", [])]
            try:
                validate_rec_example(example)
                target = labels[task_id]
                if target not in candidate_ids:
                    raise ContractError("label_not_in_candidates")
                ranking = validate_ranking(ranker(example, scheme), candidate_ids)
                rank = ranking.index(target) + 1
                for k in hits:
                    hits[k] += int(rank <= k)
                successes += 1
                rows.append(
                    {
                        "task_id": task_id,
                        "status": "success",
                        "candidate_count": len(candidate_ids),
                        "target_rank": rank,
                        "ranking": ranking,
                    }
                )
            except (ContractError, KeyError, TypeError, ValueError) as exc:
                reason = str(exc) or type(exc).__name__
                failures[reason] += 1
                rows.append(
                    {
                        "task_id": task_id,
                        "status": "failed",
                        "candidate_count": len(candidate_ids),
                        "target_rank": None,
                        "ranking": None,
                        "failure_reason": reason,
                    }
                )
        total = len(examples)
        output[scheme] = {
            "samples": total,
            "successes": successes,
            "failures": total - successes,
            "coverage": successes / total if total else 0.0,
            "hr_at_1": hits[1] / total if total else None,
            "hr_at_3": hits[3] / total if total else None,
            "hr_at_5": hits[5] / total if total else None,
            "metric_denominator": total,
            "failure_reasons": dict(sorted(failures.items())),
            "records": rows,
        }
    return output


def _stable_candidate_key(
    seed: int, namespace: str, task_id: str, item_id: str
) -> str:
    payload = f"{seed}\0{namespace}\0{task_id}\0{item_id}".encode()
    return _sha256_bytes(payload)


def _deterministic_candidate_ids(
    target_item: str,
    item_pool: Sequence[str],
    *,
    task_id: str,
    seed: int,
    candidate_count: int = AMAZON_CANDIDATE_COUNT,
) -> list[str]:
    if candidate_count < 2:
        raise ContractError("candidate_count_too_small")
    pool = sorted(set(item_pool))
    if target_item not in pool:
        raise ContractError("target_not_in_prior_item_pool")
    distractors = [item_id for item_id in pool if item_id != target_item]
    if len(distractors) < candidate_count - 1:
        raise ContractError("candidate_pool_too_small")
    distractors.sort(
        key=lambda item_id: (
            _stable_candidate_key(seed, "select", task_id, item_id),
            item_id,
        )
    )
    selected = [target_item, *distractors[: candidate_count - 1]]
    selected.sort(
        key=lambda item_id: (
            _stable_candidate_key(seed, "order", task_id, item_id),
            item_id,
        )
    )
    if len(selected) != candidate_count or len(set(selected)) != candidate_count:
        raise ContractError("candidate_freeze_invalid")
    return selected


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(_canonical_json(row) + "\n")


def run_amazon_recommendation_baselines(
    source_path: Path,
    prepared_dir: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    candidate_count: int = AMAZON_CANDIDATE_COUNT,
) -> Path:
    """Run two deterministic recommendation schemes on the real Amazon cohort."""

    from amazon_p0 import (
        LICENSE_NOTE,
        LICENSE_STATUS,
        SOURCE_FILE_URL,
        SOURCE_PAGE_URL,
        _artifact_gate,
        _read_json,
        _read_jsonl,
        _reconstruct_selection,
        _validated_policy,
        load_source_records,
    )

    source = source_path.resolve()
    prepared = prepared_dir.resolve()
    output = output_dir.resolve()
    if candidate_count != AMAZON_CANDIDATE_COUNT:
        raise ContractError("candidate_count_must_be_20")
    if not source.is_file():
        raise ContractError("amazon_source_missing")
    if not prepared.is_dir():
        raise ContractError("amazon_prepared_dir_missing")
    if output.exists():
        raise FileExistsError(output)

    _artifact_gate(prepared)
    policy = _read_json(prepared / "p0_policy.json")
    validated = _validated_policy(policy)
    source_info = policy.get("source")
    if not isinstance(source_info, Mapping):
        raise ContractError("amazon_source_policy_missing")
    source_sha256 = _sha256_file(source)
    if source_sha256 != source_info.get("sha256"):
        raise ContractError("amazon_source_sha256_mismatch")
    if source.stat().st_size != source_info.get("compressed_bytes"):
        raise ContractError("amazon_source_size_mismatch")

    source_records, source_audit = load_source_records(source)
    normalized = _read_jsonl(prepared / "normalized_reviews.jsonl")
    if source_records != normalized:
        raise ContractError("amazon_normalized_source_mismatch")
    if len(normalized) != source_info.get("valid_rows"):
        raise ContractError("amazon_normalized_count_mismatch")

    tasks = _read_jsonl(prepared / "tasks" / "p0.jsonl")
    if len(tasks) != validated["selected_tasks"]:
        raise ContractError("amazon_task_count_mismatch")
    reconstructed_cut, reconstructed_ids, region_rows = _reconstruct_selection(
        prepared, validated
    )
    if (
        reconstructed_cut != validated["cut_day"]
        or region_rows != validated["target_region_rows"]
        or reconstructed_ids
        != [row.get("target_review_id") for row in tasks]
    ):
        raise ContractError("amazon_selection_reconstruction_mismatch")

    cut_day = validated["cut_day"]
    history = [row for row in normalized if row.get("timestamp") < cut_day]
    if len(history) != validated["history_rows"]:
        raise ContractError("amazon_history_count_mismatch")
    if any(row.get("timestamp") >= cut_day for row in history):
        raise ContractError("amazon_history_not_strictly_prior")

    by_user: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in history:
        by_user[row["user_id"]].append(row)
        by_item[row["item_id"]].append(row)
    item_pool = sorted(by_item)
    item_profiles = {
        item_id: {
            "item_id": item_id,
            "history_text": "\n".join(
                str(row.get("text", "")) for row in rows
            ),
            "history_count": len(rows),
        }
        for item_id, rows in by_item.items()
    }

    examples: list[dict[str, Any]] = []
    cohort_rows: list[dict[str, Any]] = []
    excluded = Counter()
    candidate_fingerprint_rows: list[dict[str, Any]] = []
    input_fingerprint_rows: list[dict[str, Any]] = []
    for task in tasks:
        source_task_index = task.get("task_index")
        target_item = task.get("item_id")
        user_id = task.get("user_id")
        target_date = task.get("target_date")
        if (
            not isinstance(source_task_index, int)
            or not isinstance(target_item, str)
            or not isinstance(user_id, str)
            or not isinstance(target_date, str)
        ):
            raise ContractError("amazon_task_malformed")
        if target_date < cut_day:
            raise ContractError("amazon_target_before_cut")
        if target_item not in by_item:
            excluded["target_not_seen_before_cut"] += 1
            continue
        task_id = f"amazon-mi-p0-rec-{source_task_index:04d}"
        candidate_ids = _deterministic_candidate_ids(
            target_item,
            item_pool,
            task_id=task_id,
            seed=seed,
            candidate_count=candidate_count,
        )
        user_history = [
            {"stars": row["stars"], "text": row.get("text", "")}
            for row in by_user.get(user_id, [])
        ]
        candidates = [item_profiles[item_id] for item_id in candidate_ids]
        example = {
            "task_id": task_id,
            "domain": "amazon_musical_instruments_2014_5core",
            "user_history": user_history,
            "candidates": candidates,
        }
        validate_rec_example(example)
        examples.append(example)
        cohort_rows.append(
            {
                "task_id": task_id,
                "source_task_index": source_task_index,
                "target_date": target_date,
                "candidate_count": len(candidate_ids),
                "user_history_count": len(user_history),
            }
        )
        candidate_fingerprint_rows.append(
            {"task_id": task_id, "candidate_ids": candidate_ids}
        )
        input_fingerprint_rows.append(example)

    if not examples:
        raise ContractError("amazon_no_aligned_tasks")

    schemes = ("direct", "batch_score")
    predictions: dict[str, dict[str, list[str]]] = {
        scheme: {} for scheme in schemes
    }
    for scheme in schemes:
        for example in examples:
            predictions[scheme][example["task_id"]] = deterministic_rec_rank(
                example, scheme
            )

    truth_rows = _read_jsonl(prepared / "groundtruth" / "p0.jsonl")
    truth_by_index: dict[int, dict[str, Any]] = {}
    for row in truth_rows:
        index = row.get("task_index")
        if not isinstance(index, int) or index in truth_by_index:
            raise ContractError("amazon_groundtruth_malformed")
        truth_by_index[index] = row
    labels: dict[str, str] = {}
    label_fingerprint_rows: list[dict[str, str]] = []
    target_positions = Counter()
    for cohort in cohort_rows:
        index = cohort["source_task_index"]
        truth = truth_by_index.get(index)
        task = tasks[index] if 0 <= index < len(tasks) else None
        if (
            truth is None
            or task is None
            or truth.get("item_id") != task.get("item_id")
            or truth.get("user_id") != task.get("user_id")
            or truth.get("target_date") != task.get("target_date")
            or truth.get("target_review_id") != task.get("target_review_id")
        ):
            raise ContractError("amazon_groundtruth_identity_mismatch")
        task_id = cohort["task_id"]
        target = truth["item_id"]
        labels[task_id] = target
        label_fingerprint_rows.append(
            {"task_id": task_id, "target_item_id": target}
        )
        candidate_ids = next(
            row["candidate_ids"]
            for row in candidate_fingerprint_rows
            if row["task_id"] == task_id
        )
        target_positions[str(candidate_ids.index(target) + 1)] += 1

    def frozen_ranker(example: Mapping[str, Any], scheme: str) -> Sequence[str]:
        return predictions[scheme][str(example["task_id"])]

    results = evaluate_recommendation(
        examples, labels, frozen_ranker, schemes=schemes
    )
    prediction_fingerprint = [
        {
            "task_id": str(example["task_id"]),
            "scheme": scheme,
            "ranking": predictions[scheme][str(example["task_id"])],
        }
        for scheme in schemes
        for example in examples
    ]

    try:
        output.mkdir(parents=True)
        task_index_path = output / "task-index.jsonl"
        scoring_path = output / "scoring.jsonl"
        receipt_path = output / "amazon-recommendation-receipt.json"
        _write_jsonl(task_index_path, cohort_rows)
        scoring_rows = []
        for scheme in schemes:
            for row in results[scheme]["records"]:
                scoring_rows.append(
                    {
                        "task_id": row["task_id"],
                        "scheme": scheme,
                        "status": row["status"],
                        "candidate_count": row["candidate_count"],
                        "target_rank": row["target_rank"],
                        "failure_reason": row.get("failure_reason"),
                    }
                )
        _write_jsonl(scoring_path, scoring_rows)
        dates = [row["target_date"] for row in cohort_rows]
        receipt = {
            "schema": "cs245.amazon.recommendation-baseline.v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
            "classification": "independent_amazon_reconstruction_comparison",
            "not_yelp_reproduction": True,
            "baseline": {
                "id": AMAZON_BASELINE_ID,
                "scoring_spec_version": AMAZON_SCORING_SPEC_VERSION,
                "prompt_version": None,
                "model_id": None,
                "model_revision": None,
                "checkpoint_loaded": False,
                "model_inference_executed": False,
                "description": (
                    "Token affinity from strictly prior user reviews to "
                    "strictly prior candidate-item review text."
                ),
            },
            "source": {
                "path": str(source),
                "file_name": source.name,
                "bytes": source.stat().st_size,
                "sha256": source_sha256,
                "source_url": SOURCE_FILE_URL,
                "page_url": SOURCE_PAGE_URL,
                "license_status": LICENSE_STATUS,
                "license_note": LICENSE_NOTE,
                "parsed_rows": source_audit["parsed_rows"],
                "valid_rows": source_audit["valid_rows"],
            },
            "temporal_protocol": {
                "time_field": "unixReviewTime",
                "time_granularity": "UTC calendar day",
                "cut_day": cut_day,
                "same_day_policy": "same-day rows are not prior history",
                "history_policy": "frozen rows with timestamp strictly before cut_day",
                "history_rows": len(history),
                "target_region_rows": validated["target_region_rows"],
                "source_tasks": len(tasks),
                "aligned_tasks": len(examples),
                "excluded_tasks": len(tasks) - len(examples),
                "excluded_reasons": dict(sorted(excluded.items())),
                "target_date_min": min(dates),
                "target_date_max": max(dates),
                "tasks_with_user_history": sum(
                    bool(example["user_history"]) for example in examples
                ),
            },
            "candidate_protocol": {
                "candidate_count": candidate_count,
                "prior_item_pool_count": len(item_pool),
                "target_eligibility": "target item observed strictly before cut_day",
                "distractors": (
                    "19 prior-item-pool items selected by SHA256(seed, task_id, item_id)"
                ),
                "ordering": (
                    "all 20 IDs ordered by a separate SHA256 namespace"
                ),
                "same_candidates_for_all_schemes": True,
                "target_inferred_from_position": False,
                "exact_permutation_required": True,
                "target_input_position_distribution": dict(
                    sorted(target_positions.items(), key=lambda row: int(row[0]))
                ),
            },
            "hashes": {
                "code_sha256": _sha256_file(Path(__file__).resolve()),
                "policy_sha256": _sha256_file(prepared / "p0_policy.json"),
                "manifest_sha256": _sha256_file(prepared / "manifest.json"),
                "normalized_reviews_sha256": _sha256_file(
                    prepared / "normalized_reviews.jsonl"
                ),
                "runtime_reviews_sha256": _sha256_file(
                    prepared / "runtime_reviews.jsonl"
                ),
                "source_tasks_sha256": _sha256_file(
                    prepared / "tasks" / "p0.jsonl"
                ),
                "source_labels_sha256": _sha256_file(
                    prepared / "groundtruth" / "p0.jsonl"
                ),
                "aligned_task_index_sha256": _json_sha256(cohort_rows),
                "candidate_sets_sha256": _json_sha256(
                    candidate_fingerprint_rows
                ),
                "labels_sha256": _json_sha256(label_fingerprint_rows),
                "model_inputs_sha256": _json_sha256(input_fingerprint_rows),
                "predictions_sha256": _json_sha256(prediction_fingerprint),
            },
            "results": {
                scheme: {
                    key: value
                    for key, value in results[scheme].items()
                    if key != "records"
                }
                | {"parse_failures": 0}
                for scheme in schemes
            },
            "friend_scheme": {
                "status": "not_applicable",
                "reason": "No legal local friend metadata is present.",
            },
            "runtime": {
                "python": sys.version.split()[0],
                "implementation": platform.python_implementation(),
                "platform": platform.platform(),
                "external_dependencies": [],
            },
            "outputs": {
                "task_index": str(task_index_path),
                "scoring": str(scoring_path),
                "receipt": str(receipt_path),
            },
            "privacy": (
                "Receipt and scoring output contain no raw review text, user "
                "IDs, item IDs, labels, or rankings."
            ),
        }
        receipt_path.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest_path = output / "SHA256SUMS.json"
        manifest = {
            "schema": "cs245.reproduction.manifest.v1",
            "files": _file_manifest(
                output, [receipt_path, scoring_path, task_index_path]
            ),
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return receipt_path
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise


def synthetic_fixtures() -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    user_examples = [
        {
            "task_id": "synthetic-user-001",
            "user_id": "synthetic-u1",
            "target_timestamp": "2026-01-10T00:00:00Z",
            "history": [
                {
                    "timestamp": "2025-11-01T00:00:00Z",
                    "stars": 5,
                    "review": "Quiet coffee shop with careful service.",
                    "item": {"tags": ["quiet", "coffee"]},
                },
                {
                    "timestamp": "2025-12-01T00:00:00Z",
                    "stars": 4,
                    "review": "Good espresso and a calm room.",
                    "item": {"tags": ["espresso", "calm"]},
                },
            ],
            "item_context": {
                "title": "Synthetic Corner Cafe",
                "tags": ["quiet", "coffee", "espresso"],
            },
        },
        {
            "task_id": "synthetic-user-002",
            "user_id": "synthetic-u2",
            "target_timestamp": "2026-01-11T00:00:00Z",
            "history": [
                {
                    "timestamp": "2025-10-01T00:00:00Z",
                    "stars": 2,
                    "review": "Noisy room and slow service.",
                    "item": {"tags": ["noisy", "slow"]},
                },
                {
                    "timestamp": "2025-12-02T00:00:00Z",
                    "stars": 3,
                    "review": "Average meal with ordinary service.",
                    "item": {"tags": ["average"]},
                },
            ],
            "item_context": {
                "title": "Synthetic Loud Diner",
                "tags": ["noisy", "slow"],
            },
        },
    ]
    user_labels = {
        "synthetic-user-001": {"stars": 5, "review": "private synthetic label"},
        "synthetic-user-002": {"stars": 1, "review": "private synthetic label"},
    }
    rec_examples = [
        {
            "task_id": "synthetic-yelp-rec-001",
            "domain": "yelp",
            "user_history": [
                {"stars": 5, "text": "I like quiet espresso and careful coffee."},
                {"stars": 1, "text": "I dislike noisy bars and rushed service."},
            ],
            "friend_history": [
                {"stars": 5, "text": "Espresso cafes with quiet seating are best."}
            ],
            "candidates": [
                {"item_id": "yelp-noisy-bar", "title": "Noisy Bar", "tags": ["noisy", "bar"]},
                {"item_id": "yelp-books", "title": "Book Shop", "tags": ["books"]},
                {"item_id": "yelp-pizza", "title": "Pizza", "tags": ["pizza"]},
                {"item_id": "yelp-espresso", "title": "Espresso Room", "tags": ["quiet", "espresso", "coffee"]},
                {"item_id": "yelp-gym", "title": "Gym", "tags": ["fitness"]},
                {"item_id": "yelp-garden", "title": "Garden Store", "tags": ["garden"]},
                {"item_id": "yelp-bakery", "title": "Bakery", "tags": ["bread"]},
                {"item_id": "yelp-museum", "title": "Museum", "tags": ["art"]},
                {"item_id": "yelp-hotel", "title": "Hotel", "tags": ["travel"]},
                {"item_id": "yelp-market", "title": "Market", "tags": ["shopping"]},
            ],
        }
    ]
    rec_labels = {"synthetic-yelp-rec-001": "yelp-espresso"}
    return user_examples, user_labels, rec_examples, rec_labels


def _file_manifest(root: Path, files: Sequence[Path]) -> list[dict[str, Any]]:
    result = []
    for path in sorted(files, key=lambda item: item.as_posix()):
        data = path.read_bytes()
        result.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": len(data),
                "sha256": _sha256_bytes(data),
            }
        )
    return result


def run_smoke(output_dir: Path) -> Path:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    user_examples, user_labels, rec_examples, rec_labels = synthetic_fixtures()
    user_results = evaluate_user_modes(user_examples, user_labels, fixture_user_predict)
    rec_results = evaluate_recommendation(rec_examples, rec_labels, fixture_rec_rank)
    prompt_hashes = {
        "user_direct": _sha256_bytes(build_user_prompt(user_examples[0], "direct").encode()),
        "user_reflect": _sha256_bytes(build_user_prompt(user_examples[0], "reflect").encode()),
        **{
            f"rec_{scheme}": _sha256_bytes(build_rec_prompt(rec_examples[0], scheme).encode())
            for scheme in REC_PROMPT_VERSIONS
        },
    }
    receipt = {
        "schema": "cs245.reproduction.smoke.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "classification": "synthetic_fixture_interface_validation_only",
        "quality_evidence": False,
        "harness_version": HARNESS_VERSION,
        "model_lock": {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "checkpoint_loaded": False,
            "inference_executed": False,
            "blocker": "No explicit authorized local checkpoint path was supplied.",
        },
        "prompt_versions": {
            "user_direct": USER_DIRECT_PROMPT_VERSION,
            "user_reflect": USER_REFLECT_PROMPT_VERSION,
            **REC_PROMPT_VERSIONS,
        },
        "prompt_sha256": prompt_hashes,
        "reference": {
            "repository": "https://github.com/zoeshao0425/AgentSocietyChallenge",
            "revision": REFERENCE_REVISION,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "external_dependencies": [],
        },
        "label_policy": {
            "labels_stored_separately": True,
            "strict_history_before_target": True,
            "recommendation_target_scored_by_item_id": True,
            "failed_recommendations_count_as_misses": True,
        },
        "user_simulation": user_results,
        "recommendation": {
            "domains_executed": ["yelp"],
            "candidate_rule": "same 10 candidates and exact-permutation validation for all schemes",
            "results": rec_results,
        },
        "historical_values": {
            "status": "unverified_not_used_as_threshold",
            "user_direct": {"mae": 0.703, "within_one_star": 0.925},
            "user_reflect": {"mae": 0.713, "within_one_star": 0.91},
            "rec_cross_domain": {
                "direct": 0.3162,
                "batch_score": 0.3372,
                "friend": 0.3462,
            },
            "reported_baseline": 0.0313,
            "friend_yelp": 0.4089,
            "batch_score_amazon": 0.4278,
        },
    }
    receipt_path = output_dir / "smoke-receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path = output_dir / "SHA256SUMS.json"
    manifest = {
        "schema": "cs245.reproduction.manifest.v1",
        "files": _file_manifest(output_dir, [receipt_path]),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser("smoke", help="Run deterministic synthetic interface smoke.")
    smoke.add_argument("--output-dir", type=Path, required=True)
    amazon = subparsers.add_parser(
        "amazon-baseline",
        help="Run deterministic direct and batch-5 ranking on real Amazon data.",
    )
    amazon.add_argument("--source", type=Path, required=True)
    amazon.add_argument("--prepared-dir", type=Path, required=True)
    amazon.add_argument("--output-dir", type=Path, required=True)
    amazon.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "smoke":
        try:
            receipt = run_smoke(args.output_dir)
        except (ContractError, FileExistsError, OSError) as exc:
            print(json.dumps({"status": "failed", "reason": str(exc)}, sort_keys=True))
            return 2
        print(json.dumps({"status": "ok", "receipt": str(receipt)}, sort_keys=True))
        return 0
    if args.command == "amazon-baseline":
        try:
            receipt = run_amazon_recommendation_baselines(
                args.source,
                args.prepared_dir,
                args.output_dir,
                seed=args.seed,
            )
        except (
            ContractError,
            FileExistsError,
            OSError,
            ValueError,
        ) as exc:
            print(json.dumps({"status": "failed", "reason": str(exc)}, sort_keys=True))
            return 2
        print(json.dumps({"status": "ok", "receipt": str(receipt)}, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
