#!/usr/bin/env python3
"""Full raw-record Amazon evaluation for Agent A.

This runner is deliberately separate from the historical 400-task framework
runner.  It reads every record in the Amazon Musical Instruments raw source,
assigns an explicit outcome to every raw row, and evaluates valid rows in
chronological order with a task-local, time-safe interaction tool.

The raw source, target labels, generated reviews and per-record results are
runtime artifacts only.  They are expected to live in the user's Drive/Colab
workspace and must not be copied into the repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from amazon_p0 import (
    _pseudonym,
    _text_digest,
    iter_source_records,
    normalize_amazon_row,
)

RUNNER_VERSION = "amazon-raw-full-temporal-v3-sqlite"
RUN_DIRECTORY_PREFIX = "amazon_raw_full_temporal_v3_sqlite_"
DEEPSEEK_API_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_CURRENT_MODEL = "deepseek-flash"
DEEPSEEK_MODEL_RELEASE = "DeepSeek-V4.1-Flash-1017"
FULL_EVALUATION_MODEL_POLICY = (
    "The full raw evaluation uses the explicitly supplied current model "
    "configuration; DeepSeek-V4.1-Flash-1017 is addressed by the stable "
    "deepseek-flash API alias."
)
MAX_ITEM_DESCRIPTION_CHARS = 800
PROGRESS_EVERY = 25
DEFAULT_MAX_WORKERS = 8
EXECUTION_PROTOCOL_DESCRIPTION = (
    "reflection-enabled Agent A, bounded independent task streams; "
    "completion order is not protocol order"
)


@dataclass(frozen=True)
class _PreparedRun:
    run_dir: Path
    dataset_path: Path
    plan_path: Path
    status_path: Path

POSITIVE_TERMS = {
    "good", "great", "excellent", "amazing", "awesome", "love", "loved",
    "like", "liked", "best", "perfect", "recommend", "recommended",
    "happy", "helpful", "quality", "easy", "works", "worked", "nice",
}
NEGATIVE_TERMS = {
    "bad", "poor", "terrible", "awful", "worst", "hate", "hated", "dislike",
    "disappointed", "disappointing", "broken", "broke", "cheap", "difficult",
    "hard", "waste", "return", "returned", "problem", "problems", "failure",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonl_records(path: Path) -> Iterable[dict[str, Any]]:
    """Yield raw rows from the supported JSON source or its CSV mirror."""
    if path.suffix.casefold() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)
        return
    yield from iter_source_records(path)


def locate_amazon_source(raw_root: str | Path) -> Path:
    root = Path(raw_root)
    candidates = (
        root / "reviews_Musical_Instruments_5.json.gz",
        root / "reviews_Musical_Instruments_5.json",
        root / "reviews_Musical_Instruments_5.jsonl",
        root / "reviews_Musical_Instruments_5.jsonl.gz",
        root / "Musical_Instruments.jsonl",
        root / "Musical_Instruments.jsonl.gz",
        root / "Musical_Instruments.json",
        root / "Musical_Instruments.json.gz",
        root / "Musical_Instruments.csv",
    )
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    # Permit a Drive staging directory with a conventional review filename,
    # while never silently selecting a metadata file or an unrelated dataset.
    fallback = sorted(
        candidate for candidate in root.iterdir()
        if candidate.is_file()
        and candidate.name.casefold().startswith("reviews_musical_instruments_5")
        and candidate.suffix.casefold() in {".json", ".gz", ".jsonl"}
    )
    if fallback:
        return fallback[0]
    raise FileNotFoundError("amazon_musical_instruments_raw_source_missing")


def load_amazon_records(source: Path) -> tuple[list[dict], list[dict], dict]:
    """Normalize every raw row and retain a redacted status for rejects."""
    valid: list[dict] = []
    rejected: list[dict] = []
    parsed_rows = 0
    for raw_index, record, reason in _iter_normalized_source_rows(source):
        parsed_rows += 1
        if reason is not None:
            rejected.append({
                "raw_index": raw_index,
                "status": "not_evaluated",
                "status_reason": reason,
                "reason": reason,
            })
            continue
        record = dict(record)
        record["raw_index"] = raw_index
        record["text_digest"] = _text_digest(record.get("text")) or ""
        valid.append(record)
    if parsed_rows == 0:
        raise ValueError("amazon_raw_source_empty")
    if not valid:
        raise ValueError("amazon_raw_source_has_no_valid_rows")
    return valid, rejected, {
        "parsed_rows": parsed_rows,
        "valid_rows": len(valid),
        "rejected_rows": len(rejected),
        "rejected_by_reason": dict(sorted(
            Counter(row["reason"] for row in rejected).items()
        )),
    }


def _iter_normalized_source_rows(
    source: Path,
) -> Iterator[tuple[int, dict[str, Any] | None, str | None]]:
    """Stream normalized rows without retaining the private source in memory."""
    for raw_index, raw in enumerate(_jsonl_records(source)):
        record, reason = normalize_amazon_row(raw, raw_index)
        if record is not None:
            record = dict(record)
            record["raw_index"] = raw_index
            record["text_digest"] = _text_digest(record.get("text")) or ""
        yield raw_index, record, reason


def audit_amazon_source(source: Path) -> dict:
    """Validate the source in one streaming pass and retain only aggregate counts."""
    parsed_rows = 0
    valid_rows = 0
    rejected_rows = 0
    rejected_by_reason: Counter[str] = Counter()
    first_target_date = None
    last_target_date = None
    for raw_index, record, reason in _iter_normalized_source_rows(source):
        parsed_rows = raw_index + 1
        if reason is not None:
            rejected_rows += 1
            rejected_by_reason[reason] += 1
            continue
        valid_rows += 1
        target_date = record["timestamp"]
        first_target_date = (
            target_date if first_target_date is None
            else min(first_target_date, target_date)
        )
        last_target_date = (
            target_date if last_target_date is None
            else max(last_target_date, target_date)
        )
    if parsed_rows == 0:
        raise ValueError("amazon_raw_source_empty")
    if valid_rows == 0:
        raise ValueError("amazon_raw_source_has_no_valid_rows")
    return {
        "parsed_rows": parsed_rows,
        "valid_rows": valid_rows,
        "rejected_rows": rejected_rows,
        "rejected_by_reason": dict(sorted(rejected_by_reason.items())),
        "first_target_date": first_target_date,
        "last_target_date": last_target_date,
    }


def _text_value(value: Any) -> str:
    if isinstance(value, list):
        return " ".join(_text_value(item) for item in value)
    if isinstance(value, dict):
        return " ".join(_text_value(item) for item in value.values())
    return str(value or "").strip()


def load_item_metadata(raw_root: str | Path) -> dict[str, dict]:
    """Load non-label item facts without exposing target review data."""
    root = Path(raw_root)
    source = next(
        (
            candidate for candidate in (
                root / "meta_Musical_Instruments.jsonl.gz",
                root / "meta_Musical_Instruments.json.gz",
                root / "meta_Musical_Instruments.jsonl",
                root / "meta_Musical_Instruments.json",
            )
            if candidate.is_file() and candidate.stat().st_size > 0
        ),
        None,
    )
    if source is None:
        return {}

    metadata: dict[str, dict] = {}
    for raw in _jsonl_records(source):
        if not isinstance(raw, dict):
            continue
        asin = raw.get("asin") or raw.get("item_id") or raw.get("id")
        if not isinstance(asin, str) or not asin.strip():
            continue
        category = raw.get("category") or raw.get("categories")
        description = _text_value(raw.get("description"))
        item = {
            "item_id": _pseudonym("i_", asin.strip()),
            "title": _text_value(raw.get("title"))[:300],
            "brand": _text_value(raw.get("brand"))[:120],
            "category": _text_value(category)[:300],
            "description": description[:MAX_ITEM_DESCRIPTION_CHARS],
            "price": _text_value(raw.get("price"))[:80],
        }
        metadata[item["item_id"]] = {
            key: value for key, value in item.items()
            if value
        }
    return metadata


class SQLiteAmazonDataset:
    """Disk-backed normalized source used by the full-scale runner.

    The historical runner kept every normalized row and several duplicate
    indexes in Python containers.  Three million source rows do not fit that
    design on a Colab runtime, so the private normalized source is kept in a
    SQLite artifact and queried by the temporal interaction tool.
    """

    SCHEMA = """
        CREATE TABLE records (
            raw_index INTEGER PRIMARY KEY,
            review_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            item_id TEXT NOT NULL,
            stars REAL NOT NULL,
            timestamp TEXT NOT NULL,
            text TEXT NOT NULL,
            text_digest TEXT NOT NULL
        )
    """

    INSERT_SQL = """
        INSERT INTO records (
            raw_index, review_id, user_id, item_id, stars, timestamp, text,
            text_digest
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError("amazon_normalized_dataset_missing")
        self.connection = sqlite3.connect(
            f"file:{self.path.resolve()}?mode=ro", uri=True,
            # Worker connections are logically owned by one worker, but the
            # coordinator closes them after the pool joins. No connection is
            # ever used concurrently; this only permits that orderly close.
            check_same_thread=False,
        )
        self.connection.row_factory = sqlite3.Row

    @classmethod
    def build(
        cls,
        path: Path,
        source: Path,
        rejected_path: Path,
        expected_audit: dict,
    ) -> None:
        """Build a private dataset atomically from the streaming source."""
        partial = path.with_name(path.name + ".partial")
        if partial.exists():
            partial.unlink()
        connection = sqlite3.connect(partial)
        valid_rows = 0
        parsed_rows = 0
        rejected_rows = 0
        rejected_by_reason: Counter[str] = Counter()
        batch = []
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute(cls.SCHEMA)
            with rejected_path.open("w", encoding="utf-8", newline="\n") as rejects:
                for raw_index, record, reason in _iter_normalized_source_rows(source):
                    parsed_rows = raw_index + 1
                    if reason is not None:
                        rejected_rows += 1
                        rejected_by_reason[reason] += 1
                        rejects.write(json.dumps({
                            "raw_index": raw_index,
                            "status": "not_evaluated",
                            "status_reason": reason,
                            "reason": reason,
                        }, ensure_ascii=False, separators=(",", ":")) + "\n")
                        continue
                    valid_rows += 1
                    batch.append((
                        record["raw_index"],
                        record["review_id"],
                        record["user_id"],
                        record["item_id"],
                        record["stars"],
                        record["timestamp"],
                        record["text"],
                        record["text_digest"],
                    ))
                    if len(batch) >= 5_000:
                        connection.executemany(cls.INSERT_SQL, batch)
                        connection.commit()
                        batch.clear()
                if batch:
                    connection.executemany(cls.INSERT_SQL, batch)
                    connection.commit()

            actual_audit = {
                "parsed_rows": parsed_rows,
                "valid_rows": valid_rows,
                "rejected_rows": rejected_rows,
                "rejected_by_reason": dict(sorted(rejected_by_reason.items())),
            }
            expected = {
                key: expected_audit[key]
                for key in (
                    "parsed_rows", "valid_rows", "rejected_rows",
                    "rejected_by_reason",
                )
            }
            if actual_audit != expected:
                raise RuntimeError("streaming_source_audit_changed")

            connection.execute(
                "CREATE INDEX records_user_time "
                "ON records (user_id, timestamp, raw_index)"
            )
            connection.execute(
                "CREATE INDEX records_item_time "
                "ON records (item_id, timestamp, raw_index)"
            )
            connection.execute(
                "CREATE INDEX records_time_order "
                "ON records (timestamp, raw_index)"
            )
            connection.commit()
        finally:
            connection.close()
        os.replace(partial, path)

    def close(self) -> None:
        self.connection.close()

    def count(self) -> int:
        row = self.connection.execute("SELECT COUNT(*) AS count FROM records").fetchone()
        return int(row["count"])

    def iter_plan_rows(self) -> Iterator[sqlite3.Row]:
        yield from self.connection.execute(
            "SELECT raw_index, user_id, item_id, timestamp, stars, text_digest "
            "FROM records ORDER BY timestamp, raw_index"
        )

    def global_priors(self) -> dict[str, float | None]:
        result: dict[str, float | None] = {}
        total = 0.0
        count = 0
        rows = self.connection.execute(
            "SELECT timestamp, SUM(stars) AS stars_sum, COUNT(*) AS row_count "
            "FROM records GROUP BY timestamp ORDER BY timestamp"
        )
        for row in rows:
            result[row["timestamp"]] = total / count if count else None
            total += float(row["stars_sum"])
            count += int(row["row_count"])
        return result


class SQLiteTemporalAmazonInteractionTool:
    """Temporal interaction tool backed by the private SQLite dataset."""

    def __init__(self, dataset: SQLiteAmazonDataset, item_metadata: dict[str, dict]):
        self.dataset = dataset
        self.item_metadata = item_metadata
        self.current_target: dict | None = None
        self.current_history: list[dict] = []
        self.current_references: list[dict] = []

    def _rows(self, query: str, parameters: tuple, section: str) -> list[dict]:
        return [
            _decorate(dict(row), section=section)
            for row in self.dataset.connection.execute(query, parameters)
        ]

    def set_target(self, target: dict) -> tuple[list[dict], list[dict]]:
        self.current_target = target
        target_date = target["timestamp"]
        target_digest = target.get("text_digest")
        user_id = target["user_id"]
        item_id = target["item_id"]
        self.current_history = self._rows(
            "SELECT raw_index AS raw_index, review_id, user_id, item_id, stars, timestamp, text "
            "FROM records WHERE user_id = ? AND timestamp < ? "
            "AND text_digest <> ? ORDER BY timestamp, raw_index",
            (user_id, target_date, target_digest),
            "history",
        )
        self.current_references = self._rows(
            "SELECT raw_index AS raw_index, review_id, user_id, item_id, stars, timestamp, text "
            "FROM records WHERE item_id = ? AND user_id <> ? AND timestamp < ? "
            "AND text_digest <> ? ORDER BY timestamp, raw_index",
            (item_id, user_id, target_date, target_digest),
            "reference",
        )
        return self.current_history, self.current_references

    def get_user(self, user_id: str) -> dict:
        if self.current_target is None or user_id != self.current_target["user_id"]:
            return {"user_id": user_id, "review_count": 0}
        stars = [float(row["stars"]) for row in self.current_history]
        return {
            "user_id": user_id,
            "review_count": len(self.current_history),
            "history_mean_stars": (
                round(sum(stars) / len(stars), 3) if stars else None
            ),
        }

    def get_item(self, item_id: str) -> dict:
        return self.item_metadata.get(item_id, {"item_id": item_id})

    def get_reviews(self, user_id: str | None = None,
                    item_id: str | None = None) -> list[dict]:
        if user_id is not None:
            if self.current_target and user_id == self.current_target["user_id"]:
                return list(self.current_history)
            return []
        if item_id is not None:
            if self.current_target and item_id == self.current_target["item_id"]:
                return list(self.current_references)
            return []
        return []


class _FullEvaluationWorker:
    """Own all mutable state needed to evaluate one target at a time.

    The coordinator may run several instances concurrently, but an instance
    is never shared between threads.  In particular, the SQLite connection
    and temporal tool are thread-local, and the Agent has memory disabled.
    This keeps concurrent execution equivalent to the sequential protocol:
    context is still selected only by the target's strict prior-date query.
    """

    def __init__(
        self,
        dataset_path: Path,
        item_metadata: dict[str, dict],
        global_priors: dict[str, float | None],
        *,
        llm_class,
        agent_class,
        extract_prediction,
        reference_overlap_ratio,
        api_key: str,
        chat_model: str,
        base_url: str,
    ):
        self.dataset = SQLiteAmazonDataset(dataset_path)
        self.tool = SQLiteTemporalAmazonInteractionTool(
            self.dataset, item_metadata
        )
        self.global_priors = global_priors
        self.extract_prediction = extract_prediction
        self.reference_overlap_ratio = reference_overlap_ratio
        try:
            self.llm = llm_class(
                api_key=api_key,
                base_url=base_url,
                chat_model=chat_model,
                seed=42,
                json_mode=True,
            )
            self.agent = agent_class(
                llm=self.llm,
                enable_reflection=True,
                use_memory=False,
                max_reference_reviews=5,
                include_context=True,
            )
        except Exception:
            self.dataset.close()
            raise

    def close(self) -> None:
        self.dataset.close()

    @staticmethod
    def _target(plan_row: dict) -> dict:
        return {
            "raw_index": int(plan_row["raw_index"]),
            "user_id": plan_row["user_id"],
            "item_id": plan_row["item_id"],
            "timestamp": plan_row["target_date"],
            "stars": float(plan_row["actual_stars"]),
            "text_digest": plan_row["target_text_digest"],
        }

    @staticmethod
    def _baseline_value(baseline: dict | None, key: str, default=None):
        if baseline is None:
            return default
        return baseline.get(key, default)

    def _call_count(self) -> int:
        try:
            return int(self.llm.usage_stats().get("calls", 0))
        except (AttributeError, TypeError, ValueError):
            return 0

    def _failure_row(
        self,
        target: dict,
        baseline: dict | None,
        *,
        call_start: int,
        row_started: float,
    ) -> dict:
        history_count = int(self._baseline_value(baseline, "history_count", 0))
        return {
            "target_index": int(self._target_index),
            "raw_index": target["raw_index"],
            "user_id": target["user_id"],
            "item_id": target["item_id"],
            "target_date": target["timestamp"],
            "actual_stars": target["stars"],
            "status": "failed",
            "status_reason": "runner_exception",
            "personalization_mode": (
                "personalized" if history_count else "cold_start"
            ),
            "predicted_stars": None,
            "review": "",
            "failure_reason": "runner_exception",
            "history_count": history_count,
            "item_reference_count": int(
                self._baseline_value(baseline, "item_reference_count", 0)
            ),
            "history_mean_length": self._baseline_value(
                baseline, "history_mean_length"
            ),
            "history_tone_score": self._baseline_value(
                baseline, "history_tone_score"
            ),
            "history_copy_ratio": 0.0,
            "baseline_user_mean": self._baseline_value(baseline, "user_mean"),
            "baseline_item_mean": self._baseline_value(baseline, "item_mean"),
            "baseline_global_mean": self._baseline_value(
                baseline, "global_mean"
            ),
            "baseline_user_mean_rounded": self._baseline_value(
                baseline, "user_mean_rounded"
            ),
            "baseline_item_mean_rounded": self._baseline_value(
                baseline, "item_mean_rounded"
            ),
            "baseline_global_mean_rounded": self._baseline_value(
                baseline, "global_mean_rounded"
            ),
            "llm_calls": max(0, self._call_count() - call_start),
            "elapsed_seconds": time.time() - row_started,
        }

    def evaluate(self, plan_row: dict) -> dict:
        """Evaluate one plan row and always return a redacted status row."""
        target = self._target(plan_row)
        self._target_index = int(plan_row["target_index"])
        baseline = None
        call_start = self._call_count()
        row_started = time.time()
        try:
            baseline = target_baselines(target, self.tool, self.global_priors)
            # ``target_baselines`` leaves the tool positioned at the target;
            # keep the explicit second call for the existing Agent contract.
            self.tool.set_target(target)
            self.agent.task = {
                "task_index": self._target_index,
                "user_id": target["user_id"],
                "item_id": target["item_id"],
            }
            self.agent.interaction_tool = self.tool
            output = self.agent.workflow()
            diagnostics = dict(self.agent.last_diagnostics or {})
            predicted = self.extract_prediction(output)
            quality_status = diagnostics.get("quality_status")
            status = "personalized" if baseline["history_count"] else "cold_start"
            personalization_mode = status
            status_reason = (
                "eligible_prior_user_history"
                if personalization_mode == "personalized"
                else "no_eligible_prior_user_history"
            )
            if quality_status != "success":
                predicted = None
                status = "failed"
                status_reason = diagnostics.get("reason") or "quality_validation_failed"
            if predicted is not None and not 1.0 <= float(predicted) <= 5.0:
                predicted = None
                status = "failed"
                status_reason = "prediction_out_of_range"
            if predicted is None and status != "failed":
                predicted = None
                status = "failed"
                status_reason = "missing_prediction"
            review = str(output.get("review", "")) if predicted is not None else ""
            history_copy_ratio = self.reference_overlap_ratio(
                review, baseline["history_texts"], ngram_size=8
            ) if review else 0.0
            return {
                "target_index": self._target_index,
                "raw_index": target["raw_index"],
                "user_id": target["user_id"],
                "item_id": target["item_id"],
                "target_date": target["timestamp"],
                "actual_stars": target["stars"],
                "status": status,
                "status_reason": status_reason,
                "personalization_mode": personalization_mode,
                "predicted_stars": predicted,
                "review": review,
                "quality_status": diagnostics.get("quality_status"),
                "quality_reason": diagnostics.get("reason"),
                "failure_stage": diagnostics.get("failure_stage"),
                "history_count": baseline["history_count"],
                "item_reference_count": baseline["item_reference_count"],
                "history_mean_length": baseline["history_mean_length"],
                "history_tone_score": baseline["history_tone_score"],
                "history_copy_ratio": history_copy_ratio,
                "baseline_user_mean": baseline["user_mean"],
                "baseline_item_mean": baseline["item_mean"],
                "baseline_global_mean": baseline["global_mean"],
                "baseline_user_mean_rounded": baseline["user_mean_rounded"],
                "baseline_item_mean_rounded": baseline["item_mean_rounded"],
                "baseline_global_mean_rounded": baseline["global_mean_rounded"],
                "llm_calls": self._call_count() - call_start,
                "elapsed_seconds": time.time() - row_started,
                "diagnostics": diagnostics,
            }
        except Exception:  # noqa: BLE001 - one row must not stop the run
            return self._failure_row(
                target,
                baseline,
                call_start=call_start,
                row_started=row_started,
            )


def _decorate(row: dict, *, section: str) -> dict:
    """Make a prompt-safe copy with provenance fields used by diagnostics."""
    value = {
        "review_id": row.get("review_id"),
        "user_id": row.get("user_id"),
        "item_id": row.get("item_id"),
        "stars": float(row.get("stars", 3.0)),
        "text": str(row.get("text") or ""),
        "_temporal_source_row_index": int(row.get("raw_index", row.get("source_row", 0))),
        "_temporal_event_time": row.get("timestamp"),
        "useful": 0,
        "funny": 0,
        "cool": 0,
    }
    value["_context_section"] = section
    return value


class TemporalAmazonInteractionTool:
    """Expose only rows strictly before the current target calendar day."""

    def __init__(self, records: list[dict], item_metadata: dict[str, dict]):
        self.records = records
        self.item_metadata = item_metadata
        self.by_user: dict[str, list[dict]] = defaultdict(list)
        self.by_item: dict[str, list[dict]] = defaultdict(list)
        self.ordered_timestamps = sorted(
            (str(row["timestamp"]), int(row["raw_index"]), row)
            for row in records
        )
        self.by_timestamp: dict[str, list[dict]] = defaultdict(list)
        for row in records:
            self.by_user[row["user_id"]].append(row)
            self.by_item[row["item_id"]].append(row)
            self.by_timestamp[row["timestamp"]].append(row)
        for rows in (*self.by_user.values(), *self.by_item.values()):
            rows.sort(key=lambda row: (row["timestamp"], row["raw_index"]))
        self.current_target: dict | None = None
        self.current_history: list[dict] = []
        self.current_references: list[dict] = []

    def set_target(self, target: dict) -> tuple[list[dict], list[dict]]:
        self.current_target = target
        target_date = target["timestamp"]
        target_digest = target.get("text_digest")
        user_id = target["user_id"]
        item_id = target["item_id"]

        self.current_history = [
            _decorate(row, section="history")
            for row in self.by_user.get(user_id, [])
            if row["timestamp"] < target_date
            and row.get("text_digest") != target_digest
        ]
        self.current_references = [
            _decorate(row, section="reference")
            for row in self.by_item.get(item_id, [])
            if row["timestamp"] < target_date
            and row["user_id"] != user_id
            and row.get("text_digest") != target_digest
        ]
        return self.current_history, self.current_references

    def get_user(self, user_id: str) -> dict:
        if self.current_target is None or user_id != self.current_target["user_id"]:
            return {"user_id": user_id, "review_count": 0}
        stars = [float(row["stars"]) for row in self.current_history]
        return {
            "user_id": user_id,
            "review_count": len(self.current_history),
            "history_mean_stars": (
                round(sum(stars) / len(stars), 3) if stars else None
            ),
        }

    def get_item(self, item_id: str) -> dict:
        return self.item_metadata.get(item_id, {"item_id": item_id})

    def get_reviews(self, user_id: str | None = None,
                    item_id: str | None = None) -> list[dict]:
        if user_id is not None:
            if self.current_target and user_id == self.current_target["user_id"]:
                return list(self.current_history)
            return []
        if item_id is not None:
            if self.current_target and item_id == self.current_target["item_id"]:
                return list(self.current_references)
            return []
        return []


def _global_prior_by_date(records: list[dict]) -> dict[str, float | None]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in records:
        grouped[row["timestamp"]].append(float(row["stars"]))
    result: dict[str, float | None] = {}
    total = 0.0
    count = 0
    for date in sorted(grouped):
        result[date] = total / count if count else None
        total += sum(grouped[date])
        count += len(grouped[date])
    return result


def _mean_stars(rows: Iterable[dict]) -> float | None:
    values = [float(row["stars"]) for row in rows]
    return sum(values) / len(values) if values else None


def _snap(value: float | None, default: float = 3.0) -> float:
    if value is None or not math.isfinite(float(value)):
        value = default
    return float(min(5.0, max(1.0, math.floor(float(value) + 0.5))))


def target_baselines(target: dict, tool: TemporalAmazonInteractionTool,
                     global_priors: dict[str, float | None]) -> dict:
    history, references = tool.set_target(target)
    global_mean = global_priors.get(target["timestamp"])
    return {
        "user_mean": _mean_stars(history),
        "item_mean": _mean_stars(references),
        "global_mean": global_mean,
        "user_mean_rounded": _snap(_mean_stars(history), _snap(global_mean)),
        "item_mean_rounded": _snap(_mean_stars(references), _snap(global_mean)),
        "global_mean_rounded": _snap(global_mean),
        "history_count": len(history),
        "item_reference_count": len(references),
        "history_mean_length": (
            sum(len(row.get("text", "")) for row in history) / len(history)
            if history else None
        ),
        "history_tone_score": _tone_score(
            " ".join(row.get("text", "") for row in history)
        ) if history else None,
        "history_texts": [row.get("text", "") for row in history],
    }


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in text.split() if token.strip()]


def _tone_score(text: str) -> float:
    tokens = _tokens(text)
    if not tokens:
        return 0.0
    positive = sum(token.strip(".,!?;:()[]{}\"'") in POSITIVE_TERMS for token in tokens)
    negative = sum(token.strip(".,!?;:()[]{}\"'") in NEGATIVE_TERMS for token in tokens)
    return (positive - negative) / max(1, len(tokens))


def _tone_label(score: float) -> str:
    if score > 0.02:
        return "positive"
    if score < -0.02:
        return "negative"
    return "neutral"


def _bucket(stars: float) -> str:
    if stars >= 4.0:
        return "high"
    if stars <= 2.0:
        return "low"
    return "neutral"


def _pearson(values_a: list[float], values_b: list[float]) -> float | None:
    if len(values_a) != len(values_b) or len(values_a) < 2:
        return None
    mean_a = sum(values_a) / len(values_a)
    mean_b = sum(values_b) / len(values_b)
    centered_a = [value - mean_a for value in values_a]
    centered_b = [value - mean_b for value in values_b]
    denominator = math.sqrt(
        sum(value * value for value in centered_a)
        * sum(value * value for value in centered_b)
    )
    if denominator == 0.0:
        return None
    return sum(a * b for a, b in zip(centered_a, centered_b)) / denominator


def _style_features(text: str) -> dict:
    clean = (text or "").strip()
    words = _tokens(clean)
    sentences = [part for part in clean.replace("!", ".").replace("?", ".").split(".") if part.strip()]
    return {
        "length": len(clean),
        "word_count": len(words),
        "sentence_count": len(sentences),
        "tone_score": _tone_score(clean),
        "exclamation_count": clean.count("!"),
        "question_count": clean.count("?"),
    }


def _metric_rows(rows: list[dict], prediction_key: str) -> dict:
    usable = [
        row for row in rows
        if row.get(prediction_key) is not None
        and row.get("actual_stars") is not None
        and row.get("status") in {"personalized", "cold_start"}
    ]
    if not usable:
        return {"n": 0, "mae": None, "rmse": None, "accuracy_±0.5": None,
                "accuracy_exact": None, "trend_accuracy": None,
                "pearson": None}
    errors = [float(row[prediction_key]) - float(row["actual_stars"]) for row in usable]
    abs_errors = [abs(value) for value in errors]
    actual = [float(row["actual_stars"]) for row in usable]
    predicted = [float(row[prediction_key]) for row in usable]
    pearson = _pearson(predicted, actual)
    return {
        "n": len(usable),
        "mae": sum(abs_errors) / len(abs_errors),
        "rmse": math.sqrt(sum(value * value for value in errors) / len(errors)),
        "accuracy_±0.5": sum(value <= 0.5 for value in abs_errors) / len(abs_errors),
        "accuracy_exact": sum(value == 0 for value in abs_errors) / len(abs_errors),
        "trend_accuracy": sum(
            _bucket(actual_value) == _bucket(predicted_value)
            for actual_value, predicted_value in zip(actual, predicted)
        ) / len(usable),
        "pearson": pearson,
    }


def compute_sentiment(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("review") and row.get("status") in {"personalized", "cold_start"}:
            grouped[_bucket(float(row["actual_stars"]))].append(row)
    result = {}
    for name in ("high", "low", "neutral"):
        group = grouped.get(name, [])
        if not group:
            result[name] = {"n": 0}
            continue
        tone_matches = []
        bucket_matches = []
        tone_gaps = []
        length_ratios = []
        copy_ratios = []
        for row in group:
            generated = _style_features(row["review"])
            history_score = row.get("history_tone_score")
            if history_score is not None:
                tone_gaps.append(abs(generated["tone_score"] - float(history_score)))
                tone_matches.append(
                    _tone_label(generated["tone_score"]) == _tone_label(float(history_score))
                )
            expected = "positive" if name == "high" else "negative" if name == "low" else "neutral"
            bucket_matches.append(_tone_label(generated["tone_score"]) == expected)
            if row.get("history_mean_length"):
                length_ratios.append(
                    generated["length"] / max(1.0, float(row["history_mean_length"]))
                )
            copy_ratios.append(float(row.get("history_copy_ratio", 0.0)))
        result[name] = {
            "n": len(group),
            "generated_positive_rate": sum(
                _tone_label(_style_features(row["review"])["tone_score"]) == "positive"
                for row in group
            ) / len(group),
            "generated_negative_rate": sum(
                _tone_label(_style_features(row["review"])["tone_score"]) == "negative"
                for row in group
            ) / len(group),
            "tone_match_to_history_rate": (
                sum(tone_matches) / len(tone_matches) if tone_matches else None
            ),
            "tone_abs_gap_mean": (
                sum(tone_gaps) / len(tone_gaps) if tone_gaps else None
            ),
            "rating_bucket_tone_match_rate": sum(bucket_matches) / len(bucket_matches),
            "length_ratio_to_history_mean": (
                sum(length_ratios) / len(length_ratios) if length_ratios else None
            ),
            "history_copy_ratio_mean": sum(copy_ratios) / len(copy_ratios),
        }
    return result


def _history_bucket(history_count: int) -> str:
    if history_count == 0:
        return "0"
    if history_count <= 2:
        return "1-2"
    if history_count <= 5:
        return "3-5"
    return "6+"


def _grouped_rating_metrics(rows: list[dict], group_key) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(group_key(row))].append(row)
    return {
        name: _metric_rows(group, "predicted_stars")
        for name, group in sorted(groups.items())
    }


def _cost_summary(usage: dict) -> dict:
    """Calculate cost only when token usage and caller-supplied rates exist."""
    input_rate_text = os.environ.get("DEEPSEEK_INPUT_USD_PER_MILLION", "")
    output_rate_text = os.environ.get("DEEPSEEK_OUTPUT_USD_PER_MILLION", "")
    try:
        input_rate = float(input_rate_text)
        output_rate = float(output_rate_text)
        if input_rate < 0 or output_rate < 0:
            raise ValueError
    except (TypeError, ValueError):
        input_rate = output_rate = None

    if not usage.get("token_usage_available"):
        return {
            "cost_usd": None,
            "cost_status": "token_usage_unavailable",
        }
    if input_rate is None or output_rate is None:
        return {
            "cost_usd": None,
            "cost_status": "pricing_rates_not_configured",
        }
    return {
        "cost_usd": (
            usage["prompt_tokens"] * input_rate
            + usage["completion_tokens"] * output_rate
        ) / 1_000_000,
        "cost_status": "calculated_from_configured_rates",
    }


def _empty_usage() -> dict:
    return {
        "calls": 0,
        "errors": 0,
        "retries": 0,
        "latency_seconds": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "token_usage_available": False,
    }


def _aggregate_usage(snapshots: Iterable[dict]) -> dict:
    """Combine independent worker client counters without sharing clients."""
    result = _empty_usage()
    for snapshot in snapshots:
        for key in (
            "calls", "errors", "retries", "prompt_tokens",
            "completion_tokens", "total_tokens", "reasoning_tokens",
        ):
            try:
                result[key] += int(snapshot.get(key, 0))
            except (AttributeError, TypeError, ValueError):
                continue
        try:
            result["latency_seconds"] += float(
                snapshot.get("latency_seconds", 0.0)
            )
        except (AttributeError, TypeError, ValueError):
            pass
        result["token_usage_available"] = (
            result["token_usage_available"]
            or bool(snapshot.get("token_usage_available", False))
        )
    return result


def _runner_failure_row(plan_row: dict) -> dict:
    """Build a safe failure row when a worker cannot be initialized."""
    target = _FullEvaluationWorker._target(plan_row)
    return {
        "target_index": int(plan_row["target_index"]),
        "raw_index": target["raw_index"],
        "user_id": target["user_id"],
        "item_id": target["item_id"],
        "target_date": target["timestamp"],
        "actual_stars": target["stars"],
        "status": "failed",
        "status_reason": "runner_exception",
        "personalization_mode": "cold_start",
        "predicted_stars": None,
        "review": "",
        "failure_reason": "runner_exception",
        "history_count": 0,
        "item_reference_count": 0,
        "history_mean_length": None,
        "history_tone_score": None,
        "history_copy_ratio": 0.0,
        "baseline_user_mean": None,
        "baseline_item_mean": None,
        "baseline_global_mean": None,
        "baseline_user_mean_rounded": None,
        "baseline_item_mean_rounded": None,
        "baseline_global_mean_rounded": None,
        "llm_calls": 0,
        "elapsed_seconds": 0.0,
    }


def _run_bounded_workers(
    *,
    plan_path: Path,
    status_path: Path,
    completed_targets: bytearray,
    expected_count: int,
    dataset_path: Path,
    item_metadata: dict[str, dict],
    global_priors: dict[str, float | None],
    api_key: str,
    chat_model: str,
    base_url: str,
    max_workers: int,
    max_in_flight: int,
    llm_class,
    agent_class,
    extract_prediction,
    reference_overlap_ratio,
    started: float,
    total_rows: int,
) -> tuple[int, dict]:
    """Run pending targets with bounded submission and one writer.

    Only the coordinator appends to ``status_path``.  A process interruption
    may leave currently in-flight API calls to be retried on resume, but it
    cannot create concurrent duplicate status lines within this run.
    """
    worker_local = threading.local()
    worker_contexts: list[_FullEvaluationWorker] = []
    context_lock = threading.Lock()
    pending = {}
    processed_now = 0
    completed_llm_calls = 0
    plan_rows = _iter_jsonl(plan_path)
    plan_exhausted = False
    usage_snapshots = []

    def worker_for(plan_row: dict) -> dict:
        context = getattr(worker_local, "context", None)
        if context is None:
            context = _FullEvaluationWorker(
                dataset_path,
                item_metadata,
                global_priors,
                llm_class=llm_class,
                agent_class=agent_class,
                extract_prediction=extract_prediction,
                reference_overlap_ratio=reference_overlap_ratio,
                api_key=api_key,
                chat_model=chat_model,
                base_url=base_url,
            )
            worker_local.context = context
            with context_lock:
                worker_contexts.append(context)
        return context.evaluate(plan_row)

    def record(plan_row: dict, result: dict) -> None:
        nonlocal completed_llm_calls, processed_now
        _append_jsonl(status_path, result)
        processed_now += 1
        try:
            completed_llm_calls += int(result.get("llm_calls", 0))
        except (AttributeError, TypeError, ValueError):
            pass
        if processed_now == 1 or processed_now % PROGRESS_EVERY == 0:
            print(
                "PROGRESS",
                processed_now,
                "/",
                total_rows,
                "completed; llm_calls=",
                completed_llm_calls,
                "elapsed_seconds=",
                round(time.time() - started, 1),
            )

    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        def fill_pending() -> None:
            nonlocal plan_exhausted
            while len(pending) < max_in_flight and not plan_exhausted:
                try:
                    plan_row = next(plan_rows)
                except StopIteration:
                    plan_exhausted = True
                    return
                target_index = int(plan_row["target_index"])
                if target_index < 0 or target_index >= expected_count:
                    raise RuntimeError("target_plan_index_out_of_range")
                target_byte, target_bit = divmod(target_index, 8)
                if completed_targets[target_byte] & (1 << target_bit):
                    continue
                try:
                    future = executor.submit(worker_for, plan_row)
                except Exception:  # noqa: BLE001 - preserve row coverage
                    record(plan_row, _runner_failure_row(plan_row))
                    continue
                pending[future] = plan_row

        fill_pending()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                plan_row = pending.pop(future)
                try:
                    result = future.result()
                except Exception:  # noqa: BLE001 - preserve row coverage
                    result = _runner_failure_row(plan_row)
                record(plan_row, result)
            fill_pending()
    finally:
        executor.shutdown(wait=True)
        with context_lock:
            contexts = list(worker_contexts)
        for context in contexts:
            try:
                try:
                    usage_snapshots.append(context.llm.usage_stats())
                except Exception:  # noqa: BLE001 - cleanup must continue
                    usage_snapshots.append({})
            finally:
                context.close()

    return processed_now, _aggregate_usage(usage_snapshots)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    rows.extend(_iter_jsonl(path))
    return rows


def _iter_jsonl(path: Path) -> Iterator[dict]:
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


class _MetricAccumulator:
    """Constant-memory equivalent of ``_metric_rows``."""

    def __init__(self):
        self.n = 0
        self.abs_error_sum = 0.0
        self.squared_error_sum = 0.0
        self.within_half = 0
        self.exact = 0
        self.trend = 0
        self.predicted_sum = 0.0
        self.actual_sum = 0.0
        self.predicted_squared_sum = 0.0
        self.actual_squared_sum = 0.0
        self.cross_sum = 0.0

    def add(self, row: dict, prediction_key: str) -> None:
        if (
            row.get(prediction_key) is None
            or row.get("actual_stars") is None
            or row.get("status") not in {"personalized", "cold_start"}
        ):
            return
        predicted = float(row[prediction_key])
        actual = float(row["actual_stars"])
        error = predicted - actual
        absolute = abs(error)
        self.n += 1
        self.abs_error_sum += absolute
        self.squared_error_sum += error * error
        self.within_half += absolute <= 0.5
        self.exact += absolute == 0.0
        self.trend += _bucket(actual) == _bucket(predicted)
        self.predicted_sum += predicted
        self.actual_sum += actual
        self.predicted_squared_sum += predicted * predicted
        self.actual_squared_sum += actual * actual
        self.cross_sum += predicted * actual

    def result(self) -> dict:
        if not self.n:
            return {
                "n": 0,
                "mae": None,
                "rmse": None,
                "accuracy_±0.5": None,
                "accuracy_exact": None,
                "trend_accuracy": None,
                "pearson": None,
            }
        count = float(self.n)
        covariance = count * self.cross_sum - self.predicted_sum * self.actual_sum
        predicted_variance = (
            count * self.predicted_squared_sum - self.predicted_sum ** 2
        )
        actual_variance = (
            count * self.actual_squared_sum - self.actual_sum ** 2
        )
        denominator = math.sqrt(max(0.0, predicted_variance * actual_variance))
        pearson = covariance / denominator if denominator else None
        return {
            "n": self.n,
            "mae": self.abs_error_sum / self.n,
            "rmse": math.sqrt(self.squared_error_sum / self.n),
            "accuracy_±0.5": self.within_half / self.n,
            "accuracy_exact": self.exact / self.n,
            "trend_accuracy": self.trend / self.n,
            "pearson": pearson,
        }


class _SentimentAccumulator:
    """Constant-memory equivalent of ``compute_sentiment`` for one cohort."""

    def __init__(self):
        self.n = 0
        self.generated_positive = 0
        self.generated_negative = 0
        self.tone_matches = 0
        self.tone_match_n = 0
        self.tone_gap_sum = 0.0
        self.tone_gap_n = 0
        self.bucket_matches = 0
        self.length_ratio_sum = 0.0
        self.length_ratio_n = 0
        self.copy_ratio_sum = 0.0

    def add(self, row: dict) -> None:
        if not row.get("review") or row.get("status") not in {"personalized", "cold_start"}:
            return
        name = _bucket(float(row["actual_stars"]))
        generated = _style_features(row["review"])
        generated_label = _tone_label(generated["tone_score"])
        history_score = row.get("history_tone_score")
        self.n += 1
        self.generated_positive += generated_label == "positive"
        self.generated_negative += generated_label == "negative"
        if history_score is not None:
            self.tone_match_n += 1
            self.tone_matches += generated_label == _tone_label(float(history_score))
            self.tone_gap_n += 1
            self.tone_gap_sum += abs(
                generated["tone_score"] - float(history_score)
            )
        expected = "positive" if name == "high" else "negative" if name == "low" else "neutral"
        self.bucket_matches += generated_label == expected
        if row.get("history_mean_length"):
            self.length_ratio_n += 1
            self.length_ratio_sum += generated["length"] / max(
                1.0, float(row["history_mean_length"])
            )
        self.copy_ratio_sum += float(row.get("history_copy_ratio", 0.0))

    def result(self) -> dict:
        if not self.n:
            return {"n": 0}
        return {
            "n": self.n,
            "generated_positive_rate": self.generated_positive / self.n,
            "generated_negative_rate": self.generated_negative / self.n,
            "tone_match_to_history_rate": (
                self.tone_matches / self.tone_match_n
                if self.tone_match_n else None
            ),
            "tone_abs_gap_mean": (
                self.tone_gap_sum / self.tone_gap_n if self.tone_gap_n else None
            ),
            "rating_bucket_tone_match_rate": self.bucket_matches / self.n,
            "length_ratio_to_history_mean": (
                self.length_ratio_sum / self.length_ratio_n
                if self.length_ratio_n else None
            ),
            "history_copy_ratio_mean": self.copy_ratio_sum / self.n,
        }


def _completed_target_indexes(path: Path, expected_count: int) -> bytearray:
    """Read only resumability keys, not the private result payloads."""
    completed = bytearray((expected_count + 7) // 8)
    for row in _iter_jsonl(path):
        if "target_index" not in row:
            continue
        target_index = int(row["target_index"])
        if target_index < 0 or target_index >= expected_count:
            raise RuntimeError("target_status_index_out_of_range")
        byte_index, bit = divmod(target_index, 8)
        mask = 1 << bit
        if completed[byte_index] & mask:
            raise RuntimeError("duplicate_target_status_rows")
        completed[byte_index] |= mask
    return completed


def _summarize_status(path: Path, raw_audit: dict) -> dict:
    """Validate and aggregate status rows without materializing the run."""
    parsed_rows = int(raw_audit["parsed_rows"])
    seen = bytearray((parsed_rows + 7) // 8)
    seen_count = 0
    status_counts: Counter[str] = Counter()
    metric_all = _MetricAccumulator()
    metric_personalized = _MetricAccumulator()
    metric_cold_start = _MetricAccumulator()
    actual_groups: dict[str, _MetricAccumulator] = {}
    history_groups: dict[str, _MetricAccumulator] = {}
    baseline_accumulators = {
        name: _MetricAccumulator()
        for name in (
            "user_mean", "item_mean", "global_mean", "user_mean_rounded",
            "item_mean_rounded", "global_mean_rounded",
        )
    }
    baseline_keys = {
        "user_mean": "baseline_user_mean",
        "item_mean": "baseline_item_mean",
        "global_mean": "baseline_global_mean",
        "user_mean_rounded": "baseline_user_mean_rounded",
        "item_mean_rounded": "baseline_item_mean_rounded",
        "global_mean_rounded": "baseline_global_mean_rounded",
    }
    sentiment = {
        name: _SentimentAccumulator()
        for name in ("high", "low", "neutral")
    }
    completed_rows = 0
    failed_rows = 0
    for row in _iter_jsonl(path):
        try:
            raw_index = int(row["raw_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("invalid_raw_status_index") from exc
        if raw_index < 0 or raw_index >= parsed_rows:
            raise RuntimeError("raw_status_index_out_of_range")
        byte_index, bit = divmod(raw_index, 8)
        mask = 1 << bit
        if seen[byte_index] & mask:
            raise RuntimeError("duplicate_raw_status_rows")
        seen[byte_index] |= mask
        seen_count += 1

        status = row.get("status")
        if status not in {"personalized", "cold_start", "failed", "not_evaluated"}:
            raise RuntimeError("invalid_raw_status")
        if status in {"failed", "not_evaluated"} and not row.get("status_reason"):
            raise RuntimeError("status_reason_missing")
        status_counts[status] += 1
        if status in {"personalized", "cold_start"}:
            completed_rows += 1
            metric_all.add(row, "predicted_stars")
            if status == "personalized":
                metric_personalized.add(row, "predicted_stars")
            else:
                metric_cold_start.add(row, "predicted_stars")
            actual_name = _bucket(float(row["actual_stars"]))
            actual_groups.setdefault(actual_name, _MetricAccumulator()).add(
                row, "predicted_stars"
            )
            history_name = _history_bucket(int(row["history_count"]))
            history_groups.setdefault(history_name, _MetricAccumulator()).add(
                row, "predicted_stars"
            )
            for name, key in baseline_keys.items():
                baseline_accumulators[name].add(row, key)
            sentiment[actual_name].add(row)
        elif status == "failed":
            failed_rows += 1

    if seen_count != parsed_rows:
        raise RuntimeError("full_raw_coverage_incomplete")
    if status_counts.get("not_evaluated", 0) != int(raw_audit["rejected_rows"]):
        raise RuntimeError("rejected_raw_coverage_incomplete")
    if completed_rows + failed_rows != int(raw_audit["valid_rows"]):
        raise RuntimeError("valid_model_coverage_incomplete")

    return {
        "coverage": {
            "raw_rows": parsed_rows,
            "valid_rows": raw_audit["valid_rows"],
            "not_evaluated_rows": raw_audit["rejected_rows"],
            "completed_model_rows": completed_rows,
            "failed_model_rows": failed_rows,
            "personalized_rows": status_counts.get("personalized", 0),
            "cold_start_rows": status_counts.get("cold_start", 0),
            "pending_model_rows": 0,
            "status_counts": dict(sorted(status_counts.items())),
            "coverage_over_raw": completed_rows / parsed_rows,
            "coverage_over_valid": completed_rows / raw_audit["valid_rows"],
            "failure_rate_over_valid": failed_rows / raw_audit["valid_rows"],
            "coverage_complete": True,
        },
        "rating": {
            "model": {
                "all_completed": metric_all.result(),
                "personalized": metric_personalized.result(),
                "cold_start": metric_cold_start.result(),
                "actual_groups": {
                    name: accumulator.result()
                    for name, accumulator in sorted(actual_groups.items())
                },
                "history_groups": {
                    name: accumulator.result()
                    for name, accumulator in sorted(history_groups.items())
                },
            },
            "baselines": {
                name: accumulator.result()
                for name, accumulator in baseline_accumulators.items()
            },
        },
        "sentiment": {
            name: accumulator.result()
            for name, accumulator in sentiment.items()
        },
    }


def _existing_run_matches(candidate: Path, source: Path, raw_audit: dict) -> bool:
    metadata_path = candidate / "metadata.json"
    if not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        source_metadata = metadata.get("source", {})
        return (
            metadata.get("runner_version") == RUNNER_VERSION
            and source_metadata.get("sha256") == _sha256_file(source)
            and source_metadata.get("parsed_rows") == raw_audit["parsed_rows"]
        )
    except (OSError, TypeError, ValueError):
        return False


def _dataset_ready(path: Path, expected_rows: int) -> bool:
    try:
        dataset = SQLiteAmazonDataset(path)
        try:
            return dataset.count() == expected_rows
        finally:
            dataset.close()
    except (OSError, sqlite3.Error):
        return False


def _scratch_root(output_root: Path, configured: str | Path | None) -> Path:
    if configured is not None:
        return Path(configured)
    configured = os.environ.get("AMAZON_EVALUATION_SCRATCH_ROOT")
    if configured:
        return Path(configured)
    content_root = Path("/content")
    if content_root.is_dir():
        return content_root / "amazon_full_evaluation_scratch"
    return Path(tempfile.gettempdir()) / "amazon_full_evaluation_scratch"


def _copy_file_atomic(source: Path, destination: Path) -> None:
    """Copy a private artifact through a same-directory temporary file."""
    if source.absolute() == destination.absolute():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    partial.unlink(missing_ok=True)
    try:
        shutil.copyfile(source, partial)
        os.replace(partial, destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def _stage_cached_file(source: Path, destination: Path) -> None:
    if (
        destination.is_file()
        and source.is_file()
        and destination.stat().st_size == source.stat().st_size
    ):
        return
    _copy_file_atomic(source, destination)


def _refresh_resumed_run_metadata(run_dir: Path, metadata: dict) -> None:
    """Record the current execution boundary without replacing source facts."""
    metadata_path = run_dir / "metadata.json"
    try:
        current = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return
    current["execution"] = metadata.get("execution", {})
    protocol = dict(current.get("protocol") or {})
    protocol["experiments"] = EXECUTION_PROTOCOL_DESCRIPTION
    current["protocol"] = protocol
    _write_json(metadata_path, current)


def _stage_existing_run(
    run_dir: Path, scratch_root: Path, expected_rows: int,
) -> _PreparedRun:
    local_dir = scratch_root / run_dir.name
    local_dir.mkdir(parents=True, exist_ok=True)
    local_dataset = local_dir / "dataset.sqlite3"
    local_plan = local_dir / "plan.jsonl"
    _stage_cached_file(run_dir / "dataset.sqlite3", local_dataset)
    _stage_cached_file(run_dir / "plan.jsonl", local_plan)
    if not _dataset_ready(local_dataset, expected_rows):
        raise RuntimeError("staged_dataset_validation_failed")
    return _PreparedRun(
        run_dir=run_dir,
        dataset_path=local_dataset,
        plan_path=local_plan,
        status_path=run_dir / "status.jsonl",
    )


def _prepare_run(output_root: Path, source: Path, raw_audit: dict,
                 metadata: dict, scratch_root: str | Path | None = None) -> _PreparedRun:
    output_root.mkdir(parents=True, exist_ok=True)
    scratch = _scratch_root(output_root, scratch_root)
    scratch.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_root.glob(f"{RUN_DIRECTORY_PREFIX}*"))
    for candidate in reversed(existing):
        if (
            (candidate / "plan.jsonl").is_file()
            and (candidate / "dataset.sqlite3").is_file()
            and (candidate / "status.jsonl").is_file()
            and not (candidate / "summary.json").is_file()
            and _existing_run_matches(candidate, source, raw_audit)
            and _dataset_ready(candidate / "dataset.sqlite3", raw_audit["valid_rows"])
        ):
            _refresh_resumed_run_metadata(candidate, metadata)
            return _stage_existing_run(
                candidate, scratch, raw_audit["valid_rows"]
            )

    run_dir = output_root / (
        RUN_DIRECTORY_PREFIX
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: UP017
    )
    suffix = 0
    while True:
        candidate = run_dir if suffix == 0 else run_dir.with_name(
            f"{run_dir.name}_{suffix}"
        )
        try:
            candidate.mkdir(parents=False, exist_ok=False)
            run_dir = candidate
            break
        except FileExistsError:
            suffix += 1

    local_dir = scratch / run_dir.name
    if local_dir.exists():
        shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True, exist_ok=False)
    dataset_path = local_dir / "dataset.sqlite3"
    local_status_path = local_dir / "status.jsonl"
    SQLiteAmazonDataset.build(
        dataset_path,
        source,
        local_status_path,
        raw_audit,
    )
    dataset = SQLiteAmazonDataset(dataset_path)
    try:
        plan_path = local_dir / "plan.jsonl.partial"
        with plan_path.open("w", encoding="utf-8", newline="\n") as handle:
            for target_index, row in enumerate(dataset.iter_plan_rows()):
                row = dict(row)
                handle.write(json.dumps({
                    "target_index": target_index,
                    "raw_index": row["raw_index"],
                    "user_id": row["user_id"],
                    "item_id": row["item_id"],
                    "target_date": row["timestamp"],
                    "actual_stars": row["stars"],
                    "target_text_digest": row["text_digest"],
                }, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(plan_path, local_dir / "plan.jsonl")
    finally:
        dataset.close()

    _copy_file_atomic(dataset_path, run_dir / "dataset.sqlite3")
    _copy_file_atomic(local_status_path, run_dir / "status.jsonl")
    _copy_file_atomic(local_dir / "plan.jsonl", run_dir / "plan.jsonl")
    if not _dataset_ready(run_dir / "dataset.sqlite3", raw_audit["valid_rows"]):
        raise RuntimeError("persisted_dataset_validation_failed")

    metadata = {
        **metadata,
        "runner_version": RUNNER_VERSION,
        "source": {
            "path_name": source.name,
            "sha256": _sha256_file(source),
            **raw_audit,
        },
        "protocol": {
            "target_order": "UTC calendar date then raw source row",
            "visible_history": "same-user rows strictly before target UTC calendar date",
            "item_references": "other-user same-item rows strictly before target UTC calendar date",
            "target_review_text": "withheld; only digest retained in private artifacts",
            "target_rating": "withheld from Agent A; used only after prediction for scoring",
            "cold_start": "valid row with zero eligible prior same-user history",
            "memory": "disabled to prevent same-day generated-output leakage",
            "experiments": EXECUTION_PROTOCOL_DESCRIPTION,
            "normalized_source": "private SQLite artifact; raw review text is not copied to repository",
        },
        "counts": {
            "raw_rows": raw_audit["parsed_rows"],
            "valid_rows": raw_audit["valid_rows"],
            "not_evaluated_rows": raw_audit["rejected_rows"],
            "planned_valid_targets": raw_audit["valid_rows"],
        },
    }
    _write_json(run_dir / "metadata.json", metadata)
    return _PreparedRun(
        run_dir=run_dir,
        dataset_path=dataset_path,
        plan_path=local_dir / "plan.jsonl",
        status_path=run_dir / "status.jsonl",
    )


def _render_report(summary: dict, output_path: Path) -> None:
    lines = [
        "# Amazon raw dataset full evaluation",
        "",
        f"- Runner: `{summary['runner_version']}`",
        f"- Source rows: **{summary['coverage']['raw_rows']}**",
        f"- Valid raw rows: **{summary['coverage']['valid_rows']}**",
        f"- Explicitly not evaluated: **{summary['coverage']['not_evaluated_rows']}**",
        f"- Completed model outcomes: **{summary['coverage']['completed_model_rows']}**",
        f"- Failed model rows: **{summary['coverage']['failed_model_rows']}**",
        f"- Wall time (seconds): **{summary['runtime']['elapsed_seconds']:.1f}**",
        f"- LLM calls: **{summary['runtime']['llm_calls']}**",
        f"- Cost (USD): **{summary['runtime']['cost_usd']}** ({summary['runtime']['cost_status']})",
        "",
        "## Coverage and outcome status",
        "",
        "| status | count |",
        "|---|---:|",
    ]
    for key, value in summary["coverage"]["status_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Rating performance", "", "| cohort | n | MAE | RMSE | within ±0.5 | trend | Pearson |", "|---|---:|---:|---:|---:|---:|---:|"]
    for cohort in ("all_completed", "personalized", "cold_start"):
        metric = summary["rating"]["model"].get(cohort, {})
        lines.append(
            f"| {cohort} | {metric.get('n', 0)} | {metric.get('mae')} | "
            f"{metric.get('rmse')} | {metric.get('accuracy_±0.5')} | "
            f"{metric.get('trend_accuracy')} | {metric.get('pearson')} |"
        )
    lines += ["", "### Rating and history strata", "", "| stratum | n | MAE | RMSE | within ±0.5 | trend |", "|---|---:|---:|---:|---:|---:|"]
    for group_name, groups in (
        ("actual_rating", summary["rating"]["model"].get("actual_groups", {})),
        ("history_length", summary["rating"]["model"].get("history_groups", {})),
    ):
        for group, metric in groups.items():
            lines.append(
                f"| {group_name}:{group} | {metric.get('n', 0)} | {metric.get('mae')} | "
                f"{metric.get('rmse')} | {metric.get('accuracy_±0.5')} | "
                f"{metric.get('trend_accuracy')} |"
            )
    lines += ["", "## Baseline comparison (same completed rows)", "", "| baseline | n | MAE | RMSE | within ±0.5 |", "|---|---:|---:|---:|---:|"]
    for name, metric in summary["rating"]["baselines"].items():
        lines.append(
            f"| {name} | {metric.get('n', 0)} | {metric.get('mae')} | {metric.get('rmse')} | {metric.get('accuracy_±0.5')} |"
        )
    lines += ["", "## Comment tone/style proxy", "", "| actual-rating group | n | tone match to history | rating-tone match | length ratio | history-copy ratio |", "|---|---:|---:|---:|---:|---:|"]
    for group, metric in summary["sentiment"].items():
        lines.append(
            f"| {group} | {metric.get('n', 0)} | {metric.get('tone_match_to_history_rate')} | "
            f"{metric.get('rating_bucket_tone_match_rate')} | {metric.get('length_ratio_to_history_mean')} | "
            f"{metric.get('history_copy_ratio_mean')} |"
        )
    lines += ["", "## Historical 400-task comparison", "", "The historical values below are an explicitly labelled sample, not a full-dataset result.", "", "| run | n | MAE | RMSE | within ±0.5 | Pearson |", "|---|---:|---:|---:|---:|---:|"]
    historical = summary.get("historical_400")
    if historical:
        lines.append(
            f"| historical sample | {historical['n']} | {historical['mae']} | {historical['rmse']} | "
            f"{historical['accuracy_±0.5']} | {historical['pearson']} |"
        )
    lines += ["", "## Interpretation boundary", "", "This report measures predictive error and deterministic tone/style proxies. It does not prove that a generated review is written by a real person, and it does not treat the historical 400-task sample as full-dataset evidence.", ""]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_full_evaluation(raw_root: str | Path, output_root: str | Path,
                        api_key: str, *, chat_model: str,
                        base_url: str,
                        scratch_root: str | Path | None = None,
                        max_workers: int = DEFAULT_MAX_WORKERS,
                        max_in_flight: int | None = None) -> dict:
    try:
        max_workers = int(max_workers)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_max_workers") from exc
    if max_workers < 1:
        raise ValueError("invalid_max_workers")
    if max_in_flight is None:
        max_in_flight = max_workers * 2
    try:
        max_in_flight = int(max_in_flight)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_max_in_flight") from exc
    if max_in_flight < 1:
        raise ValueError("invalid_max_in_flight")
    if not chat_model or not base_url:
        raise ValueError("full_evaluation_model_config_required")
    if chat_model.casefold() in {"deepseek-chat", "deepseek-v3"}:
        raise ValueError("deepseek_not_allowed_for_full_evaluation")
    if chat_model.casefold() == DEEPSEEK_CURRENT_MODEL:
        normalized_base_url = base_url.rstrip("/")
        if normalized_base_url.casefold() == f"{DEEPSEEK_API_BASE_URL}/v1":
            normalized_base_url = DEEPSEEK_API_BASE_URL
        if normalized_base_url.casefold() != DEEPSEEK_API_BASE_URL:
            raise ValueError("deepseek_current_model_requires_official_base_url")
        base_url = normalized_base_url
    # Keep source-only dry runs independent of the LLM/framework dependency
    # stack. These imports are needed only after the private run is prepared.
    from comprehensive_evaluation import DeepSeekLLM, extract_prediction
    from improved_agent_with_quality import (
        ImprovedSimulationAgent,
        reference_overlap_ratio,
    )

    source = locate_amazon_source(raw_root)
    raw_audit = audit_amazon_source(source)
    metadata = {
        "chat_model": chat_model,
        "base_url": base_url,
        "model_release": (
            DEEPSEEK_MODEL_RELEASE
            if chat_model.casefold() == DEEPSEEK_CURRENT_MODEL
            else None
        ),
        "execution": {
            "max_workers": max_workers,
            "max_in_flight": max_in_flight,
            "worker_isolation": (
                "one SQLite read connection, temporal tool, Agent and LLM "
                "per worker; memory disabled"
            ),
            "status_writer": "single coordinator in completion order",
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    }
    prepared = _prepare_run(
        Path(output_root), source, raw_audit, metadata,
        scratch_root=scratch_root,
    )
    run_dir = prepared.run_dir
    item_metadata = load_item_metadata(raw_root)
    _write_json(run_dir / "item_metadata_manifest.json", {
        "item_count": len(item_metadata),
        "metadata_source": "meta_Musical_Instruments if present",
    })

    completed_targets = _completed_target_indexes(
        prepared.status_path, raw_audit["valid_rows"]
    )
    dataset = SQLiteAmazonDataset(prepared.dataset_path)
    global_priors = dataset.global_priors()
    dataset.close()
    started = time.time()
    _processed_now, usage = _run_bounded_workers(
        plan_path=prepared.plan_path,
        status_path=prepared.status_path,
        completed_targets=completed_targets,
        expected_count=raw_audit["valid_rows"],
        dataset_path=prepared.dataset_path,
        item_metadata=item_metadata,
        global_priors=global_priors,
        api_key=api_key,
        chat_model=chat_model,
        base_url=base_url,
        max_workers=max_workers,
        max_in_flight=max_in_flight,
        llm_class=DeepSeekLLM,
        agent_class=ImprovedSimulationAgent,
        extract_prediction=extract_prediction,
        reference_overlap_ratio=reference_overlap_ratio,
        started=started,
        total_rows=raw_audit["valid_rows"],
    )
    aggregates = _summarize_status(prepared.status_path, raw_audit)
    summary = {
        "runner_version": RUNNER_VERSION,
        "run_dir": str(run_dir),
        "coverage": aggregates["coverage"],
        "rating": aggregates["rating"],
        "sentiment": aggregates["sentiment"],
        "runtime": {
            "elapsed_seconds": time.time() - started,
            "max_workers": max_workers,
            "max_in_flight": max_in_flight,
            **usage,
            "llm_calls": usage.get("calls", 0),
            "llm_errors": usage.get("errors", 0),
            **_cost_summary(usage),
        },
        "historical_400": {
            "n": 400,
            "mae": 0.58625,
            "rmse": 0.8605957239029253,
            "accuracy_±0.5": 0.485,
            "pearson": 0.5678260043292725,
            "label": "historical sample only",
        },
    }
    _write_json(run_dir / "summary.json", summary)
    _render_report(summary, run_dir / "report.md")
    print("SUMMARY_PATH", run_dir / "summary.json")
    print(json.dumps(summary["coverage"], ensure_ascii=False, sort_keys=True))
    print(json.dumps(summary["rating"]["model"], ensure_ascii=False, sort_keys=True))
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run every valid Amazon raw review through Agent A.")
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--chat-model",
        default=DEEPSEEK_CURRENT_MODEL,
        help=("Current model name (default: deepseek-flash, served by "
              "DeepSeek-V4.1-Flash-1017)."),
    )
    parser.add_argument(
        "--base-url",
        default=DEEPSEEK_API_BASE_URL,
        help="Model endpoint (default: https://api.deepseek.com).",
    )
    parser.add_argument(
        "--scratch-root",
        default=None,
        help="Local staging directory for SQLite and plan artifacts.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=(
            "Maximum concurrent task workers (default: "
            f"{DEFAULT_MAX_WORKERS}). Each worker has its own read-only "
            "SQLite connection, Agent and LLM client."
        ),
    )
    parser.add_argument(
        "--max-in-flight",
        type=int,
        default=None,
        help=(
            "Maximum submitted-but-unpersisted tasks (default: twice "
            "--max-workers)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate source parsing and print counts without calling the model.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.dry_run:
        source = locate_amazon_source(args.raw_root)
        audit = audit_amazon_source(source)
        print(json.dumps({
            "runner_version": RUNNER_VERSION,
            "source_name": source.name,
            "parsed_rows": audit["parsed_rows"],
            "valid_rows": audit["valid_rows"],
            "rejected_rows": audit["rejected_rows"],
            "rejected_by_reason": audit["rejected_by_reason"],
            "target_rows": audit["valid_rows"],
            "first_target_date": audit["first_target_date"],
            "last_target_date": audit["last_target_date"],
        }, ensure_ascii=False, sort_keys=True))
        return 0
    if not args.output_root:
        print("ERROR: --output-root is required unless --dry-run is used")
        return 2
    if not args.chat_model or not args.base_url:
        print("ERROR: --chat-model and --base-url must not be empty")
        return 2
    if args.chat_model.casefold() in {"deepseek-chat", "deepseek-v3"}:
        print("ERROR: the legacy DeepSeek model is not approved; use deepseek-flash")
        return 2
    if args.max_workers < 1:
        print("ERROR: --max-workers must be at least 1")
        return 2
    if args.max_in_flight is not None and args.max_in_flight < 1:
        print("ERROR: --max-in-flight must be at least 1")
        return 2
    api_key = args.api_key or os.environ.get("LLM_API_KEY", "")
    if not api_key:
        api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("ERROR: LLM_API_KEY or OPENAI_API_KEY is missing")
        return 2
    run_full_evaluation(
        args.raw_root,
        args.output_root,
        api_key,
        chat_model=args.chat_model,
        base_url=args.base_url,
        scratch_root=args.scratch_root,
        max_workers=args.max_workers,
        max_in_flight=args.max_in_flight,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
