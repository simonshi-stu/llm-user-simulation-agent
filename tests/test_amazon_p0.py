"""Offline checks for the public Amazon source adapter."""

import gzip
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

import pytest

from amazon_full_evaluation import (
    SQLiteAmazonDataset,
    SQLiteTemporalAmazonInteractionTool,
    _prepare_run,
    audit_amazon_source,
    locate_amazon_source,
    run_full_evaluation,
)
from amazon_p0 import _text_digest, normalize_amazon_row


def _epoch_seconds():
    return int(datetime(2023, 9, 12, tzinfo=timezone.utc).timestamp())  # noqa: UP017


def test_normalizer_supports_both_schemas_and_epoch_units():
    seconds = _epoch_seconds()
    rows = [{
        "reviewerID": "legacy-user",
        "asin": "legacy-item",
        "overall": 4,
        "reviewText": "legacy text",
        "unixReviewTime": seconds,
    }]
    for scale in (1_000, 1_000_000, 1_000_000_000):
        rows.append({
            "user_id": "new-user",
            "item_id": "new-item",
            "rating": 3,
            "text": "new text",
            "timestamp": seconds * scale,
        })

    for index, row in enumerate(rows):
        record, reason = normalize_amazon_row(row, index)
        assert reason is None
        assert record["timestamp"] == "2023-09-12"
        assert record["user_id"].startswith("u_")
        assert record["item_id"].startswith("i_")
        assert "reviewerID" not in record
        assert "asin" not in record


def test_invalid_timestamp_is_explicitly_rejected():
    record, reason = normalize_amazon_row(
        {
            "reviewerID": "user",
            "asin": "item",
            "overall": 5,
            "reviewText": "text",
            "unixReviewTime": "not-a-timestamp",
        },
        0,
    )

    assert record is None
    assert reason == "invalid_timestamp"


def test_full_runner_rejects_historical_deepseek_configuration():
    with pytest.raises(ValueError, match="deepseek_not_allowed"):
        run_full_evaluation(
            "private-source",
            "private-output",
            "private-key",
            chat_model="deepseek-chat",
            base_url="https://example.invalid/v1",
        )


def test_streaming_sqlite_dataset_preserves_temporal_boundaries(tmp_path):
    source = tmp_path / "Musical_Instruments.jsonl.gz"
    rows = [
        {
            "reviewerID": "user-1", "asin": "item-1", "overall": 5,
            "reviewText": "old user history", "unixReviewTime": 1609459200,
        },
        {
            "reviewerID": "user-2", "asin": "item-1", "overall": 2,
            "reviewText": "old item reference", "unixReviewTime": 1609545600,
        },
        {
            "reviewerID": "user-1", "asin": "item-2", "overall": 4,
            "reviewText": "same day history", "unixReviewTime": 1609545600,
        },
        {
            "reviewerID": "user-1", "asin": "item-1", "overall": 3,
            "reviewText": "target review", "unixReviewTime": 1609632000,
        },
        {
            "reviewerID": "user-3", "asin": "item-1", "overall": 1,
            "reviewText": "rejected row", "unixReviewTime": "invalid",
        },
    ]
    with gzip.open(source, "wt", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(json.dumps(row) + "\n" for row in rows))
    assert locate_amazon_source(tmp_path) == source

    audit = audit_amazon_source(source)
    assert audit["parsed_rows"] == 5
    assert audit["valid_rows"] == 4
    assert audit["rejected_by_reason"] == {"invalid_timestamp": 1}

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    dataset_path = run_dir / "dataset.sqlite3"
    SQLiteAmazonDataset.build(
        dataset_path, source, run_dir / "status.jsonl", audit
    )
    dataset = SQLiteAmazonDataset(dataset_path)
    try:
        assert dataset.count() == 4
        assert [row["raw_index"] for row in dataset.iter_plan_rows()] == [0, 1, 2, 3]

        target, reason = normalize_amazon_row(rows[2], 2)
        assert reason is None
        target = dict(target)
        target["raw_index"] = 2
        target["text_digest"] = _text_digest(target["text"])
        tool = SQLiteTemporalAmazonInteractionTool(dataset, {})
        history, references = tool.set_target(target)
        assert [row["_temporal_source_row_index"] for row in history] == [0]
        assert references == []
        target, reason = normalize_amazon_row(rows[3], 3)
        assert reason is None
        target = dict(target)
        target["raw_index"] = 3
        target["text_digest"] = _text_digest(target["text"])
        history, references = tool.set_target(target)
        assert [row["_temporal_source_row_index"] for row in history] == [0, 2]
        assert [row["_temporal_source_row_index"] for row in references] == [1]
        assert dataset.global_priors() == {
            "2021-01-01": None,
            "2021-01-02": 5.0,
            "2021-01-03": 11 / 3,
        }
    finally:
        dataset.close()


def test_prepare_run_stages_locally_and_accepts_empty_review_text(tmp_path):
    source = tmp_path / "Musical_Instruments.jsonl.gz"
    row = {
        "reviewerID": "user-1", "asin": "item-1", "overall": 5,
        "reviewText": "", "unixReviewTime": 1609459200,
    }
    with gzip.open(source, "wt", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row) + "\n")

    audit = audit_amazon_source(source)
    output_root = tmp_path / "output"
    scratch_root = tmp_path / "scratch"
    prepared = _prepare_run(
        output_root,
        source,
        audit,
        {"chat_model": "test", "base_url": "https://example.invalid"},
        scratch_root=scratch_root,
    )
    assert prepared.dataset_path.parent == scratch_root / prepared.run_dir.name
    assert prepared.plan_path.is_file()
    assert (prepared.run_dir / "dataset.sqlite3").is_file()
    dataset = SQLiteAmazonDataset(prepared.dataset_path)
    try:
        assert dataset.count() == 1
    finally:
        dataset.close()

    resumed = _prepare_run(
        output_root,
        source,
        audit,
        {"chat_model": "test", "base_url": "https://example.invalid"},
        scratch_root=scratch_root,
    )
    assert resumed.run_dir == prepared.run_dir


def test_full_runner_is_bounded_temporal_and_resumable(tmp_path, monkeypatch):
    import comprehensive_evaluation
    import improved_agent_with_quality

    source = tmp_path / "Musical_Instruments.jsonl.gz"
    rows = [
        {
            "reviewerID": "user-1", "asin": "item-1", "overall": 5,
            "reviewText": "synthetic row zero", "unixReviewTime": 1609459200,
        },
        {
            "reviewerID": "user-1", "asin": "item-1", "overall": 4,
            "reviewText": "synthetic row one", "unixReviewTime": 1609545600,
        },
        {
            "reviewerID": "user-1", "asin": "item-2", "overall": 3,
            "reviewText": "synthetic row two same day", "unixReviewTime": 1609545600,
        },
        {
            "reviewerID": "user-2", "asin": "item-1", "overall": 2,
            "reviewText": "synthetic row three", "unixReviewTime": 1609632000,
        },
        {
            "reviewerID": "user-3", "asin": "item-1", "overall": 1,
            "reviewText": "synthetic row four", "unixReviewTime": 1609632000,
        },
    ]
    with gzip.open(source, "wt", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(json.dumps(row) + "\n" for row in rows))

    class FakeLLM:
        instances: ClassVar[list] = []

        def __init__(self, **_kwargs):
            self.calls = 0
            FakeLLM.instances.append(self)

        def __call__(self, *_args, **_kwargs):
            self.calls += 1
            return "{}"

        def usage_stats(self):
            return {
                "calls": self.calls,
                "errors": 0,
                "retries": 0,
                "latency_seconds": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "reasoning_tokens": 0,
                "token_usage_available": False,
            }

    class FakeAgent:
        lock = threading.Lock()
        active = 0
        max_active = 0
        observed: ClassVar[dict] = {}

        def __init__(self, llm, **kwargs):
            assert kwargs["use_memory"] is False
            self.llm = llm
            self.last_diagnostics = {}
            self.task = {}
            self.interaction_tool = None

        def workflow(self):
            with FakeAgent.lock:
                FakeAgent.active += 1
                FakeAgent.max_active = max(FakeAgent.max_active, FakeAgent.active)
            try:
                history = self.interaction_tool.get_reviews(
                    user_id=self.task["user_id"]
                )
                references = self.interaction_tool.get_reviews(
                    item_id=self.task["item_id"]
                )
                FakeAgent.observed[self.task["task_index"]] = {
                    "history": [
                        row["_temporal_source_row_index"] for row in history
                    ],
                    "references": [
                        row["_temporal_source_row_index"] for row in references
                    ],
                }
                self.llm([])
                time.sleep(0.03)
                self.last_diagnostics = {
                    "quality_status": "success",
                    "reason": "synthetic_success",
                }
                return {"stars": 4.0, "review": "synthetic generated review"}
            finally:
                with FakeAgent.lock:
                    FakeAgent.active -= 1

    monkeypatch.setattr(comprehensive_evaluation, "DeepSeekLLM", FakeLLM)
    monkeypatch.setattr(
        improved_agent_with_quality, "ImprovedSimulationAgent", FakeAgent
    )
    output_root = tmp_path / "output"
    scratch_root = tmp_path / "scratch"
    summary = run_full_evaluation(
        tmp_path,
        output_root,
        "synthetic-key",
        chat_model="synthetic-model",
        base_url="https://example.invalid",
        scratch_root=scratch_root,
        max_workers=2,
        max_in_flight=2,
    )

    assert FakeAgent.max_active == 2
    assert summary["coverage"]["completed_model_rows"] == len(rows)
    assert summary["coverage"]["failed_model_rows"] == 0
    assert summary["runtime"]["llm_calls"] == len(rows)
    assert FakeAgent.observed[1]["history"] == [0]
    assert FakeAgent.observed[2]["history"] == [0]
    assert FakeAgent.observed[2]["references"] == []
    assert FakeAgent.observed[3]["references"] == [0, 1]
    assert FakeAgent.observed[4]["references"] == [0, 1]

    metadata = json.loads(
        (Path(summary["run_dir"]) / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["execution"]["max_workers"] == 2
    assert metadata["execution"]["max_in_flight"] == 2
    status_rows = [
        json.loads(line)
        for line in (Path(summary["run_dir"]) / "status.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    assert len(status_rows) == len(rows)
    assert {row["target_index"] for row in status_rows} == set(range(len(rows)))

    # A completed run is made resumable by removing only its final summaries;
    # no target should be submitted again.
    (Path(summary["run_dir"]) / "summary.json").unlink()
    (Path(summary["run_dir"]) / "report.md").unlink()
    resumed = run_full_evaluation(
        tmp_path,
        output_root,
        "synthetic-key",
        chat_model="synthetic-model",
        base_url="https://example.invalid",
        scratch_root=scratch_root,
        max_workers=2,
        max_in_flight=2,
    )
    assert resumed["run_dir"] == summary["run_dir"]
    assert resumed["runtime"]["llm_calls"] == 0
    assert len(FakeLLM.instances) == 2
