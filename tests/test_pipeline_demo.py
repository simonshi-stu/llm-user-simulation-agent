"""End-to-end test for ``python -m scripts.pipeline_demo`` (offline)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run_dir():
    name = f"_pytest-pipeline-{uuid.uuid4().hex[:12]}"
    path = REPO_ROOT / "runs" / name
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_pipeline_demo_end_to_end(run_dir: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.pipeline_demo",
            "--output-dir",
            f"runs/{run_dir.name}",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "source_kind=fake_on_synthetic, records=6" in out
    assert "| fake_model | 6 | 5 | 83% | 1.000 | 1.183 | 20% | 80% | 0.600 | 83% |" in out
    assert (
        "| user_history_mean | 6 | 6 | 100% | 0.917 | 1.116 | 33% | 67% | 0.306 | 0% |"
        in out
    )

    assert (run_dir / "generation" / "simulation_run.v1.json").is_file()
    assert (run_dir / "baseline" / "predictions.jsonl").is_file()
    report = json.loads((run_dir / "evaluation" / "score.json").read_text("utf-8"))
    systems = {row["name"]: row for row in report["systems"]}
    model = systems["fake_model"]
    assert model["id_alignment"] == "task_index+context_sha256"
    assert model["declared_source_kind"] == "fake_on_synthetic"
    assert model["status_counts"] == {"refused": 1, "success": 5}
    assert systems["user_history_mean"]["id_alignment"] == "exact_example_id"
    assert report["paired_on_common_examples"]["common_rated_count"] == 5


def test_pipeline_demo_refuses_output_outside_runs(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.pipeline_demo",
            "--output-dir",
            str(tmp_path / "elsewhere"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "must be inside runs/" in proc.stderr
    assert not (tmp_path / "elsewhere").exists()
