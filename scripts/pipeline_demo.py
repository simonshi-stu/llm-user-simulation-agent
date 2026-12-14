"""End-to-end offline pipeline: dataset -> generation -> export -> scoring.

Run from the repository root::

    python -m scripts.pipeline_demo

Steps (no network, no API key, deterministic):

1. Build the small synthetic, time-split dataset from the committed fixture in
   ``p1_smoke.build_synthetic_provider`` (6 tasks, 3 target users, train/
   validation/test split by date). Every prediction only sees reviews dated
   before its target.
2. Write the held-out labels (``labels.jsonl``: example id, true stars,
   ``task_index`` and ``context_sha256``) from the fixture's groundtruth.
   Labels are never given to the generator.
3. Run the reliable generation workflow with the deterministic fake model and
   export a ``simulation_run.v1`` artifact via ``user_simulator_project``.
4. Write a user-history-mean baseline (``baseline/predictions.jsonl``) from
   the same strictly-earlier history; users with no history fall back to the
   fixed global prior.
5. Run the evaluation module as a separate process
   (``python -m amazon_eval_agent score``) on both inputs and print the table.

All outputs go to a new directory under the gitignored ``runs/`` folder. The
fake model always answers 4 stars, so the numbers show that the pipeline is
wired correctly; they say nothing about real model quality.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = REPO_ROOT / "evaluation" / "amazon_instruments"
RUNS_ROOT = REPO_ROOT / "runs"
MAX_TASKS = 6


def _example_id(task_index: int) -> str:
    return f"task-{task_index:04d}"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _resolve_output(output_dir: str | None) -> Path:
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = RUNS_ROOT / f"pipeline_demo-{stamp}"
    else:
        output = Path(output_dir)
        if not output.is_absolute():
            output = REPO_ROOT / output
    output = output.resolve()
    try:
        output.relative_to(RUNS_ROOT.resolve())
    except ValueError:
        raise SystemExit("pipeline_demo: --output-dir must be inside runs/") from None
    if output.exists():
        raise SystemExit("pipeline_demo: output directory already exists")
    return output


def build_dataset_and_labels(output: Path):
    """Build the fixture under ``output/dataset`` and write ``labels.jsonl``."""
    from p1_smoke import build_synthetic_provider

    dataset_dir = output / "dataset"
    provider = build_synthetic_provider(dataset_dir)
    contexts = provider.contexts_in_execution_order()[:MAX_TASKS]
    labels = []
    for context in contexts:
        truth = json.loads(
            (dataset_dir / "groundtruth" / f"{context.task_index}.json").read_text(
                encoding="utf-8"
            )
        )
        labels.append(
            {
                "example_id": _example_id(context.task_index),
                "stars": int(truth["stars"]),
                "task_index": context.task_index,
                "context_sha256": context.context_sha256,
                "split": context.split,
            }
        )
    _write_jsonl(output / "labels.jsonl", labels)
    return contexts


def write_baseline(output: Path, contexts) -> Path:
    """User-history mean from strictly earlier reviews; global prior fallback."""
    from user_simulator_project.export import SYNTHETIC_GLOBAL_PRIOR

    rows = []
    for context in contexts:
        mean = context.trusted_history_stats.get("mean_stars")
        if mean is None:
            status, stars = "global_prior_fallback", float(SYNTHETIC_GLOBAL_PRIOR)
        else:
            status, stars = "user_history_mean", float(mean)
        rows.append(
            {
                "example_id": _example_id(context.task_index),
                "prediction": {"status": status, "stars": stars, "review": None},
            }
        )
    path = output / "baseline" / "predictions.jsonl"
    _write_jsonl(path, rows)
    return path


def run_generation(output: Path):
    from user_simulator_project.export import export_synthetic

    return export_synthetic(output / "generation", max_tasks=MAX_TASKS)


def run_evaluation(output: Path, baseline: Path) -> str:
    evaluation_dir = output / "evaluation"
    evaluation_dir.mkdir()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(EVAL_ROOT), env.get("PYTHONPATH", "")) if part
    )
    command = [
        sys.executable,
        "-m",
        "amazon_eval_agent",
        "score",
        "--labels",
        str(output / "labels.jsonl"),
        "--input",
        f"fake_model={output / 'generation'}",
        "--input",
        f"user_history_mean={baseline}",
        "--output",
        str(evaluation_dir / "score.json"),
    ]
    proc = subprocess.run(
        command, cwd=EVAL_ROOT, env=env, capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise SystemExit("pipeline_demo: evaluation failed: " + proc.stderr.strip())
    table = proc.stdout.strip()
    (evaluation_dir / "score_table.md").write_text(
        table + "\n", encoding="utf-8", newline="\n"
    )
    return table


def run(output_dir: str | None = None) -> Path:
    output = _resolve_output(output_dir)
    output.mkdir(parents=True)
    completed = False
    try:
        contexts = build_dataset_and_labels(output)
        export = run_generation(output)
        baseline = write_baseline(output, contexts)
        table = run_evaluation(output, baseline)
        completed = True
    finally:
        if not completed:
            # Only the directory this run just created (resolved, inside runs/).
            shutil.rmtree(output, ignore_errors=True)
    splits: dict[str, int] = {}
    for context in contexts:
        splits[context.split] = splits.get(context.split, 0) + 1
    print(
        f"dataset: {len(contexts)} tasks from the committed synthetic fixture, "
        "split by date ("
        + ", ".join(f"{k}={v}" for k, v in sorted(splits.items()))
        + ")"
    )
    print(
        "generation: simulation_run.v1 exported "
        f"(source_kind={export.source_kind}, records={export.record_count}, "
        + ", ".join(f"{k}={v}" for k, v in export.status_counts.items())
        + ")"
    )
    print("evaluation (python -m amazon_eval_agent score):")
    print(table)
    print(
        "note: the fake model always answers 4 stars; this checks the wiring, "
        "not model quality."
    )
    print(f"outputs: runs/{output.relative_to(RUNS_ROOT.resolve()).as_posix()}")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.pipeline_demo",
        description="Offline end-to-end demo: synthetic dataset -> fake-model "
        "generation -> simulation_run.v1 -> independent scoring.",
    )
    parser.add_argument(
        "--output-dir",
        help="New directory inside runs/ (default: runs/pipeline_demo-<UTC time>).",
    )
    args = parser.parse_args(argv)
    run(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
