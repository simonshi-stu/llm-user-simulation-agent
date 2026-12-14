"""Amazon instrument review evaluation and diagnostics agent (stage 1).

This project evaluates and diagnoses simulation results produced by a separate
user-simulation project. Stage 1 delivers a strict, versioned result-artifact
contract (``SimulationRunV1``) and a standalone validation CLI:

    py -m amazon_eval_agent validate --input <artifact.json>
    py -m amazon_eval_agent validate --check
    py -m amazon_eval_agent validate --dry-run

    py -m amazon_eval_agent score --labels <labels.jsonl> --input NAME=<run>

Scope honesty: ``validate`` checks artifact shape/safety only and computes no
metric. ``score`` computes rating error/coverage metrics against held-out
labels (see :mod:`amazon_eval_agent.scoring`). Neither calls a model, and
neither turns a declared source metadata field into evidence that a real
model ran. LLM explanation and human-confirmed export are later stages.
"""

__version__ = "0.1.0"
