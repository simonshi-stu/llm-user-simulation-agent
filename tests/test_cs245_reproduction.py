import json

import pytest

from cs245_reproduction import (
    ContractError,
    evaluate_recommendation,
    evaluate_user_modes,
    fixture_rec_rank,
    fixture_user_predict,
    parse_ranking,
    run_smoke,
    synthetic_fixtures,
    validate_ranking,
    validate_user_example,
)


def test_user_fixture_keeps_labels_out_of_inputs_and_runs_both_modes():
    examples, labels, _, _ = synthetic_fixtures()
    results = evaluate_user_modes(examples, labels, fixture_user_predict)

    assert set(results) == {"direct", "reflect"}
    assert results["direct"]["samples"] == 2
    assert results["direct"]["successes"] == 2
    assert results["reflect"]["coverage"] == 1.0
    assert all(row["generated_review"] for row in results["reflect"]["records"])


def test_user_rejects_future_history():
    examples, _, _, _ = synthetic_fixtures()
    examples[0]["history"][0]["timestamp"] = examples[0]["target_timestamp"]

    with pytest.raises(ContractError, match="history_not_strictly_prior"):
        validate_user_example(examples[0])


def test_user_rejects_nested_target_leakage():
    examples, _, _, _ = synthetic_fixtures()
    examples[0]["item_context"]["metadata"] = {"ground_truth": 5}

    with pytest.raises(ContractError, match="target_leakage_key"):
        validate_user_example(examples[0])


def test_ranking_requires_exact_candidate_permutation():
    candidates = ["a", "b", "c"]

    with pytest.raises(ContractError, match="ranking_length_mismatch"):
        validate_ranking(["a", "b"], candidates)
    with pytest.raises(ContractError, match="ranking_duplicate"):
        validate_ranking(["a", "a", "c"], candidates)
    with pytest.raises(ContractError, match="ranking_candidate_mismatch"):
        validate_ranking(["a", "b", "x"], candidates)


def test_ranking_parser_does_not_silently_repair_or_truncate():
    with pytest.raises(ContractError, match="ranking_length_mismatch"):
        parse_ranking('<final_ranking>["a", "b"]</final_ranking>', ["a", "b", "c"])


def test_recommendation_uses_item_id_not_candidate_position():
    _, _, examples, labels = synthetic_fixtures()
    assert examples[0]["candidates"][0]["item_id"] != labels[examples[0]["task_id"]]

    results = evaluate_recommendation(examples, labels, fixture_rec_rank)

    for scheme in ("direct", "batch_score", "friend"):
        assert results[scheme]["coverage"] == 1.0
        assert results[scheme]["hr_at_1"] == 1.0
        assert results[scheme]["metric_denominator"] == 1


def test_failed_recommendation_counts_as_miss_and_reports_reason():
    _, _, examples, labels = synthetic_fixtures()

    def broken_ranker(example, scheme):
        return [example["candidates"][0]["item_id"]]

    results = evaluate_recommendation(examples, labels, broken_ranker)

    assert results["direct"]["coverage"] == 0.0
    assert results["direct"]["hr_at_1"] == 0.0
    assert results["direct"]["failure_reasons"] == {"ranking_length_mismatch": 1}


def test_smoke_writes_receipt_and_manifest(tmp_path):
    receipt_path = run_smoke(tmp_path / "run")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    manifest = json.loads((receipt_path.parent / "SHA256SUMS.json").read_text(encoding="utf-8"))

    assert receipt["classification"] == "synthetic_fixture_interface_validation_only"
    assert receipt["quality_evidence"] is False
    assert receipt["model_lock"]["checkpoint_loaded"] is False
    assert receipt["user_simulation"]["direct"]["successes"] == 2
    assert receipt["recommendation"]["results"]["batch_score"]["successes"] == 1
    assert manifest["files"][0]["path"] == "smoke-receipt.json"
