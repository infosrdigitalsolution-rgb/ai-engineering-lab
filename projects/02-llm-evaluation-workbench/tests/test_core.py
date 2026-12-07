import json
import pytest

from eval_workbench.core import (
    EchoProvider, EvalCase, compare_reports, load_dataset, run_evaluation, token_f1
)


def test_dataset_loads_and_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(
        '{"id":"a","input":"hello","reference":"hello"}\n'
        '{"id":"a","input":"again","reference":"again"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_dataset(path)


def test_token_f1_is_one_for_identical_text():
    assert token_f1("the quick fox", "the quick fox") == pytest.approx(1.0)


def test_token_f1_handles_partial_overlap():
    assert token_f1("red blue", "red green") == pytest.approx(0.5)


def test_echo_provider_produces_perfect_report():
    cases = [EvalCase("1", "Paris", "Paris"), EvalCase("2", "Tokyo", "Tokyo")]
    report = run_evaluation(cases, EchoProvider())
    assert report["metrics"]["exact_match"] == 1.0
    assert report["metrics"]["token_f1"] == 1.0
    assert report["case_count"] == 2


def test_baseline_comparison_detects_regression():
    baseline = {"metrics": {"token_f1": 0.95}}
    current = {"metrics": {"token_f1": 0.90}}
    result = compare_reports(current, baseline, max_score_drop=0.02)
    assert result["passed"] is False
