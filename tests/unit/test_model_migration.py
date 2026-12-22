"""The promotion gate: which comparisons pass, and what a report says."""

from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from ragforge.domain.contracts import MigrationReport
from ragforge.evaluation.retrieval import EvaluationReport, QueryResult
from ragforge.orchestration.model_migration import CONFIGURATIONS, compare, format_report

SHA = "a" * 64


def evaluation(model: str, ndcg: Sequence[float], recall: float = 0.8) -> EvaluationReport:
    return EvaluationReport(
        evaluation_run_id=uuid4(),
        label="vector",
        method="vector",
        reranker=None,
        model=model,
        fingerprint=SHA,
        corpus_sha256=SHA,
        k=10,
        queries=len(ndcg),
        unanswerable=[],
        metrics={"recall": recall, "mrr": 0.5, "ndcg": sum(ndcg) / len(ndcg)},
        mean_latency_ms=1.0,
        results=[
            QueryResult(
                example_id=f"q{index}",
                relevant_chunks=1,
                relevant_ranks=[1],
                metrics={"recall": recall, "mrr": 0.5, "ndcg": value},
            )
            for index, value in enumerate(ndcg)
        ],
    )


def test_a_comparison_counts_questions_and_names_both_evaluations() -> None:
    old, new = evaluation("old@1", [0.5, 0.5, 0.5, 0.5]), evaluation("new@1", [0.6, 0.4, 0.5, 0.9])
    [item], failures = compare([old], [new], 0.0)
    assert failures == []
    assert (item.better, item.worse, item.tied) == (2, 1, 1)
    assert item.incumbent_evaluation_run_id == old.evaluation_run_id
    assert item.candidate_evaluation_run_id == new.evaluation_run_id
    assert (item.incumbent["ndcg"], item.candidate["ndcg"]) == (0.5, pytest.approx(0.6))


@pytest.mark.parametrize(
    ("ndcg", "recall", "allowed", "failed"),
    [
        (0.50, 0.80, 0.0, []),  # an equal candidate is good enough
        (0.48, 0.80, 0.02, []),  # exactly the allowed loss, despite rounding
        (0.47, 0.80, 0.02, ["ndcg"]),
        (0.90, 0.70, 0.02, ["recall"]),  # a gain elsewhere does not pay for a loss
        (0.10, 0.10, 0.02, ["recall", "ndcg"]),
        (0.10, 0.10, 1.0, []),
    ],
)
def test_the_gate_fails_on_any_loss_above_the_allowance(
    ndcg: float, recall: float, allowed: float, failed: list[str]
) -> None:
    _, failures = compare(
        [evaluation("old@1", [0.5])], [evaluation("new@1", [ndcg], recall)], allowed
    )
    assert [failure.split(": ")[1].split("@")[0] for failure in failures] == failed


def test_only_configurations_that_use_a_model_are_compared() -> None:
    assert {request.method for request in CONFIGURATIONS} == {"vector", "hybrid"}
    with pytest.raises(ValueError):  # a missing evaluation is never read as a pass
        compare([evaluation("old@1", [0.5])], [], 0.02)


def test_a_report_shows_its_verdict_and_its_reasons() -> None:
    comparisons, failures = compare(
        [evaluation("old@1", [0.5])], [evaluation("new@1", [0.25])], 0.02
    )
    report = MigrationReport(
        report_id=uuid4(),
        migration_id=uuid4(),
        dataset="q.jsonl",
        dataset_sha256=SHA,
        corpus_sha256=SHA,
        chunk_set_count=3,
        query_count=1,
        k=10,
        max_regression=0.02,
        passed=False,
        failures=failures,
        comparisons=comparisons,
        created_at=datetime.now(UTC),
    )
    shown = format_report(report)
    assert "FAILED (allowed regression 0.02)" in shown
    assert "vector: ndcg@10 fell from 0.5000 to 0.2500" in shown
    assert "0 better, 1 worse, 0 tied" in shown and "-0.250" in shown
