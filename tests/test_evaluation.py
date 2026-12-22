"""Tests for Precision@K, Recall@K, MRR, latency stats, RAGAS proxy, and benchmark runner."""

from __future__ import annotations

from preppilot.api.state import AppContainer
from preppilot.evaluation.metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    summarize_latencies,
)
from preppilot.evaluation.ragas_eval import evaluate_faithfulness_and_relevance


def test_ir_metrics_exact_math() -> None:
    retrieved = ["d1", "d2", "d3", "d4"]
    relevant = {"d2", "d4", "d9"}
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 2) == 1 / 3
    assert mean_reciprocal_rank([retrieved, ["d9", "d1"]], [relevant, {"d9"}]) == 0.75

    lat = summarize_latencies([10.0, 20.0, 30.0, 100.0])
    assert lat["min_ms"] == 10.0
    assert lat["max_ms"] == 100.0
    assert lat["avg_ms"] == 40.0


def test_rag_quality_proxy_and_benchmark_comparison(seeded_container: AppContainer) -> None:
    quality = evaluate_faithfulness_and_relevance(
        question="What are ACID properties?",
        answer="ACID properties ensure atomicity (all-or-nothing transactions) and durability (committed updates survive crashes).",
        contexts=["ACID properties: Atomicity ensures all-or-nothing transactions. Durability guarantees committed updates survive crashes."],
    )
    assert quality["faithfulness"] > 0.7
    assert quality["answer_relevancy"] > 0.5

    run = seeded_container.benchmark.run(
        name="Test Comparison",
        modes=["vector_only", "hybrid_rrf", "hybrid_rrf_rerank"],
        top_k=3,
        include_rag_quality=True,
        use_ragas=False,
    )
    assert set(run["summary"].keys()) == {"vector_only", "hybrid_rrf", "hybrid_rrf_rerank"}
    for mode, stats in run["summary"].items():
        assert stats["evaluated_cases"] >= 5
        assert 0.0 <= stats["mrr"] <= 1.0
        assert stats["faithfulness"] is not None
