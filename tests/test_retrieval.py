"""Tests for FAISS vector search, BM25, RRF fusion, reranking, and subject filtering."""

from __future__ import annotations

from preppilot.api.state import AppContainer
from preppilot.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_boosts_items_ranked_high_in_both_lists() -> None:
    a = {"chunk_id": "a"}
    b = {"chunk_id": "b"}
    c = {"chunk_id": "c"}
    fused = reciprocal_rank_fusion(
        {
            "vector": [(a, 0.9), (b, 0.7)],
            "bm25": [(b, 5.2), (c, 3.1)],
        },
        k=60,
    )
    ids = [item.chunk["chunk_id"] for item in fused]
    assert ids[0] == "b"
    assert fused[0].ranks == {"vector": 2, "bm25": 1}


def test_all_four_retrieval_modes_and_subject_filter(seeded_container: AppContainer) -> None:
    query = "How does Java HashMap convert colliding bucket linked lists into red-black trees?"
    for mode in ("vector_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_rerank"):
        resp = seeded_container.retriever.retrieve(query, mode=mode, top_k=3)
        assert len(resp.chunks) >= 1
        subjects_found = [ch.subject for ch in resp.chunks]
        assert "Java" in subjects_found, f"Expected Java in top-3 for {mode}, got {subjects_found}"
        assert "total_ms" in resp.latency_ms

    filtered = seeded_container.retriever.retrieve(
        "transactions ACID isolation",
        mode="hybrid_rrf_rerank",
        top_k=3,
        subject="DBMS",
    )
    assert len(filtered.chunks) >= 1
    assert all(ch.subject == "DBMS" for ch in filtered.chunks)
