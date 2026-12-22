"""Information retrieval metrics: Precision@K, Recall@K, MRR, and latency summaries."""

from __future__ import annotations

import math
from typing import Sequence


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of the top-K retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top = list(retrieved_ids)[:k]
    if not top:
        return 0.0
    hits = sum(1 for item in top if item in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of all relevant items successfully retrieved in the top-K."""
    if not relevant_ids or k <= 0:
        return 0.0
    top = set(list(retrieved_ids)[:k])
    hits = len(top & relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: set[str]) -> float:
    """1 / rank of the first relevant item (1-based), or 0.0 if none found."""
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    all_retrieved: Sequence[Sequence[str]], all_relevant: Sequence[set[str]]
) -> float:
    """Mean Reciprocal Rank (MRR) across a batch of queries."""
    if not all_retrieved:
        return 0.0
    rr_sum = sum(
        reciprocal_rank(ret, rel) for ret, rel in zip(all_retrieved, all_relevant)
    )
    return rr_sum / len(all_retrieved)


def summarize_latencies(values_ms: Sequence[float]) -> dict[str, float]:
    """Compute average, min, max, and P95 latency in milliseconds."""
    if not values_ms:
        return {"avg_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(float(v) for v in values_ms)
    n = len(ordered)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return {
        "avg_ms": round(sum(ordered) / n, 2),
        "min_ms": round(ordered[0], 2),
        "max_ms": round(ordered[-1], 2),
        "p95_ms": round(ordered[p95_idx], 2),
    }


def is_chunk_relevant(chunk_text: str, keywords: Sequence[str], min_hits: int = 1) -> bool:
    """Check whether a retrieved chunk contains expected concept keywords."""
    if not keywords:
        return False
    lower = chunk_text.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return hits >= min(min_hits, len(keywords))
