"""Reciprocal Rank Fusion (RRF) for combining heterogeneous retrieval rankings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class FusedCandidate:
    """Candidate chunk with fused RRF score and provenance ranks/scores."""

    chunk: dict[str, Any]
    rrf_score: float
    ranks: dict[str, int] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[tuple[dict[str, Any], float]]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[FusedCandidate]:
    """Fuse ranked lists using weighted Reciprocal Rank Fusion.

    RRF(d) = sum_{r in lists} weight_r / (k + rank_r(d)), where rank_r(d) is 1-based.
    """
    if k <= 0:
        raise ValueError("RRF constant k must be positive.")

    w_map = weights or {}
    merged: dict[str, FusedCandidate] = {}

    for source_name, items in ranked_lists.items():
        weight = float(w_map.get(source_name, 1.0))
        for rank_1based, (chunk, score) in enumerate(items, start=1):
            cid = chunk["chunk_id"]
            if cid not in merged:
                merged[cid] = FusedCandidate(chunk=chunk, rrf_score=0.0)
            entry = merged[cid]
            entry.rrf_score += weight / (k + rank_1based)
            entry.ranks[source_name] = rank_1based
            entry.scores[source_name] = float(score)

    return sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)
