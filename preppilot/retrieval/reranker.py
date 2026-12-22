"""Cross-Encoder reranking with transparent lexical fallback for offline tests."""

from __future__ import annotations

import logging
import math
from typing import Protocol

from preppilot.retrieval.bm25_store import tokenize_technical

logger = logging.getLogger(__name__)


class RerankerProvider(Protocol):
    """Protocol for query-passage pair rerankers."""

    backend_name: str
    model_name: str
    is_fallback: bool
    fallback_reason: str | None

    def score_pairs(self, query: str, passages: list[str]) -> list[float]: ...


def _sigmoid(x: float) -> float:
    x_clamped = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x_clamped))


class CrossEncoderReranker:
    """Pairwise Cross-Encoder reranker using Sentence Transformers CrossEncoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder

        self.backend_name = "cross_encoder"
        self.model_name = model_name
        self.is_fallback = False
        self.fallback_reason: str | None = None
        self._model = CrossEncoder(model_name)

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        logits = self._model.predict(pairs, show_progress_bar=False)
        # Convert logits to calibrated [0, 1] relevance scores
        return [_sigmoid(float(s)) for s in logits]


class LexicalReranker:
    """Deterministic query-passage overlap reranker used offline or in unit tests."""

    def __init__(self, fallback_reason: str | None = None) -> None:
        self.backend_name = "lexical"
        self.model_name = "lexical-coverage-bigram-reranker"
        self.is_fallback = fallback_reason is not None
        self.fallback_reason = fallback_reason

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        q_tokens = tokenize_technical(query)
        if not q_tokens:
            return [0.0 for _ in passages]
        q_set = set(q_tokens)
        q_bigrams = {(q_tokens[i], q_tokens[i + 1]) for i in range(len(q_tokens) - 1)}
        q_lower = query.lower().strip()

        scores: list[float] = []
        for passage in passages:
            p_tokens = tokenize_technical(passage)
            p_set = set(p_tokens)
            overlap = len(q_set & p_set) / len(q_set)

            bigram_score = 0.0
            if q_bigrams and len(p_tokens) >= 2:
                p_bigrams = {
                    (p_tokens[i], p_tokens[i + 1]) for i in range(len(p_tokens) - 1)
                }
                bigram_score = len(q_bigrams & p_bigrams) / len(q_bigrams)

            phrase_bonus = 0.15 if (len(q_lower) >= 6 and q_lower in passage.lower()) else 0.0
            raw = min(1.0, 0.65 * overlap + 0.25 * bigram_score + phrase_bonus)
            scores.append(round(raw, 6))
        return scores


def create_reranker(
    *,
    backend: str = "cross_encoder",
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    auto_fallback: bool = True,
) -> RerankerProvider:
    """Instantiate the configured reranker with optional safe offline fallback."""
    if backend == "lexical":
        return LexicalReranker()
    try:
        logger.info("Loading Cross-Encoder reranker model: %s", model_name)
        return CrossEncoderReranker(model_name=model_name)
    except Exception as exc:
        if not auto_fallback:
            raise
        reason = f"Failed to load CrossEncoder '{model_name}': {exc}"
        logger.warning("%s. Falling back to LexicalReranker.", reason)
        return LexicalReranker(fallback_reason=reason)
