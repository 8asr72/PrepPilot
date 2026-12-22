"""Semantic embedding providers (Sentence Transformers + local deterministic fallback)."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol implemented by all text embedding backends."""

    backend_name: str
    model_name: str
    dimension: int
    is_fallback: bool
    fallback_reason: str | None

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Semantic embeddings powered by HuggingFace Sentence Transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.backend_name = "sentence_transformers"
        self.model_name = model_name
        self.is_fallback = False
        self.fallback_reason: str | None = None
        self._model = SentenceTransformer(model_name)
        if hasattr(self._model, "get_embedding_dimension"):
            dim = self._model.get_embedding_dimension()
        else:
            dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            probe = self._model.encode(["dimension probe"], normalize_embeddings=True)
            dim = int(probe.shape[1])
        self.dimension = int(dim)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9+#._-]*")
_STOPWORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to",
        "in", "on", "for", "with", "by", "as", "at", "from", "that", "this",
        "it", "be", "can", "will", "into", "their", "they", "them", "we", "you",
        "what", "which", "who", "how", "when", "where", "why", "does", "do",
    }
)


class LocalHashEmbedder:
    """Offline signed feature-hashing embedder using words + character n-grams.

    Produces L2-normalized float32 vectors suitable for cosine similarity search
    without network access. Used for automated tests and explicit offline demos.
    """

    def __init__(
        self,
        dimension: int = 384,
        fallback_reason: str | None = None,
    ) -> None:
        self.backend_name = "local_hash"
        self.model_name = f"local-hash-ngram-{dimension}"
        self.dimension = dimension
        self.is_fallback = fallback_reason is not None
        self.fallback_reason = fallback_reason

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little", signed=False)
        bucket = value % self.dimension
        sign = 1.0 if ((value >> 32) & 1) == 0 else -1.0
        return bucket, sign

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        lower = text.lower()
        tokens = [t for t in _TOKEN_RE.findall(lower) if t not in _STOPWORDS]
        if not tokens:
            tokens = _TOKEN_RE.findall(lower)

        # Unigrams (weighted higher for exact technical terms)
        for tok in tokens:
            bucket, sign = self._hash_feature(f"w:{tok}")
            vec[bucket] += sign * 2.0
            # Mild subword character 3/4-grams for morphology similarity
            if len(tok) >= 4:
                for n in (3, 4):
                    for i in range(len(tok) - n + 1):
                        g = tok[i : i + n]
                        b, s = self._hash_feature(f"c{n}:{g}")
                        vec[b] += s * 0.4

        # Bigrams for multi-word CS concepts (e.g., "binary tree", "page fault")
        for i in range(len(tokens) - 1):
            b, s = self._hash_feature(f"bg:{tokens[i]}_{tokens[i + 1]}")
            vec[b] += s * 1.2

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


def create_embedder(
    *,
    backend: str = "sentence_transformers",
    model_name: str = "all-MiniLM-L6-v2",
    auto_fallback: bool = True,
) -> EmbeddingProvider:
    """Instantiate the configured embedding backend with optional safe fallback."""
    if backend == "local_hash":
        return LocalHashEmbedder()

    try:
        logger.info("Loading SentenceTransformer embedding model: %s", model_name)
        return SentenceTransformerEmbedder(model_name=model_name)
    except Exception as exc:
        if not auto_fallback:
            raise
        reason = f"Failed to load SentenceTransformer '{model_name}': {exc}"
        logger.warning("%s. Falling back to LocalHashEmbedder.", reason)
        return LocalHashEmbedder(fallback_reason=reason)
