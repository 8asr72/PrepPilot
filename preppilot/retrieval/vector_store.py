"""FAISS vector store using IndexFlatIP on L2-normalized vectors (cosine similarity)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np


class FAISSVectorStore:
    """Persistent cosine-similarity vector database backed by FAISS."""

    def __init__(self, index_dir: Path, dimension: int, embedder_signature: str) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "faiss.index"
        self.meta_path = self.index_dir / "faiss_meta.json"
        self.dimension = int(dimension)
        self.embedder_signature = embedder_signature
        self._lock = threading.RLock()
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dimension)
        self._chunks: list[dict[str, Any]] = []

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        arr = np.ascontiguousarray(arr)
        faiss.normalize_L2(arr)
        return arr

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._chunks)

    def load(self) -> bool:
        """Load persisted index if it exists and matches current embedder signature.

        Returns True if loaded successfully, False if missing or incompatible.
        """
        with self._lock:
            if not (self.index_path.exists() and self.meta_path.exists()):
                return False
            try:
                payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if payload.get("embedder_signature") != self.embedder_signature:
                    return False
                if int(payload.get("dimension", -1)) != self.dimension:
                    return False
                idx = faiss.read_index(str(self.index_path))
                chunks = payload.get("chunks", [])
                if idx.ntotal != len(chunks):
                    return False
                self._index = idx
                self._chunks = chunks
                return True
            except Exception:
                return False

    def save(self) -> None:
        """Persist FAISS index and parallel chunk metadata list."""
        with self._lock:
            faiss.write_index(self._index, str(self.index_path))
            payload = {
                "dimension": self.dimension,
                "embedder_signature": self.embedder_signature,
                "chunks": self._chunks,
            }
            self.meta_path.write_text(json.dumps(payload), encoding="utf-8")

    def add(self, chunks: list[dict[str, Any]], vectors: np.ndarray) -> None:
        """Add normalized vectors and chunk metadata to the FAISS index."""
        if not chunks:
            return
        norm_vecs = self._normalize(vectors)
        if norm_vecs.shape[0] != len(chunks):
            raise ValueError("Vector count does not match chunk count.")
        if norm_vecs.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension mismatch: expected {self.dimension}, got {norm_vecs.shape[1]}"
            )
        with self._lock:
            self._index.add(norm_vecs)
            self._chunks.extend(chunks)
            self.save()

    def rebuild(self, chunks: list[dict[str, Any]], vectors: np.ndarray | None) -> None:
        """Replace the entire FAISS index from scratch."""
        with self._lock:
            self._index = faiss.IndexFlatIP(self.dimension)
            self._chunks = []
            if chunks and vectors is not None and len(vectors) > 0:
                norm_vecs = self._normalize(vectors)
                self._index.add(norm_vecs)
                self._chunks = list(chunks)
            self.save()

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 20,
        subject: str | None = None,
        doc_ids: set[str] | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """Return top-k (chunk, cosine_similarity) pairs matching optional filters."""
        with self._lock:
            total = len(self._chunks)
            if total == 0:
                return []

            q = self._normalize(query_vector)
            has_filter = (subject is not None and subject.lower() != "all") or bool(doc_ids)
            fetch_k = total if has_filter else min(top_k, total)
            scores, indices = self._index.search(q, fetch_k)

            results: list[tuple[dict[str, Any], float]] = []
            for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
                if idx < 0 or idx >= total:
                    continue
                chunk = self._chunks[idx]
                if subject and subject.lower() != "all" and chunk["subject"] != subject:
                    continue
                if doc_ids and chunk["doc_id"] not in doc_ids:
                    continue
                # Clamp tiny float precision artifacts into [-1, 1]
                sim = max(-1.0, min(1.0, float(score)))
                results.append((chunk, sim))
                if len(results) >= top_k:
                    break
            return results
