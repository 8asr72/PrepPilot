"""Unified retrieval pipeline combining FAISS, BM25, RRF, and Cross-Encoder reranking."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from preppilot.config import Settings
from preppilot.retrieval.bm25_store import BM25Store
from preppilot.retrieval.embeddings import EmbeddingProvider
from preppilot.retrieval.reranker import RerankerProvider
from preppilot.retrieval.rrf import reciprocal_rank_fusion
from preppilot.retrieval.vector_store import FAISSVectorStore

RetrievalMode = Literal["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_rerank"]


@dataclass(slots=True)
class RetrievedChunk:
    """Single retrieved passage enriched with per-stage scores and ranks."""

    chunk_id: str
    doc_id: str
    filename: str
    subject: str
    page_number: int
    chunk_index: int
    text: str
    final_score: float
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_citation(self) -> dict[str, Any]:
        snippet = self.text[:320].strip()
        if len(self.text) > 320:
            snippet += "..."
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "subject": self.subject,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "final_score": round(self.final_score, 4),
            "vector_score": round(self.vector_score, 4) if self.vector_score is not None else None,
            "bm25_score": round(self.bm25_score, 4) if self.bm25_score is not None else None,
            "rrf_score": round(self.rrf_score, 5) if self.rrf_score is not None else None,
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score is not None else None,
            "vector_rank": self.vector_rank,
            "bm25_rank": self.bm25_rank,
            "snippet": snippet,
            "text": self.text,
        }


@dataclass(slots=True)
class RetrievalResponse:
    """Output of a retrieval pass with exact stage latency telemetry."""

    query: str
    mode: RetrievalMode
    chunks: list[RetrievedChunk]
    latency_ms: dict[str, float]
    embedder_backend: str
    reranker_backend: str

    def to_meta(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "result_count": len(self.chunks),
            "latency_ms": {k: round(v, 2) for k, v in self.latency_ms.items()},
            "embedder_backend": self.embedder_backend,
            "reranker_backend": self.reranker_backend,
        }


class HybridRetriever:
    """Coordinates dense FAISS search, sparse BM25, RRF fusion, and reranking."""

    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider,
        reranker: RerankerProvider,
        existing_chunks: list[dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.reranker = reranker
        self._lock = threading.RLock()

        sig = f"{embedder.backend_name}:{embedder.model_name}"
        self.vector_store = FAISSVectorStore(
            index_dir=settings.indexes_dir,
            dimension=embedder.dimension,
            embedder_signature=sig,
        )
        self.bm25_store = BM25Store(index_dir=settings.indexes_dir)

        vec_loaded = self.vector_store.load()
        bm25_loaded = self.bm25_store.load()

        if existing_chunks is not None:
            needs_rebuild = (
                not vec_loaded
                or not bm25_loaded
                or self.vector_store.size != len(existing_chunks)
                or self.bm25_store.size != len(existing_chunks)
            )
            if needs_rebuild:
                self.rebuild(existing_chunks)

    @property
    def total_chunks(self) -> int:
        return self.vector_store.size

    def add_chunks(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return
        with self._lock:
            vectors = self.embedder.embed_texts([c["text"] for c in chunks])
            self.vector_store.add(chunks, vectors)
            self.bm25_store.add(chunks)

    def rebuild(self, chunks: list[dict[str, Any]]) -> None:
        with self._lock:
            if chunks:
                vectors = self.embedder.embed_texts([c["text"] for c in chunks])
            else:
                vectors = None
            self.vector_store.rebuild(chunks, vectors)
            self.bm25_store.rebuild(chunks)

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rrf_rerank",
        top_k: int | None = None,
        candidate_k: int | None = None,
        subject: str | None = None,
        doc_ids: list[str] | None = None,
        rrf_k: int | None = None,
    ) -> RetrievalResponse:
        """Execute the requested retrieval pipeline and measure stage latencies."""
        t_start = time.perf_counter()
        k_final = top_k if top_k is not None else self.settings.default_top_k
        k_cand = max(
            k_final,
            candidate_k if candidate_k is not None else self.settings.initial_candidate_k,
        )
        k_rrf = rrf_k if rrf_k is not None else self.settings.rrf_k
        doc_filter = set(doc_ids) if doc_ids else None

        latencies: dict[str, float] = {
            "embed_ms": 0.0,
            "vector_ms": 0.0,
            "bm25_ms": 0.0,
            "rrf_ms": 0.0,
            "rerank_ms": 0.0,
        }

        vector_hits: list[tuple[dict[str, Any], float]] = []
        bm25_hits: list[tuple[dict[str, Any], float]] = []

        if mode in ("vector_only", "hybrid_rrf", "hybrid_rrf_rerank"):
            t0 = time.perf_counter()
            q_vec = self.embedder.embed_query(query)
            latencies["embed_ms"] = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            vector_hits = self.vector_store.search(
                q_vec,
                top_k=k_cand if mode != "vector_only" else k_final,
                subject=subject,
                doc_ids=doc_filter,
            )
            latencies["vector_ms"] = (time.perf_counter() - t1) * 1000.0

        if mode in ("bm25_only", "hybrid_rrf", "hybrid_rrf_rerank"):
            t2 = time.perf_counter()
            bm25_hits = self.bm25_store.search(
                query,
                top_k=k_cand if mode != "bm25_only" else k_final,
                subject=subject,
                doc_ids=doc_filter,
            )
            latencies["bm25_ms"] = (time.perf_counter() - t2) * 1000.0

        final_chunks: list[RetrievedChunk] = []

        if mode == "vector_only":
            for rank, (chunk, score) in enumerate(vector_hits[:k_final], start=1):
                final_chunks.append(
                    RetrievedChunk(
                        chunk_id=chunk["chunk_id"],
                        doc_id=chunk["doc_id"],
                        filename=chunk["filename"],
                        subject=chunk["subject"],
                        page_number=int(chunk["page_number"]),
                        chunk_index=int(chunk["chunk_index"]),
                        text=chunk["text"],
                        final_score=score,
                        vector_score=score,
                        vector_rank=rank,
                        metadata=chunk.get("metadata", {}),
                    )
                )

        elif mode == "bm25_only":
            for rank, (chunk, score) in enumerate(bm25_hits[:k_final], start=1):
                final_chunks.append(
                    RetrievedChunk(
                        chunk_id=chunk["chunk_id"],
                        doc_id=chunk["doc_id"],
                        filename=chunk["filename"],
                        subject=chunk["subject"],
                        page_number=int(chunk["page_number"]),
                        chunk_index=int(chunk["chunk_index"]),
                        text=chunk["text"],
                        final_score=score,
                        bm25_score=score,
                        bm25_rank=rank,
                        metadata=chunk.get("metadata", {}),
                    )
                )

        else:
            t3 = time.perf_counter()
            fused = reciprocal_rank_fusion(
                {"vector": vector_hits, "bm25": bm25_hits},
                k=k_rrf,
            )
            latencies["rrf_ms"] = (time.perf_counter() - t3) * 1000.0

            candidates = fused[:k_cand]
            if mode == "hybrid_rrf_rerank" and candidates:
                t4 = time.perf_counter()
                rerank_scores = self.reranker.score_pairs(
                    query, [c.chunk["text"] for c in candidates]
                )
                latencies["rerank_ms"] = (time.perf_counter() - t4) * 1000.0

                scored = list(zip(candidates, rerank_scores))
                # Sort primarily by Cross-Encoder relevance score, breaking ties with RRF
                scored.sort(key=lambda pair: (pair[1], pair[0].rrf_score), reverse=True)
                for cand, r_score in scored[:k_final]:
                    chunk = cand.chunk
                    final_chunks.append(
                        RetrievedChunk(
                            chunk_id=chunk["chunk_id"],
                            doc_id=chunk["doc_id"],
                            filename=chunk["filename"],
                            subject=chunk["subject"],
                            page_number=int(chunk["page_number"]),
                            chunk_index=int(chunk["chunk_index"]),
                            text=chunk["text"],
                            final_score=float(r_score),
                            vector_score=cand.scores.get("vector"),
                            bm25_score=cand.scores.get("bm25"),
                            rrf_score=cand.rrf_score,
                            rerank_score=float(r_score),
                            vector_rank=cand.ranks.get("vector"),
                            bm25_rank=cand.ranks.get("bm25"),
                            metadata=chunk.get("metadata", {}),
                        )
                    )
            else:
                for cand in candidates[:k_final]:
                    chunk = cand.chunk
                    final_chunks.append(
                        RetrievedChunk(
                            chunk_id=chunk["chunk_id"],
                            doc_id=chunk["doc_id"],
                            filename=chunk["filename"],
                            subject=chunk["subject"],
                            page_number=int(chunk["page_number"]),
                            chunk_index=int(chunk["chunk_index"]),
                            text=chunk["text"],
                            final_score=cand.rrf_score,
                            vector_score=cand.scores.get("vector"),
                            bm25_score=cand.scores.get("bm25"),
                            rrf_score=cand.rrf_score,
                            vector_rank=cand.ranks.get("vector"),
                            bm25_rank=cand.ranks.get("bm25"),
                            metadata=chunk.get("metadata", {}),
                        )
                    )

        latencies["total_ms"] = (time.perf_counter() - t_start) * 1000.0
        return RetrievalResponse(
            query=query,
            mode=mode,
            chunks=final_chunks,
            latency_ms=latencies,
            embedder_backend=self.embedder.model_name,
            reranker_backend=(
                self.reranker.model_name if mode == "hybrid_rrf_rerank" else "none"
            ),
        )
