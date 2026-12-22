"""Side-by-side RAG benchmark comparing vector-only, BM25, hybrid RRF, and hybrid+rerank."""

from __future__ import annotations

from typing import Any

from preppilot.config import Settings
from preppilot.db.sqlite_store import SQLiteStore
from preppilot.evaluation.dataset import DEFAULT_EVAL_CASES
from preppilot.evaluation.metrics import (
    is_chunk_relevant,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_latencies,
)
from preppilot.evaluation.ragas_eval import evaluate_faithfulness_and_relevance
from preppilot.rag.pipeline import RAGPipeline
from preppilot.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode


class RAGBenchmark:
    """Evaluates retrieval modes across Precision@K, Recall@K, MRR, latency, and faithfulness."""

    def __init__(
        self,
        settings: Settings,
        store: SQLiteStore,
        retriever: HybridRetriever,
        rag: RAGPipeline,
    ) -> None:
        self.settings = settings
        self.store = store
        self.retriever = retriever
        self.rag = rag

    def run(
        self,
        *,
        name: str = "PrepPilot Retrieval Comparison",
        cases: list[dict[str, Any]] | None = None,
        modes: list[RetrievalMode] | None = None,
        top_k: int = 5,
        include_rag_quality: bool = True,
        use_ragas: bool = False,
    ) -> dict[str, Any]:
        eval_cases = cases or DEFAULT_EVAL_CASES
        eval_modes: list[RetrievalMode] = modes or [
            "vector_only",
            "bm25_only",
            "hybrid_rrf",
            "hybrid_rrf_rerank",
        ]

        all_corpus_chunks = self.store.get_all_chunks()
        summary_by_mode: dict[str, Any] = {}
        details: list[dict[str, Any]] = []

        for mode in eval_modes:
            p_scores: list[float] = []
            r_scores: list[float] = []
            rr_scores: list[float] = []
            latencies: list[float] = []
            faith_scores: list[float] = []
            rel_scores: list[float] = []
            rag_eval_backend = "none"

            for case in eval_cases:
                keywords = case.get("expected_keywords", [])
                min_hits = int(case.get("min_keyword_hits", 1))
                subject = case.get("subject")

                # Ground-truth relevant chunk set from corpus matching subject + expected keywords
                relevant_ids = {
                    c["chunk_id"]
                    for c in all_corpus_chunks
                    if (not subject or c["subject"] == subject)
                    and is_chunk_relevant(c["text"], keywords, min_hits=min_hits)
                }
                if not relevant_ids:
                    # Skip cases whose subject notes haven't been uploaded yet
                    continue

                resp = self.retriever.retrieve(
                    case["question"],
                    mode=mode,
                    top_k=top_k,
                    subject=None,  # Search full corpus to test real cross-subject ranking
                )
                ret_ids = [c.chunk_id for c in resp.chunks]
                p_k = precision_at_k(ret_ids, relevant_ids, top_k)
                r_k = recall_at_k(ret_ids, relevant_ids, top_k)
                rr = reciprocal_rank(ret_ids, relevant_ids)
                lat = resp.latency_ms["total_ms"]

                p_scores.append(p_k)
                r_scores.append(r_k)
                rr_scores.append(rr)
                latencies.append(lat)

                rag_quality: dict[str, Any] | None = None
                if include_rag_quality:
                    rag_out = self.rag.ask(
                        question=case["question"],
                        mode=mode,
                        top_k=top_k,
                        persist=False,
                    )
                    contexts = [c["text"] for c in rag_out["citations"]]
                    rag_quality = evaluate_faithfulness_and_relevance(
                        question=case["question"],
                        answer=rag_out["answer"],
                        contexts=contexts,
                        groq_api_key=self.rag.llm.api_key,
                        groq_model=self.rag.llm.model,
                        use_ragas=use_ragas,
                    )
                    faith_scores.append(rag_quality["faithfulness"])
                    rel_scores.append(rag_quality["answer_relevancy"])
                    rag_eval_backend = rag_quality["backend"]

                details.append(
                    {
                        "mode": mode,
                        "case_id": case["id"],
                        "subject": subject,
                        "question": case["question"],
                        "relevant_count": len(relevant_ids),
                        "precision_at_k": round(p_k, 4),
                        "recall_at_k": round(r_k, 4),
                        "reciprocal_rank": round(rr, 4),
                        "latency_ms": round(lat, 2),
                        "top_source": (
                            f"{resp.chunks[0].filename} (p.{resp.chunks[0].page_number})"
                            if resp.chunks
                            else "none"
                        ),
                        "rag_quality": rag_quality,
                    }
                )

            n = len(p_scores)
            summary_by_mode[mode] = {
                "evaluated_cases": n,
                "precision_at_k": round(sum(p_scores) / n, 4) if n else 0.0,
                "recall_at_k": round(sum(r_scores) / n, 4) if n else 0.0,
                "mrr": round(sum(rr_scores) / n, 4) if n else 0.0,
                "latency": summarize_latencies(latencies),
                "faithfulness": round(sum(faith_scores) / len(faith_scores), 4)
                if faith_scores
                else None,
                "answer_relevancy": round(sum(rel_scores) / len(rel_scores), 4)
                if rel_scores
                else None,
                "rag_eval_backend": rag_eval_backend,
            }

        return self.store.save_evaluation_run(
            name=name,
            top_k=top_k,
            modes=list(eval_modes),
            summary=summary_by_mode,
            details=details,
        )
