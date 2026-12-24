"""Retrieval-Augmented Generation (RAG) pipeline with conversation memory & citations."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from preppilot.config import Settings
from preppilot.db.sqlite_store import SQLiteStore
from preppilot.llm import prompts
from preppilot.llm.groq_client import GroqLLMClient
from preppilot.retrieval.bm25_store import tokenize_technical
from preppilot.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode, RetrievedChunk

logger = logging.getLogger(__name__)

_FOLLOW_UP_PRONOUNS = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|above|previous|former|latter|more about|example of|difference from|compare it|why so|elaborate|explain more)\b",
    re.IGNORECASE,
)

ABSTENTION_MESSAGE = (
    "I could not find sufficient relevant information in your uploaded study materials "
    "to answer this question reliably. Please upload notes covering this topic or broaden "
    "your subject filter."
)

_LLM_ABSTENTION_RE = re.compile(
    r"(?:"
    r"could not find sufficient (?:relevant )?information in your uploaded"
    r"|couldn'?t find sufficient (?:relevant )?information in your uploaded"
    r"|do(?:es)? not contain (?:sufficient|enough) information"
    r"|don'?t contain (?:sufficient|enough) information"
    r"|not (?:covered|found|mentioned|discussed) in (?:your uploaded|the provided) (?:study )?(?:materials|documents|notes|context|passages)"
    r"|insufficient information in (?:your uploaded|the provided)"
    r")",
    re.IGNORECASE,
)


def _is_llm_abstention(text: str) -> bool:
    """Detect when a grounded LLM reply abstains due to missing uploaded notes."""
    if not text:
        return False
    return bool(_LLM_ABSTENTION_RE.search(text[:500]))


def _extractive_fallback_answer(
    question: str, chunks: list[RetrievedChunk], explanation_style: str = "concise"
) -> str:
    """Grounded extractive synthesis used ONLY when Groq API key is not configured.

    Extracts the most relevant sentences verbatim from retrieved chunks with
    [Source N] citations so answers remain strictly source-grounded with zero
    hallucinations even in offline mode.
    """
    q_tokens = set(tokenize_technical(question))
    selected_bullets: list[str] = []

    for idx, ch in enumerate(chunks[:4], start=1):
        sentences = re.split(r"(?<=[.!?])\s+|\n+", ch.text)
        scored_sents: list[tuple[float, str]] = []
        for s in sentences:
            s_clean = s.strip()
            if len(s_clean) < 20:
                continue
            s_tokens = set(tokenize_technical(s_clean))
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            scored_sents.append((overlap, s_clean))
        scored_sents.sort(key=lambda pair: pair[0], reverse=True)
        top_n = 2 if explanation_style == "detailed" else 1
        for _, sent in scored_sents[:top_n]:
            selected_bullets.append(
                f"- {sent} [Source {idx} — {ch.filename}, p.{ch.page_number}]"
            )

    if not selected_bullets:
        return ABSTENTION_MESSAGE

    header = (
        "**Offline Extractive Mode** *(Set `GROQ_API_KEY` in `.env` or sidebar settings "
        "for full LLM-synthesized answers.)*\n\n"
        "Based strictly on your uploaded materials:\n"
    )
    if explanation_style == "step_by_step":
        numbered = "\n".join(
            f"{i}. {b[2:]}" for i, b in enumerate(selected_bullets, start=1)
        )
        return header + "\n" + numbered
    return header + "\n".join(selected_bullets)


def _heuristic_rewrite_query(question: str, history: list[dict[str, str]]) -> str:
    """Resolve short follow-up questions using recent user topic terms when offline."""
    if not history:
        return question
    if len(question.split()) > 12 and not _FOLLOW_UP_PRONOUNS.search(question):
        return question
    last_user_msgs = [m["content"] for m in history if m["role"] == "user"]
    if not last_user_msgs:
        return question
    anchor = last_user_msgs[-1].strip()
    if len(anchor) > 120:
        anchor = anchor[:120]
    if anchor.lower() == question.strip().lower():
        return question
    if _FOLLOW_UP_PRONOUNS.search(question) or len(question.split()) <= 5:
        return f"{anchor} — {question}"
    return question


class RAGPipeline:
    """Orchestrates query rewriting, hybrid retrieval, grounded generation, and memory."""

    def __init__(
        self,
        settings: Settings,
        store: SQLiteStore,
        retriever: HybridRetriever,
        llm: GroqLLMClient,
    ) -> None:
        self.settings = settings
        self.store = store
        self.retriever = retriever
        self.llm = llm

    def _contextualize_query(
        self, question: str, history: list[dict[str, str]]
    ) -> str:
        if not history:
            return question
        needs_rewrite = len(question.split()) <= 7 or bool(
            _FOLLOW_UP_PRONOUNS.search(question)
        )
        if not needs_rewrite:
            return question
        if self.llm.is_configured:
            try:
                prompt = prompts.build_query_rewrite_prompt(question, history)
                resp = self.llm.generate(
                    prompt=prompt,
                    system_prompt="You rewrite follow-up questions into standalone search queries.",
                    temperature=0.0,
                    max_tokens=120,
                )
                rewritten = resp.text.strip().strip('"').strip("'")
                if rewritten and len(rewritten) >= 4:
                    return rewritten
            except Exception as exc:
                logger.warning("Query rewrite via Groq failed, using heuristic: %s", exc)
        return _heuristic_rewrite_query(question, history)

    def _is_context_sufficient(
        self, query: str, chunks: list[RetrievedChunk], mode: RetrievalMode
    ) -> bool:
        if not chunks:
            return False
        top = chunks[0]
        if mode == "bm25_only":
            return top.final_score > 0.0
        if mode == "vector_only":
            min_sim = (
                0.22
                if self.retriever.embedder.backend_name == "sentence_transformers"
                else 0.08
            )
            return top.final_score >= min_sim
        if mode == "hybrid_rrf":
            q_toks = set(tokenize_technical(query))
            c_toks = set(tokenize_technical(" ".join(c.text for c in chunks[:2])))
            overlap = len(q_toks & c_toks) / max(1, len(q_toks))
            vec_ok = (top.vector_score or 0.0) >= 0.20
            return overlap >= 0.15 or vec_ok
        # hybrid_rrf_rerank
        if self.retriever.reranker.backend_name == "cross_encoder":
            return top.final_score >= max(0.05, self.settings.min_relevance_score * 0.5)
        q_toks = set(tokenize_technical(query))
        c_toks = set(tokenize_technical(top.text))
        overlap = len(q_toks & c_toks) / max(1, len(q_toks))
        return top.final_score >= 0.22 or overlap >= 0.34 or (top.vector_score or 0.0) >= 0.28

    def _expand_short_chunks(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Expand short intro/heading chunks with the next chunk on the same page.

        Prevents orphaned headings (e.g., an intro naming 'ACID properties' whose
        definitions sit in the immediately following chunk) from starving the LLM.
        """
        if not chunks:
            return chunks
        doc_ids = list({c.doc_id for c in chunks if len(c.text) < 480})
        if not doc_ids:
            return chunks
        sibling_map: dict[tuple[str, int, int], dict[str, Any]] = {}
        for row in self.store.get_all_chunks(doc_ids=doc_ids):
            sibling_map[(row["doc_id"], int(row["page_number"]), int(row["chunk_index"]))] = row

        expanded: list[RetrievedChunk] = []
        for ch in chunks:
            if len(ch.text) < 480:
                nxt = sibling_map.get((ch.doc_id, ch.page_number, ch.chunk_index + 1))
                if nxt and nxt["text"].strip() not in ch.text:
                    merged_text = ch.text.rstrip() + "\n\n" + nxt["text"].lstrip()
                    expanded.append(
                        RetrievedChunk(
                            chunk_id=ch.chunk_id,
                            doc_id=ch.doc_id,
                            filename=ch.filename,
                            subject=ch.subject,
                            page_number=ch.page_number,
                            chunk_index=ch.chunk_index,
                            text=merged_text,
                            final_score=ch.final_score,
                            vector_score=ch.vector_score,
                            bm25_score=ch.bm25_score,
                            rrf_score=ch.rrf_score,
                            rerank_score=ch.rerank_score,
                            vector_rank=ch.vector_rank,
                            bm25_rank=ch.bm25_rank,
                            metadata=ch.metadata,
                        )
                    )
                    continue
            expanded.append(ch)
        return expanded

    def ask(
        self,
        *,
        question: str,
        session_id: str | None = None,
        subject: str | None = None,
        doc_ids: list[str] | None = None,
        mode: RetrievalMode = "hybrid_rrf_rerank",
        top_k: int | None = None,
        explanation_style: str = "concise",
        allow_general_knowledge: bool = False,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Execute a full conversational RAG turn and optionally persist it in SQLite."""
        t_total = time.perf_counter()
        if persist and session_id:
            session = self.store.get_chat_session(session_id)
            if not session:
                session = self.store.create_chat_session(
                    title=question[:60], subject_filter=subject
                )
                session_id = session["session_id"]
        elif persist:
            session = self.store.create_chat_session(
                title=question[:60], subject_filter=subject
            )
            session_id = session["session_id"]

        history: list[dict[str, str]] = []
        if session_id:
            past = self.store.get_chat_messages(session_id, limit=8)
            history = [{"role": m["role"], "content": m["content"]} for m in past]
            if persist and not past:
                self.store.update_chat_session_title(session_id, question[:60])

        rewritten_query = self._contextualize_query(question, history)
        retrieval = self.retriever.retrieve(
            rewritten_query,
            mode=mode,
            top_k=top_k or self.settings.default_top_k,
            subject=subject,
            doc_ids=doc_ids,
        )

        context_chunks = self._expand_short_chunks(retrieval.chunks)
        sufficient = self._is_context_sufficient(rewritten_query, context_chunks, mode)
        llm_latency_ms = 0.0
        provider = "abstention"
        model_name = "none"
        insufficient_context = not sufficient
        source_mode = "notes"

        if not sufficient:
            if allow_general_knowledge and self.llm.is_configured:
                try:
                    gen_prompt = prompts.build_general_knowledge_prompt(
                        question=question,
                        history=history,
                        explanation_style=explanation_style,
                    )
                    llm_resp = self.llm.generate(
                        prompt=gen_prompt,
                        system_prompt=prompts.SYSTEM_GENERAL_KNOWLEDGE,
                    )
                    answer = llm_resp.text
                    llm_latency_ms = llm_resp.latency_ms
                    provider = llm_resp.provider
                    model_name = llm_resp.model
                    citations = []
                    source_mode = "general_ai"
                except Exception as exc:
                    logger.exception("Groq general knowledge fallback failed.")
                    answer = (
                        f"*Groq API error ({exc}).*\n\n" + ABSTENTION_MESSAGE
                    )
                    citations = [c.to_citation() for c in context_chunks[:2]]
                    source_mode = "notes_missing"
            elif allow_general_knowledge and not self.llm.is_configured:
                answer = (
                    "I could not find sufficient relevant information in your uploaded study materials, "
                    "and general AI fallback requires a configured `GROQ_API_KEY` (set it in `.env` or Sidebar Settings)."
                )
                citations = [c.to_citation() for c in context_chunks[:2]]
                source_mode = "notes_missing"
            else:
                answer = ABSTENTION_MESSAGE
                citations = [c.to_citation() for c in context_chunks[:2]]
                source_mode = "notes_missing"
        elif self.llm.is_configured:
            try:
                prompt = prompts.build_rag_prompt(
                    question=question,
                    chunks=context_chunks,
                    history=history,
                    explanation_style=explanation_style,
                )
                llm_resp = self.llm.generate(
                    prompt=prompt,
                    system_prompt=prompts.SYSTEM_RAG_GROUNDED,
                )
                answer = llm_resp.text
                llm_latency_ms = llm_resp.latency_ms
                provider = llm_resp.provider
                model_name = llm_resp.model
                citations = [c.to_citation() for c in context_chunks]

                if _is_llm_abstention(answer):
                    insufficient_context = True
                    if allow_general_knowledge:
                        try:
                            gen_prompt = prompts.build_general_knowledge_prompt(
                                question=question,
                                history=history,
                                explanation_style=explanation_style,
                            )
                            gen_resp = self.llm.generate(
                                prompt=gen_prompt,
                                system_prompt=prompts.SYSTEM_GENERAL_KNOWLEDGE,
                            )
                            answer = gen_resp.text
                            llm_latency_ms += gen_resp.latency_ms
                            provider = gen_resp.provider
                            model_name = gen_resp.model
                            citations = []
                            source_mode = "general_ai"
                        except Exception as gen_exc:
                            logger.exception(
                                "Groq general knowledge fallback after abstention failed."
                            )
                            answer = f"*Groq API error ({gen_exc}).*\n\n" + answer
                            citations = [c.to_citation() for c in context_chunks[:2]]
                            source_mode = "notes_missing"
                    else:
                        source_mode = "notes_missing"
            except Exception as exc:
                logger.exception("Groq generation failed; returning grounded extractive fallback.")
                answer = (
                    f"*Groq API error ({exc}). Falling back to grounded extractive mode.*\n\n"
                    + _extractive_fallback_answer(
                        rewritten_query, context_chunks, explanation_style
                    )
                )
                provider = "offline_extractive"
                model_name = "extractive-fallback"
                citations = [c.to_citation() for c in context_chunks]
        else:
            answer = _extractive_fallback_answer(
                rewritten_query, context_chunks, explanation_style
            )
            provider = "offline_extractive"
            model_name = "extractive-fallback"
            citations = [c.to_citation() for c in context_chunks]

        total_ms = (time.perf_counter() - t_total) * 1000.0
        meta = retrieval.to_meta()
        meta["latency_ms"]["llm_ms"] = round(llm_latency_ms, 2)
        meta["latency_ms"]["end_to_end_ms"] = round(total_ms, 2)
        meta["provider"] = provider
        meta["model"] = model_name
        meta["insufficient_context"] = insufficient_context
        meta["source_mode"] = source_mode
        meta["allow_general_knowledge"] = allow_general_knowledge
        meta["rewritten_query"] = rewritten_query

        if persist and session_id:
            self.store.add_chat_message(
                session_id=session_id,
                role="user",
                content=question,
                rewritten_query=rewritten_query,
            )
            self.store.add_chat_message(
                session_id=session_id,
                role="assistant",
                content=answer,
                rewritten_query=rewritten_query,
                citations=citations,
                retrieval_meta=meta,
            )

        return {
            "session_id": session_id,
            "question": question,
            "rewritten_query": rewritten_query,
            "answer": answer,
            "citations": citations,
            "insufficient_context": insufficient_context,
            "source_mode": source_mode,
            "provider": provider,
            "model": model_name,
            "retrieval_meta": meta,
        }
