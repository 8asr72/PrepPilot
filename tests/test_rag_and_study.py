"""Tests for grounded RAG Q&A, memory/follow-ups, abstention, and study assistant tools."""

from __future__ import annotations

from preppilot.api.state import AppContainer


def test_rag_answers_with_citations_and_persists_memory(seeded_container: AppContainer) -> None:
    r1 = seeded_container.rag.ask(
        question="Explain the ACID properties of database transactions.",
        mode="hybrid_rrf_rerank",
        subject="DBMS",
    )
    assert r1["session_id"]
    assert r1["insufficient_context"] is False
    assert r1["citations"]
    assert "[Source 1" in r1["answer"]

    # Repeating the exact same short query must not duplicate it as "q — q"
    from preppilot.rag.pipeline import _heuristic_rewrite_query
    assert _heuristic_rewrite_query("dbms", [{"role": "user", "content": "dbms"}]) == "dbms"

    # Follow-up question relying on session memory
    r2 = seeded_container.rag.ask(
        question="Give more details on it and durability.",
        session_id=r1["session_id"],
        mode="hybrid_rrf_rerank",
        subject="DBMS",
    )
    assert r2["session_id"] == r1["session_id"]
    assert "ACID" in r2["rewritten_query"]
    history = seeded_container.store.get_chat_messages(r1["session_id"])
    assert len(history) == 4


def test_rag_abstains_on_unrelated_query(seeded_container: AppContainer) -> None:
    res = seeded_container.rag.ask(
        question="What is the recipe for baking sourdough banana bread in Antarctica?",
        mode="hybrid_rrf_rerank",
    )
    assert res["insufficient_context"] is True
    assert "could not find sufficient" in res["answer"].lower()


def test_study_assistant_tools(seeded_container: AppContainer) -> None:
    q_res = seeded_container.study.generate_questions(
        topic="DBMS ACID transactions", difficulty="advanced", count=4, subject="DBMS"
    )
    assert len(q_res["questions"]) == 4

    ex_res = seeded_container.study.generate_exercises(
        topic="SQL window functions", difficulty="intermediate", count=3, subject="SQL"
    )
    assert len(ex_res["exercises"]) == 3

    docs = seeded_container.store.list_documents(subject="OS")
    sum_res = seeded_container.study.summarize_document(docs[0]["doc_id"])
    assert "OS" in sum_res["summary"]

    rel_res = seeded_container.study.suggest_related_topics(topic="Java HashMap", subject="Java")
    assert len(rel_res["related_topics"]) >= 3


def test_short_heading_chunk_expands_with_following_definition(container: AppContainer) -> None:
    content = (
        "DBMS Transactions and ACID Properties\n\n"
        "Relational DBMS engines enforce ACID properties for reliability.\n\n"
        "Atomicity guarantees all-or-nothing execution with undo logs. "
        "Consistency preserves integrity constraints across committed states. "
        "Isolation keeps concurrent transactions separated using locking or MVCC. "
        "Durability guarantees committed updates survive crashes via Write-Ahead Logging."
    ).encode("utf-8")
    container.ingestion.ingest_bytes(
        filename="acid_split.txt",
        content=content,
        subject="DBMS",
        strategy="recursive",
        chunk_size=330,
        chunk_overlap=40,
    )
    res = container.rag.ask(
        question="What is ACID in DBMS?",
        mode="hybrid_rrf_rerank",
        top_k=1,
        persist=False,
    )
    combined = " ".join(c["text"].lower() for c in res["citations"])
    assert "atomicity" in combined
    assert "durability" in combined


def test_summarize_uses_stored_chunks_for_scanned_pdf(container: AppContainer, tmp_path) -> None:
    import io
    import pymupdf as fitz
    from PIL import Image
    from preppilot.ingestion.pipeline import IngestionPipeline

    img = Image.new("RGB", (300, 150), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    scanned_pdf = tmp_path / "scanned_notes.pdf"
    doc = fitz.open()
    page = doc.new_page(width=300, height=150)
    page.insert_image(fitz.Rect(0, 0, 300, 150), stream=buf.getvalue())
    doc.save(str(scanned_pdf))
    doc.close()

    pipe = IngestionPipeline(
        settings=container.settings,
        store=container.store,
        retriever=container.retriever,
        vision_transcriber_provider=lambda: (
            lambda b, m, h: "Backpropagation computes gradients via chain rule and updates weights."
        ),
    )
    ingested = pipe.ingest_file(file_path=scanned_pdf, subject="General")
    summary = container.study.summarize_document(ingested["doc_id"])
    assert "Backpropagation" in summary["summary"]
    assert "chain rule" in summary["summary"]


def test_summarize_document_uses_map_reduce_for_long_docs(container: AppContainer) -> None:
    from preppilot.llm.groq_client import LLMResponse

    long_section = "Relational database indexing with B+ trees minimizes disk I/O operations. " * 180
    long_text = (long_section + "\n\n") * 2  # > 25,000 chars -> 3 map sections + 1 reduce call
    assert len(long_text) > 12000

    ingested = container.ingestion.ingest_bytes(
        filename="long_dbms.txt",
        content=long_text.encode("utf-8"),
        subject="DBMS",
        chunk_size=1200,
        chunk_overlap=100,
    )

    recorded_prompts: list[str] = []

    class FakeConfiguredLLM:
        is_configured = True

        def generate(self, *, prompt: str, max_tokens: int | None = None, **kwargs) -> LLMResponse:
            recorded_prompts.append(prompt)
            if "Summarize section " in prompt:
                return LLMResponse(
                    text=f"Partial summary {len(recorded_prompts)}.",
                    model="fake-llm",
                    provider="groq",
                    latency_ms=1.0,
                )
            return LLMResponse(
                text="Final combined summary of B+ trees and indexing.",
                model="fake-llm",
                provider="groq",
                latency_ms=1.0,
            )

    orig_llm = container.study.llm
    container.study.llm = FakeConfiguredLLM()  # type: ignore[assignment]
    try:
        res = container.study.summarize_document(ingested["doc_id"])
    finally:
        container.study.llm = orig_llm

    assert res["provider"] == "groq_map_reduce"
    assert "Final combined summary" in res["summary"]
    section_calls = [p for p in recorded_prompts if "Summarize section " in p]
    assert len(section_calls) >= 2
    assert len(recorded_prompts) == len(section_calls) + 1


def test_partial_match_abstention_triggers_general_ai_or_fixes_badge(
    container: AppContainer,
) -> None:
    from preppilot.llm import prompts
    from preppilot.llm.groq_client import LLMResponse

    # Index Python notes covering ONLY GIL/generators (no frameworks).
    container.ingestion.ingest_bytes(
        filename="python_gil.txt",
        content=(
            "Python GIL ensures only one thread executes Python bytecode at a time. "
            "Generators yield items lazily to reduce memory usage."
        ).encode("utf-8"),
        subject="Python",
    )

    class AbstainThenAnswerLLM:
        is_configured = True

        def __init__(self) -> None:
            self.system_prompts: list[str] = []

        def generate(
            self,
            *,
            prompt: str,
            system_prompt: str = "",
            **kwargs,
        ) -> LLMResponse:
            self.system_prompts.append(system_prompt)
            if system_prompt == prompts.SYSTEM_RAG_GROUNDED:
                return LLMResponse(
                    text=(
                        "I could not find sufficient information in your uploaded study "
                        "materials to answer this fully. The notes cover Python's GIL, "
                        "not frameworks."
                    ),
                    model="fake-llm",
                    provider="groq",
                    latency_ms=10.0,
                )
            return LLMResponse(
                text=(
                    "This answer comes from general AI knowledge rather than uploaded documents.\n\n"
                    "Popular Python frameworks include Django, Flask, and FastAPI."
                ),
                model="fake-llm",
                provider="groq",
                latency_ms=12.0,
            )

    orig_llm = container.rag.llm
    orig_sufficient = container.rag._is_context_sufficient
    fake_llm = AbstainThenAnswerLLM()
    container.rag.llm = fake_llm  # type: ignore[assignment]
    # Simulate Cross-Encoder treating Python GIL notes as a partial match (sufficient=True).
    container.rag._is_context_sufficient = lambda *args, **kwargs: True  # type: ignore[method-assign]
    try:
        # Case 1: General AI ON -> automatically retries with SYSTEM_GENERAL_KNOWLEDGE
        res_on = container.rag.ask(
            question="explain framework in python",
            subject="Python",
            mode="hybrid_rrf_rerank",
            allow_general_knowledge=True,
            persist=False,
        )
        assert res_on["source_mode"] == "general_ai"
        assert res_on["insufficient_context"] is True
        assert res_on["citations"] == []
        assert "Django" in res_on["answer"]
        assert res_on["retrieval_meta"]["latency_ms"]["llm_ms"] == 22.0
        assert fake_llm.system_prompts == [
            prompts.SYSTEM_RAG_GROUNDED,
            prompts.SYSTEM_GENERAL_KNOWLEDGE,
        ]

        # Case 2: General AI OFF -> stays abstained and fixes badge to notes_missing
        fake_llm.system_prompts.clear()
        res_off = container.rag.ask(
            question="explain framework in python",
            subject="Python",
            mode="hybrid_rrf_rerank",
            allow_general_knowledge=False,
            persist=False,
        )
        assert res_off["source_mode"] == "notes_missing"
        assert res_off["insufficient_context"] is True
        assert "could not find sufficient" in res_off["answer"].lower()
        assert fake_llm.system_prompts == [prompts.SYSTEM_RAG_GROUNDED]
    finally:
        container.rag.llm = orig_llm
        container.rag._is_context_sufficient = orig_sufficient  # type: ignore[method-assign]
