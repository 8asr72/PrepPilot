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
