"""Tests for resume extraction, mock interview rubric evaluation, and progress tracking."""

from __future__ import annotations

from preppilot.api.state import AppContainer


def test_resume_analysis_and_resume_mock_interview(container: AppContainer) -> None:
    resume_text = (
        "Priya Nair\n"
        "Education\nB.Tech Computer Science 2026\n"
        "Skills\nPython, FastAPI, SQL, PostgreSQL, Docker, FAISS, RAG, Data Structures\n"
        "Projects\nSmart RAG Tutor\n- Built hybrid retrieval with FAISS and BM25 in Python.\n"
        "Experience\nBackend Intern - Acme Corp\n- Optimized SQL queries and REST APIs.\n"
    ).encode("utf-8")

    analyzed = container.resumes.analyze_bytes(filename="priya_resume.txt", content=resume_text)
    parsed = analyzed["parsed"]
    assert "Python" in parsed["technologies"]
    assert "FAISS" in parsed["technologies"]
    assert len(analyzed["generated_questions"]) >= 3

    # Start resume mock interview and complete all turns
    iv = container.mock.start_interview(
        mode="resume",
        resume_id=analyzed["resume_id"],
        difficulty="intermediate",
        num_questions=2,
    )
    assert iv["status"] == "in_progress"
    assert len(iv["turns"]) == 2

    for turn in iv["turns"]:
        out = container.mock.submit_answer(
            interview_id=iv["interview_id"],
            turn_id=turn["turn_id"],
            user_answer=(
                "For example, I implemented Python FastAPI endpoints backed by PostgreSQL and FAISS "
                "because combining semantic search with normalized SQL storage balances retrieval "
                "accuracy and transactional consistency."
            ),
        )
    final_iv = out["interview"]
    assert final_iv["status"] == "completed"
    assert final_iv["overall_score"] is not None
    assert 0.0 <= final_iv["correctness_avg"] <= 10.0

    prog = container.mock.get_progress_summary()
    assert prog["completed_interviews"] == 1
    assert len(prog["trend"]) == 1
