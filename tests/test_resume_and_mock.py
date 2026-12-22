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


def test_word_pdf_resume_heading_bullets_table_and_reanalyze(container: AppContainer) -> None:
    from preppilot.llm.groq_client import LLMResponse

    raw_resume = (
        "Career Objective\n"
        "Final-year B.Tech Computer Science Engineering Student.\n"
        "Education Qualifications\n"
        "S. No Qualification Institute Board / Year GPA/Percentage\n"
        "University\n"
        "1 B. Tech VNRVJIET JNTUH 2023-27 8.99\n"
        "2 Intermediate Narayana Junior College Board 2021-23 98.4%\n"
        "Technical Skills\n"
        "Programming languages Python, SQL, Java, C.\n"
        "Artificial Intelligence LSTM, CNN, RNN, Transformers, NLP.\n"
        "Generative AI Prompt Engineering, Large Language Models(LLMs), RAG.\n"
        "Fundamentals DBMS, OOPS, Operating System, DSA.\n"
        "Tools Git, Flask & Fast API, Streamlit.\n"
        "Technical Projects\n"
        "Fake News Detection & Verification Tools | Infosys Springboard\n"
        "\uf0b7 Developed an NLP-based system using Python, TF-IDF, Logistic Regression, and DistilBERT.\n"
        "\uf0b7 Integrated Flask APIs with SQLite and Streamlit dashboard.\n"
        "Lume - Voice-Guided Web Accessibility Assistant\n"
        "\uf0b7 Engineered a modular Chrome extension focusing on DOM manipulation.\n"
        "Certifications\n"
        "\uf0b7 Completed an Aqua Culture internship at Sentiental.\n"
        "\uf0b7 Earned certification in Machine Learning Engineering from Infosys Springboard.\n"
        "Achievements\n"
        "Academic:\n"
        "\uf0b7 Awarded a certificate from Oracle University.\n"
    ).encode("utf-8")

    res = container.resumes.analyze_bytes(filename="Ashish_test.txt", content=raw_resume)
    parsed = res["parsed"]
    assert parsed["candidate_name"] == ""
    assert "S. No" not in parsed["education"]
    assert "VNRVJIET" in parsed["education"]
    assert len(parsed["projects"]) == 2
    assert "Fake News Detection" in parsed["projects"][0]["name"]
    assert "Lume" in parsed["projects"][1]["name"]
    assert "FastAPI" in parsed["technologies"]
    assert "DistilBERT" in parsed["technologies"]
    assert "LSTM" in parsed["technologies"]
    assert "DSA" in parsed["skills"]
    assert len(parsed["certifications"]) == 2
    assert any("Sentiental" in e["role"] for e in parsed["experience"])
    assert len(parsed["achievements"]) == 1

    # Verify reanalyze_resume upgrades to Groq when configured
    container.llm.api_key = "test-key"
    container.llm.generate = lambda **kwargs: LLMResponse(  # type: ignore[method-assign]
        text='{"candidate_name": "", "education": "B.Tech VNRVJIET (8.99)", "skills": ["NLP"], "technologies": ["Python", "DistilBERT"], "projects": [{"name": "Fake News Detection", "summary": "NLP classifier", "tech_stack": ["Python", "DistilBERT"]}], "experience": [{"role": "Intern", "organization": "Sentiental", "highlights": []}], "certifications": ["ML Engineering"], "achievements": ["OCI AI Foundation"], "resume_questions": [{"question": "Explain DistilBERT vs BERT.", "topic": "DistilBERT", "difficulty": "intermediate", "rationale": "Project depth"}]}',
        model="openai/gpt-oss-120b",
        provider="groq",
        latency_ms=15.0,
    )
    updated = container.resumes.reanalyze_resume(res["resume_id"])
    assert updated["parsed"]["extraction_provider"] == "groq"
    assert updated["parsed"]["achievements"] == ["OCI AI Foundation"]
    assert updated["generated_questions"][0]["topic"] == "DistilBERT"
