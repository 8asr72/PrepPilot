"""Tests for targeted resume ATS review, role suitability ranking, and live job matching."""

from __future__ import annotations

from fastapi.testclient import TestClient

from preppilot.api.main import create_app
from preppilot.api.state import AppContainer
from preppilot.llm.groq_client import LLMResponse


_ML_STUDENT_RESUME = (
    "Career Objective\n"
    "Final-year B.Tech Computer Science Engineering student focused on AI/ML and Python backend.\n"
    "Education Qualifications\n"
    "S. No Qualification Institute Board / Year GPA/Percentage\n"
    "1 B.Tech CSE VNRVJIET JNTUH 2023-27 8.99\n"
    "Technical Skills\n"
    "Languages: Python, SQL, Java, C\n"
    "AI/ML: Machine Learning, Deep Learning, PyTorch, LSTM, CNN, Transformers, NLP, Scikit-learn, Pandas, NumPy\n"
    "GenAI: RAG, LLMs, Prompt Engineering, FAISS, DistilBERT\n"
    "Fundamentals: DSA, OOP, DBMS, Operating Systems\n"
    "Tools: Git, FastAPI, Flask, Streamlit\n"
    "Technical Projects\n"
    "Fake News Detection & Verification Tool\n"
    "\uf0b7 Built an NLP classifier using Python, TF-IDF, Logistic Regression, and DistilBERT achieving 94% accuracy.\n"
    "\uf0b7 Deployed FastAPI and Streamlit dashboard with SQLite storage.\n"
    "Lume Accessibility Extension\n"
    "\uf0b7 Developed a Chrome extension using DOM manipulation and JavaScript.\n"
    "Certifications\n"
    "\uf0b7 Completed Machine Learning Engineering certification from Infosys Springboard.\n"
    "\uf0b7 Completed an internship at Sentiental.\n"
).encode("utf-8")


def test_resume_review_offline_and_persistence(container: AppContainer) -> None:
    res = container.resumes.analyze_bytes(
        filename="ashishsingh_ml.txt", content=_ML_STUDENT_RESUME
    )
    rid = res["resume_id"]

    rev = container.resume_reviewer.review_resume(
        resume_id=rid,
        target_role="AI/ML Intern",
        target_company="Apple",
        job_description="Seeking AI/ML Intern proficient in Python, PyTorch, NLP, SQL, Docker, and model evaluation.",
    )
    assert rev["target_role"] == "AI/ML Intern"
    assert rev["target_company"] == "Apple"
    assert 0 <= rev["ats_score"] <= 100
    assert 0.0 <= rev["suitability_rating"] <= 10.0

    body = rev["review"]
    assert body["review_provider"] == "offline_ats"
    skills = body["sections"]["technical_skills"]
    assert "Python" in skills["matched"]
    assert "PyTorch" in skills["matched"]
    assert "Docker" in skills["missing"]

    # Structural check should catch missing top-line name, table header, and Wingdings bullets
    struct_issues = " ".join(body["sections"]["structure"]["issues"]).lower()
    assert "name" in struct_issues
    assert "table" in struct_issues or "bullet" in struct_issues

    # Fake News NLP project should rank higher than DOM extension for AI/ML Intern
    pf = {p["name"]: p for p in body["sections"]["projects"]["project_feedback"]}
    assert any("Fake News" in k and v["relevance"] == "relevant" for k, v in pf.items())
    assert len(body["company_role_fit"]["focus_areas"]) >= 2

    # Persistence: list & delete
    listed = container.store.list_resume_reviews(resume_id=rid)
    assert len(listed) == 1
    assert container.store.delete_resume_review(rev["review_id"]) is True
    assert container.store.list_resume_reviews(resume_id=rid) == []


def test_resume_review_with_mocked_groq_llm(container: AppContainer) -> None:
    res = container.resumes.analyze_bytes(
        filename="ashishsingh_ml.txt", content=_ML_STUDENT_RESUME
    )
    container.llm.api_key = "test-key"
    container.llm.generate = lambda **kwargs: LLMResponse(  # type: ignore[method-assign]
        text=(
            '{"ats_score": 84, "suitability_rating": 8.4, "suitability_label": "Strong match", '
            '"executive_summary": "Strong ML internship profile with concrete NLP project metrics.", '
            '"sections": {"technical_skills": {"score": 88, "verdict": "Strong fit", "matched": ["Python", "PyTorch"], '
            '"missing": ["Docker"], "to_deemphasize": [], "improvements": ["Add Dockerized ML deployment."]}, '
            '"projects": {"score": 86, "verdict": "Relevant NLP work", "project_feedback": [], "improvements": []}, '
            '"structure": {"score": 78, "verdict": "Good", "strengths": ["Quantified 94% accuracy"], "issues": ["Add header name"], "improvements": []}, '
            '"keyword_alignment": {"score": 80, "verdict": "Good", "matched_keywords": ["Python"], "missing_keywords": ["CI/CD"], "improvements": []}}, '
            '"company_role_fit": {"score": 82, "summary": "Good Apple fit", "focus_areas": ["Latency & on-device efficiency"]}, '
            '"priority_actions": [{"priority": "High", "area": "Structure", "action": "Add contact header in plain text."}], '
            '"bullet_rewrites": [{"before": "Built classifier", "after": "Engineered DistilBERT classifier achieving 94% accuracy.", "why": "Stronger verb and metric."}]}'
        ),
        model="openai/gpt-oss-120b",
        provider="groq",
        latency_ms=20.0,
    )

    rev = container.resume_reviewer.review_resume(
        resume_id=res["resume_id"],
        target_role="AI/ML Intern",
        target_company="Apple",
    )
    assert rev["ats_score"] == 84
    assert rev["suitability_label"] == "Strong match"
    assert rev["review"]["review_provider"] == "groq"
    assert rev["review"]["company_role_fit"]["focus_areas"] == ["Latency & on-device efficiency"]


def test_role_matching_and_zero_hallucination_live_jobs(container: AppContainer) -> None:
    res = container.resumes.analyze_bytes(
        filename="ashishsingh_ml.txt", content=_ML_STUDENT_RESUME
    )

    # Stub ATS & Groq web_search so tests run deterministically offline.
    fake_ats = [
        {
            "title": "AI/ML Engineering Intern",
            "company": "Databricks",
            "location": "Bengaluru, India",
            "url": "https://boards.greenhouse.io/databricks/jobs/12345",
            "source": "Greenhouse ATS",
            "source_type": "live_ats",
            "posted_at": "2026-12-20",
            "description": "Python PyTorch NLP RAG SQL machine learning intern role.",
        },
        {
            "title": "Software Development Engineer Intern",
            "company": "Stripe",
            "location": "Remote",
            "url": "https://boards.greenhouse.io/stripe/jobs/99999",
            "source": "Greenhouse ATS",
            "source_type": "live_ats",
            "posted_at": "2026-12-21",
            "description": "DSA OOP Java Python FastAPI REST APIs SQL.",
        },
    ]
    container.job_matcher._fetch_live_ats_jobs = lambda: (fake_ats, ["Greenhouse:Databricks", "Greenhouse:Stripe"])  # type: ignore[method-assign]
    container.llm.api_key = "test-key"
    container.llm.generate = lambda **kwargs: LLMResponse(  # type: ignore[method-assign]
        text="", model="openai/gpt-oss-120b", provider="groq", latency_ms=1.0
    )
    container.llm.web_search = lambda **kwargs: {  # type: ignore[method-assign]
        "text": "Found openings",
        "verified_results": [
            {
                "title": "Machine Learning Intern - Apple",
                "url": "https://jobs.apple.com/en-in/details/200555123/ml-intern",
                "snippet": "Python PyTorch NLP machine learning internship at Apple.",
            },
            {
                "title": "Software Engineer Intern - Chubb",
                "url": "https://careers.chubb.com/global/en/job/CHUBB123/software-engineer",
                "snippet": "Python Java SQL FastAPI software engineer intern.",
            },
            {
                "title": "Random Blog Post About Careers",
                "url": "https://random-blog.example.com/how-to-apply",
                "snippet": "Not a job posting.",
            },
        ],
        "model": "openai/gpt-oss-120b",
        "provider": "groq_browser_search",
        "latency_ms": 120.0,
    }

    out = container.job_matcher.match_roles_and_jobs(
        resume_id=res["resume_id"],
        preferred_level="intern",
        preferred_location="India",
        target_companies=["Apple", "Chubb"],
        include_web_search=True,
    )
    role_names = [r["role"] for r in out["recommended_roles"]]
    assert "AI/ML Intern" in role_names
    assert out["recommended_roles"][0]["match_score"] >= out["recommended_roles"][-1]["match_score"]

    urls = [j["url"] for j in out["live_jobs"]]
    assert "https://jobs.apple.com/en-in/details/200555123/ml-intern" in urls
    assert "https://careers.chubb.com/global/en/job/CHUBB123/software-engineer" in urls
    assert "https://random-blog.example.com/how-to-apply" not in urls

    portal_platforms = [p["platform"] for p in out["portal_search_links"]]
    assert "Apple Careers" in portal_platforms
    assert "Chubb Careers" in portal_platforms
    assert "LinkedIn" in portal_platforms
    assert "Internshala" in portal_platforms


def test_resume_review_and_job_match_api_endpoints(container: AppContainer) -> None:
    app = create_app(container=container)
    with TestClient(app) as client:
        opts = client.get("/api/resumes/options")
        assert opts.status_code == 200
        assert "AI/ML Intern" in opts.json()["roles"]
        assert "Apple" in opts.json()["companies"]
        assert "Chubb" in opts.json()["companies"]

        upload = client.post(
            "/api/resumes/upload",
            files={"file": ("ashish.txt", _ML_STUDENT_RESUME, "text/plain")},
        )
        assert upload.status_code == 200
        rid = upload.json()["resume_id"]

        rev = client.post(
            f"/api/resumes/{rid}/review",
            json={"target_role": "Software Development Engineer (SDE)", "target_company": "Chubb"},
        )
        assert rev.status_code == 200
        rev_id = rev.json()["review_id"]

        hist = client.get(f"/api/resumes/{rid}/reviews")
        assert hist.status_code == 200
        assert len(hist.json()["reviews"]) == 1

        # Stub live fetch for deterministic offline API test
        container.job_matcher._fetch_live_ats_jobs = lambda: ([], [])  # type: ignore[method-assign]
        jm = client.post(
            f"/api/resumes/{rid}/job-matches",
            json={"preferred_level": "any", "preferred_location": "India", "include_web_search": False},
        )
        assert jm.status_code == 200
        assert len(jm.json()["recommended_roles"]) >= 3
        assert len(jm.json()["portal_search_links"]) >= 5

        dele = client.delete(f"/api/resumes/reviews/{rev_id}")
        assert dele.status_code == 200
        assert dele.json()["deleted"] is True


def test_groq_tpd_skips_retry_and_falls_back_to_backup_model() -> None:
    import types

    from preppilot.config import Settings
    from preppilot.llm.groq_client import GroqLLMClient, call_with_retry

    # Daily quota 429 must NOT waste retry attempts
    calls = 0

    def fail_tpd() -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError(
            "Error code: 429 - Rate limit reached for model openai/gpt-oss-120b "
            "on tokens per day (TPD): Limit 200000, Used 199731, Requested 2403."
        )

    try:
        call_with_retry(fail_tpd, max_retries=4, sleep_fn=lambda _: None)
    except RuntimeError:
        pass
    assert calls == 1

    # GroqLLMClient.generate() must transparently fall back to openai/gpt-oss-20b
    attempted_models: list[str] = []

    class FakeCompletions:
        def create(self, *, model: str, **kwargs):
            attempted_models.append(model)
            if model == "openai/gpt-oss-120b":
                raise RuntimeError("429 Rate limit reached on tokens per day (TPD)")
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="OK fallback"))],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

    llm = GroqLLMClient(Settings(groq_api_key="test-key", groq_model="openai/gpt-oss-120b"))
    llm._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions()))

    resp = llm.generate(prompt="hello")
    assert resp.text == "OK fallback"
    assert resp.model == "openai/gpt-oss-20b"
    assert attempted_models == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]


def test_generate_json_uses_json_mode_low_reasoning_and_backup_on_empty() -> None:
    import types

    from preppilot.config import Settings
    from preppilot.llm.groq_client import GroqLLMClient

    seen_calls: list[dict] = []

    class FakeCompletions:
        def create(self, **kwargs):
            seen_calls.append(kwargs)
            # Simulate gpt-oss returning empty content after reasoning
            if kwargs["model"] == "openai/gpt-oss-20b":
                return types.SimpleNamespace(
                    choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=""))],
                    usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"ok": true}'))],
                usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

    llm = GroqLLMClient(Settings(groq_api_key="test-key", groq_model="openai/gpt-oss-20b"))
    llm._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=FakeCompletions()))

    parsed, resp = llm.generate_json(prompt="Return JSON status", max_tokens=4096)
    assert parsed == {"ok": True}
    assert resp.model == "llama-3.1-8b-instant"
    assert seen_calls[0]["response_format"] == {"type": "json_object"}
    assert seen_calls[0]["reasoning_effort"] == "low"
    assert seen_calls[1]["model"] == "llama-3.1-8b-instant"
    assert seen_calls[1]["response_format"] == {"type": "json_object"}


def test_job_matcher_rejects_irrelevant_stale_wrong_location_and_senior_jobs(
    container: AppContainer,
) -> None:
    from datetime import datetime, timedelta, timezone

    res = container.resumes.analyze_bytes(
        filename="ashishsingh_ml.txt", content=_ML_STUDENT_RESUME
    )
    fresh = (datetime.now(timezone.utc) - timedelta(days=3)).strftime("%Y-%m-%d")
    stale = (datetime.now(timezone.utc) - timedelta(days=200)).strftime("%Y-%m-%d")

    noisy_ats = [
        # SHOULD PASS: active, India, intern, real ML/AI + Python/PyTorch/SQL skills
        {
            "title": "Machine Learning Engineer Intern",
            "company": "Databricks",
            "location": "Bengaluru, India",
            "url": "https://boards.greenhouse.io/databricks/jobs/111",
            "source": "Greenhouse ATS",
            "source_type": "live_ats",
            "posted_at": fresh,
            "description": "Python PyTorch NLP SQL RAG machine learning internship.",
        },
        # SHOULD PASS: active, Remote global, SDE Intern
        {
            "title": "Software Development Engineer Intern",
            "company": "Razorpay",
            "location": "Remote",
            "url": "https://boards.greenhouse.io/razorpay/jobs/222",
            "source": "Greenhouse ATS",
            "source_type": "live_ats",
            "posted_at": fresh,
            "description": "Java Python FastAPI SQL DSA backend development.",
        },
        # REJECT: Accounting / finance / audit / risk non-tech roles
        {
            "title": "Accounting Intern",
            "company": "Coinbase",
            "location": "Bengaluru, India",
            "url": "https://boards.greenhouse.io/coinbase/jobs/333",
            "source": "Greenhouse ATS",
            "source_type": "live_ats",
            "posted_at": fresh,
            "description": "Accounting and audit spreadsheets.",
        },
        {
            "title": "Global Collections Analyst Intern",
            "company": "Dropbox",
            "location": "India",
            "url": "https://boards.greenhouse.io/dropbox/jobs/444",
            "source": "Greenhouse ATS",
            "source_type": "live_ats",
            "posted_at": fresh,
            "description": "Collections and finance operations.",
        },
        # REJECT: Wrong location (Berlin / Remote - USA)
        {
            "title": "AI/ML Intern",
            "company": "Stripe",
            "location": "Remote - USA",
            "url": "https://boards.greenhouse.io/stripe/jobs/555",
            "source": "Greenhouse ATS",
            "source_type": "live_ats",
            "posted_at": fresh,
            "description": "Python PyTorch ML intern.",
        },
        {
            "title": "Software Engineer Python (Mid/Senior)",
            "company": "momox",
            "location": "Berlin, Germany",
            "url": "https://www.arbeitnow.com/jobs/momox-1",
            "source": "Arbeitnow",
            "source_type": "live_ats",
            "posted_at": fresh,
            "description": "Python FastAPI Docker SQL.",
        },
        # REJECT: Stale posting (200 days old)
        {
            "title": "Machine Learning Intern",
            "company": "OldCorp",
            "location": "Hyderabad, India",
            "url": "https://boards.greenhouse.io/oldcorp/jobs/666",
            "source": "Greenhouse ATS",
            "source_type": "live_ats",
            "posted_at": stale,
            "description": "Python PyTorch NLP ML.",
        },
        # REJECT: Mid/Senior in intern mode even if in India
        {
            "title": "Senior Backend Engineer (Python)",
            "company": "Rubrik",
            "location": "Bengaluru, India",
            "url": "https://boards.greenhouse.io/rubrik/jobs/777",
            "source": "Greenhouse ATS",
            "source_type": "live_ats",
            "posted_at": fresh,
            "description": "Python FastAPI Docker SQL.",
        },
        # REJECT: Single-letter 'C' false positive + zero real skill hits
        {
            "title": "Software Engineer Intern",
            "company": "NoSkillsCo",
            "location": "India",
            "url": "https://boards.greenhouse.io/noskills/jobs/888",
            "source": "Greenhouse ATS",
            "source_type": "live_ats",
            "posted_at": fresh,
            "description": "Work in track C team on internal tooling.",
        },
    ]

    container.job_matcher._fetch_live_ats_jobs = lambda: (noisy_ats, ["MockATS"])  # type: ignore[method-assign]
    out = container.job_matcher.match_roles_and_jobs(
        resume_id=res["resume_id"],
        preferred_level="intern",
        preferred_location="India",
        include_web_search=False,
        max_age_days=60,
        min_match_score=35,
    )
    titles = [j["title"] for j in out["live_jobs"]]
    assert titles == [
        "Machine Learning Engineer Intern",
        "Software Development Engineer Intern",
    ]
    # Verify per-job role labeling is NOT blindly stamped as 'AI/ML Intern' for SDE
    by_title = {j["title"]: j for j in out["live_jobs"]}
    assert "Software Development" in by_title["Software Development Engineer Intern"]["matched_role"] or "Software" in by_title["Software Development Engineer Intern"]["matched_role"]
    assert by_title["Machine Learning Engineer Intern"]["status"] == "Active · 3d ago"
    assert "C" not in by_title["Machine Learning Engineer Intern"]["matched_skills"]


def test_real_ashish_ml_resume_top10_profiles_glassdoor_and_equivalence(
    container: AppContainer,
) -> None:
    # Mirrors the actual content of AshishSingh_ML.pdf (incl. image header marker, CNNs, ResNet-50, Docker, spaCy, RAG)
    real_pdf_text = (
        "[Header banner image text]\n"
        "Ashish Singh Baisa\n"
        "+91 9110702572 | 8ashishsinghrajput72@gmail.com | Linkedin.com | 8asr72\n\n"
        "EDUCATION QUALIFICATIONS\n"
        "S. No Qualification Institute Board / University Year GPA/Percentage\n"
        "1 B. Tech VNRVJIET JNTUH 2023-27 8.99\n"
        "TECHNICAL SKILLS\n"
        "Programming languages Python, C, Java\n"
        "CS Fundamentals OOP, Data Structures & Algorithms, DBMS, Operating Systems, Computer Networks.\n"
        "Databases & Vector Stores SQL, MySQL (schema design, normalization, transactions), SQLite, FAISS\n"
        "AI / ML & NLP RAG, Hybrid Retrieval (BM25, RRF, Cross-Encoder Reranking), Transformers (DistilBERT), "
        "NLP (spaCy, TF-IDF), Logistic Regression, CNNs, Groq API (LLM, Vision OCR, Whisper)\n"
        "Tools & Frameworks FastAPI, Flask, Streamlit, RESTful APIs, PyMuPDF, pytest, Git & GitHub (CI/CD), Docker, VS Code\n"
        "TECHNICAL PROJECTS\n"
        "PrepPilot — AI-Powered Technical Interview Preparation Platform\n"
        "- Built an end-to-end RAG study assistant using Python, FastAPI, Streamlit, SQLite, and the Groq API.\n"
        "- Added retrieval evaluation (Precision@K, Recall@K, MRR) and model evaluation.\n"
        "Lume — Voice-Guided Web Accessibility Assistant\n"
        "- Built a Python/Flask backend powering a voice-guided Chrome extension.\n"
        "Fake News Detection & Verification Tool | Infosys Springboard\n"
        "- Built an NLP misinformation pipeline combining TF-IDF, Logistic Regression, spaCy, DistilBERT, and Sentence Transformer embeddings.\n"
        "EXPERIENCE\n"
        "ML Intern (Aquaculture) | Sentiental (3 months)\n"
        "- Training a stacking ensemble of CNNs (ResNet-50, EfficientNet-B3, MobileNetV3-Large) in PyTorch on an 8-class image dataset during model evaluation.\n"
    ).encode("utf-8")

    res = container.resumes.analyze_bytes(filename="AshishSingh_ML.txt", content=real_pdf_text)
    parsed = res["parsed"]
    assert parsed["has_image_header"] is True
    assert parsed["candidate_name"] == "Ashish Singh Baisa"
    assert "PyTorch" in parsed["technologies"]
    assert "Docker" in parsed["technologies"]
    assert "spaCy" in parsed["technologies"]
    assert "ResNet-50" in parsed["technologies"]
    assert "EfficientNet-B3" in parsed["technologies"]
    assert "Deep Learning" in parsed["skills"]
    assert "Computer Vision" in parsed["skills"]
    assert parsed["experience"][0]["organization"] == "Sentiental (3 months)"

    # Equivalence check: PyTorch fulfills PyTorch/TensorFlow without unfair penalty
    rev = container.resume_reviewer.review_resume(
        resume_id=res["resume_id"],
        target_role="AI/ML Intern",
        target_company="Apple",
    )
    assert rev["ats_score"] >= 70
    struct_issues = " ".join(rev["review"]["sections"]["structure"]["issues"]).lower()
    assert "image banner" in struct_issues
    missing_low = [s.lower() for s in rev["review"]["sections"]["technical_skills"]["missing"]]
    assert "tensorflow" not in missing_low

    # Top 10 profiles + Glassdoor URL extraction & active search links
    container.job_matcher._fetch_live_ats_jobs = lambda: ([], [])  # type: ignore[method-assign]
    container.llm.api_key = "test-key"
    container.llm.web_search = lambda **kwargs: {  # type: ignore[method-assign]
        "text": "results",
        "verified_results": [
            {
                "title": "Acme AI hiring AI/ML Intern in Hyderabad | Glassdoor",
                "url": "https://www.glassdoor.co.in/job-listing/ai-ml-intern-acme-ai-JV_IC2865319.htm?jl=123456",
                "snippet": "Python PyTorch NLP RAG machine learning intern Hyderabad.",
            }
        ],
        "model": "openai/gpt-oss-120b",
        "provider": "groq_browser_search",
        "latency_ms": 90.0,
    }
    jm = container.job_matcher.match_roles_and_jobs(
        resume_id=res["resume_id"],
        preferred_level="intern",
        preferred_location="India",
        include_web_search=True,
        max_age_days=0,
        min_match_score=30,
    )
    assert len(jm["recommended_roles"]) == 10
    top_roles = [r["role"] for r in jm["recommended_roles"][:6]]
    assert "AI/ML Intern" in top_roles
    assert any("NLP" in r or "Generative AI" in r or "Computer Vision" in r for r in top_roles)
    assert "Glassdoor" in jm["recommended_roles"][0]["search_links"]
    assert any(j["source"] == "Glassdoor" and j["company"] == "Acme AI" for j in jm["live_jobs"])
