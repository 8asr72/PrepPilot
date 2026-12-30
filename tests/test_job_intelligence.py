"""Comprehensive unit, integration, edge-case, and benchmark tests for preppilot.jobs."""

from __future__ import annotations

import asyncio
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from fastapi.testclient import TestClient

from preppilot.api.main import create_app
from preppilot.api.state import AppContainer
from preppilot.config import Settings
from preppilot.jobs.adapters import (
    JSearchAdapter,
    SourceRegistry,
    _async_get_json,
    _parse_board_overrides,
)
from preppilot.jobs.eligibility import evaluate_eligibility
from preppilot.jobs.matcher import build_dual_sections, filter_and_sort_jobs
from preppilot.jobs.models import EligibilityStatus, JobStatus
from preppilot.jobs.normalizer import deduplicate_jobs, normalize_raw_job
from preppilot.jobs.profile import build_candidate_profile, strip_pii_for_matching
from preppilot.jobs.verifier import JobVerifier, _assess_html_response


_FRESHER_RESUME = (
    "Ashish Singh Baisa\n"
    "+91 9876543210 | test.user@example.com\n"
    "Education\n"
    "B.Tech Computer Science and Engineering, VNRVJIET, 2023-27, GPA 8.99\n"
    "Technical Skills\n"
    "Python, SQL, FastAPI, PyTorch, React, Docker, Git, FAISS, SQLite\n"
    "Projects\n"
    "PrepPilot RAG Platform\n"
    "- Built a FastAPI and Python RAG system with FAISS, BM25, and SQLite.\n"
    "Experience\n"
    "ML Intern | Sentiental (3 months)\n"
    "- Trained CNN image classification models in PyTorch.\n"
    "Certifications\n"
    "- Machine Learning Engineering - Infosys Springboard\n"
).encode("utf-8")


def _fresh_date(days_ago: int = 2) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y-%m-%d")


def test_structured_profile_pii_minimization_editing_and_caching(container: AppContainer) -> None:
    res = container.resumes.analyze_bytes(filename="ashish.txt", content=_FRESHER_RESUME)
    rid = res["resume_id"]

    prof = container.job_intelligence.get_or_build_profile(rid)
    assert prof.education["degree"] == "B.Tech"
    assert prof.education["graduation_year"] == 2027
    # Internship must NOT inflate full-time experience_months; projects stay separate!
    assert prof.experience_months == 0
    assert len(prof.internships) == 1
    assert len(prof.projects) == 1
    assert "Python" in prof.programming_languages
    assert "FastAPI" in prof.frameworks_libraries
    assert "SQLite" in prof.databases
    assert prof.skill_evidence.get("PyTorch") == "experience"
    assert prof.skill_evidence.get("FAISS") == "project"
    assert "test.user@example.com" not in strip_pii_for_matching(res["raw_text"])
    assert "9876543210" not in strip_pii_for_matching(res["raw_text"])

    # Edit & verify cache persists user corrections
    edited = container.job_intelligence.update_profile(
        rid,
        {
            "preferred_roles": ["AI/ML Intern", "Backend Engineer"],
            "preferred_locations": ["India", "Remote"],
            "work_authorization": "Authorized to work in India",
        },
    )
    assert edited.is_user_edited is True
    assert edited.preferred_roles == ["AI/ML Intern", "Backend Engineer"]
    refetched = container.job_intelligence.get_or_build_profile(rid)
    assert refetched.is_user_edited is True
    assert refetched.preferred_locations == ["India", "Remote"]


def test_missing_resume_fields_handled_conservatively(container: AppContainer) -> None:
    minimal = b"Skills: Python, SQL\nProjects\nTodo CLI\n- Built a Python CLI app.\n"
    res = container.resumes.analyze_bytes(filename="min.txt", content=minimal)
    prof = build_candidate_profile(res)
    assert "education.degree" in prof.missing_fields
    assert "education.graduation_year" in prof.missing_fields

    job = normalize_raw_job({
        "company": "Acme",
        "title": "Software Engineer - 2027 Batch",
        "description": "Requirements: B.Tech in Computer Science. Class of 2027. Python and SQL.",
        "location": "Bengaluru, India",
        "url": "https://boards.greenhouse.io/acme/jobs/101",
        "source": "Greenhouse ATS",
        "source_type": "official_ats",
    })
    assert job is not None
    elig = evaluate_eligibility(prof, job.to_dict(), preferred_location="India")
    assert elig.status == EligibilityStatus.POTENTIALLY_ELIGIBLE
    assert any("graduation year" in u.lower() for u in elig.uncertain_checks)


def test_normalizer_edge_cases_and_multi_signal_dedup() -> None:
    # Missing salary, missing posting date, incomplete JD, tracking params stripped
    j_ats = normalize_raw_job({
        "external_id": "gh-555",
        "company": "Databricks Inc.",
        "title": "AI/ML Intern",
        "description": "Required: Python, PyTorch, SQL. Preferred: Docker, Kubernetes. 2027 batch eligible.",
        "location": "Bengaluru, India (Hybrid)",
        "url": "https://boards.greenhouse.io/databricks/jobs/555?utm_source=linkedin&gh_src=abc",
        "source": "Greenhouse ATS",
        "source_type": "official_ats",
    })
    j_agg = normalize_raw_job({
        "company": "Databricks",
        "title": "AI/ML Intern",
        "description": "Required: Python, PyTorch, SQL. Preferred: Docker, Kubernetes. 2027 batch eligible.",
        "location": "Bengaluru, India",
        "url": "https://example-aggregator.com/jobs/databricks-555",
        "source": "JSearch (RapidAPI)",
        "source_type": "aggregator",
        "posted_at": _fresh_date(1),
        "salary_min": 60000,
        "salary_max": 80000,
        "salary_currency": "INR",
    })
    # Distinct opening at same company (different city & JD) must NOT merge!
    j_other = normalize_raw_job({
        "external_id": "gh-556",
        "company": "Databricks",
        "title": "AI/ML Intern",
        "description": "Distributed systems C++ Rust compiler optimization team.",
        "location": "London, United Kingdom",
        "url": "https://boards.greenhouse.io/databricks/jobs/556",
        "source": "Greenhouse ATS",
        "source_type": "official_ats",
    })
    assert j_ats is not None and j_agg is not None and j_other is not None
    assert j_ats.salary_text is None
    assert j_ats.posted_at is None
    assert "utm_source" not in j_ats.canonical_url
    assert j_ats.work_mode == "Hybrid"
    assert j_ats.country == "India"
    assert j_ats.grad_years == [2027]
    assert "Python" in j_ats.required_skills and "Docker" in j_ats.preferred_skills

    deduped, removed = deduplicate_jobs([j_agg, j_ats, j_other])
    assert removed == 1
    assert len(deduped) == 2
    canonical = next(j for j in deduped if j.city == "Bengaluru")
    # Official ATS wins canonical, alt_source preserved, missing salary/date filled conservatively
    assert canonical.source_type == "official_ats"
    assert len(canonical.alt_sources) == 1
    assert canonical.posted_at is not None
    assert canonical.salary_min == 60000


def test_adapters_disabled_without_key_retry_on_429_and_slug_overrides() -> None:
    cfg = Settings(jsearch_api_key="", greenhouse_board_slugs="CustomCo:customslug")
    js = JSearchAdapter(cfg)
    assert js.is_configured() is False
    assert "JSEARCH_API_KEY" in js.status_info()["note"]

    merged = _parse_board_overrides(cfg.greenhouse_board_slugs, (("Stripe", "stripe"),))
    assert ("CustomCo", "customslug") in merged

    # Verify async 429 retry/backoff succeeds using MockTransport
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"})
        return httpx.Response(200, json={"jobs": [{"id": 1}]})

    async def run() -> Any:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await _async_get_json(client, "https://example.test/jobs", max_retries=2)

    data = asyncio.run(run())
    assert data == {"jobs": [{"id": 1}]}
    assert attempts == 2


def test_job_verifier_rejects_bare_http_200_redirects_and_closed_pages() -> None:
    base_job = {
        "job_id": "job_1",
        "employer": "Acme",
        "exact_title": "Python Backend Engineer",
        "application_url": "https://careers.acme.com/jobs/python-backend-123",
        "primary_source": "Aggregator",
        "raw_payload": {},
    }

    # 1. Bare HTTP 200 without apply controls -> NEEDS_RECHECK (NOT VERIFIED_OPEN!)
    st1, ev1 = _assess_html_response(
        job=base_job,
        http_status=200,
        final_url=base_job["application_url"],
        body_text="<html><title>Python Backend Engineer</title><body>Loading SPA...</body></html>",
    )
    assert st1 == JobStatus.NEEDS_RECHECK
    assert ev1["apply_indicator_found"] is False

    # 2. HTTP 200 with closed phrase -> CLOSED
    st2, ev2 = _assess_html_response(
        job=base_job,
        http_status=200,
        final_url=base_job["application_url"],
        body_text="<html><title>Python Backend Engineer</title><body>Sorry, no longer accepting applications.</body></html>",
    )
    assert st2 == JobStatus.CLOSED
    assert "closed_phrase" in ev2

    # 3. Redirect to generic /careers -> CLOSED
    st3, _ = _assess_html_response(
        job=base_job,
        http_status=200,
        final_url="https://careers.acme.com/careers",
        body_text="<html><title>Acme Careers</title><body>Browse all jobs</body></html>",
    )
    assert st3 == JobStatus.CLOSED

    # 4. Valid title + host + apply button -> VERIFIED_OPEN
    st4, _ = _assess_html_response(
        job=base_job,
        http_status=200,
        final_url=base_job["application_url"],
        body_text="<html><title>Python Backend Engineer - Acme</title><body><button>Apply Now</button></body></html>",
    )
    assert st4 == JobStatus.VERIFIED_OPEN

    # 5. Greenhouse API verification: 404 -> CLOSED, 200 match -> VERIFIED_OPEN
    verifier = JobVerifier()
    gh_job = {
        **base_job,
        "primary_source": "Greenhouse ATS",
        "application_url": "https://boards.greenhouse.io/acme/jobs/77",
        "raw_payload": {"board_slug": "acme", "external_id": "77"},
    }

    def gh_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/77"):
            return httpx.Response(200, json={"title": "Python Backend Engineer", "absolute_url": gh_job["application_url"]})
        return httpx.Response(404)

    async def run_gh() -> tuple[dict, dict]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(gh_handler)) as client:
            ok = await verifier.verify_one_async(client, gh_job)
            gone = await verifier.verify_one_async(client, {**gh_job, "raw_payload": {"board_slug": "acme", "external_id": "99"}})
            return ok, gone

    ok_res, gone_res = asyncio.run(run_gh())
    assert ok_res["status"] == JobStatus.VERIFIED_OPEN.value
    assert gone_res["status"] == JobStatus.CLOSED.value


def test_eligibility_matching_dual_sections_filters_tracking_gap_and_prep(
    container: AppContainer,
) -> None:
    res = container.resumes.analyze_bytes(filename="ashish.txt", content=_FRESHER_RESUME)
    rid = res["resume_id"]

    fresh = _fresh_date(2)
    older = _fresh_date(20)
    raw_listings = [
        # Strong eligible verified-open ML intern match
        {
            "external_id": "1", "board_slug": "acme", "company": "AcmeAI",
            "title": "AI/ML Intern",
            "description": "Requirements: Python, PyTorch, SQL, FastAPI, FAISS. Class of 2027. Preferred: Docker.",
            "location": "Bengaluru, India", "posted_at": fresh,
            "url": "https://boards.greenhouse.io/acme/jobs/1",
            "source": "Greenhouse ATS", "source_type": "official_ats",
        },
        # Eligible verified-open backend role (missing Go/Kubernetes)
        {
            "external_id": "2", "board_slug": "acme", "company": "BetaCloud",
            "title": "Junior Backend Developer",
            "description": "Requirements: Python, SQL, FastAPI, Go, Kubernetes. 0-1 years experience. Preferred: Redis.",
            "location": "Hyderabad, India (Hybrid)", "posted_at": older,
            "url": "https://boards.greenhouse.io/beta/jobs/2",
            "source": "Greenhouse ATS", "source_type": "official_ats",
        },
        # Duplicate of AcmeAI #1 via aggregator (should deduplicate cleanly!)
        {
            "company": "AcmeAI", "title": "AI/ML Intern",
            "description": "Requirements: Python, PyTorch, SQL, FastAPI, FAISS. Class of 2027. Preferred: Docker.",
            "location": "Bengaluru, India", "posted_at": fresh,
            "url": "https://agg.example.com/acme-1",
            "source": "JSearch (RapidAPI)", "source_type": "aggregator",
        },
        # Senior 3+ yrs role -> NOT_ELIGIBLE (must be capped & NOT in Top 5 eligible matches!)
        {
            "external_id": "3", "board_slug": "senior", "company": "BigTech",
            "title": "Senior ML Engineer",
            "description": "Requires 4+ years of professional experience in Python, PyTorch, FAISS, FastAPI.",
            "location": "Bengaluru, India", "posted_at": fresh,
            "url": "https://boards.greenhouse.io/senior/jobs/3",
            "source": "Greenhouse ATS", "source_type": "official_ats",
        },
        # Unverified (NEEDS_RECHECK) role -> allowed in Section A as potentially eligible, EXCLUDED from Section B!
        {
            "external_id": "4", "board_slug": "unc", "company": "UncertainCo",
            "title": "Python Intern",
            "description": "Python, SQL, FastAPI internship.",
            "location": "Remote", "posted_at": fresh,
            "url": "https://unknown.example.com/job/4",
            "source": "AggregatorX", "source_type": "aggregator",
        },
        # Closed role -> excluded everywhere!
        {
            "external_id": "5", "board_slug": "closed", "company": "ClosedCo",
            "title": "Python Intern",
            "description": "Python SQL.",
            "location": "India", "posted_at": fresh,
            "url": "https://closed.example.com/job/5",
            "source": "AggregatorX", "source_type": "aggregator",
        },
    ]

    class FakeAdapter:
        name = "FakeFeed"
        source_type = "official_ats"
        requires_api_key = False
        def is_configured(self): return True
        def status_info(self): return {"name": self.name, "source_type": self.source_type, "enabled": True, "requires_api_key": False, "note": "Test"}
        async def fetch(self, client, **kw): return list(raw_listings)

    class FakeVerifier(JobVerifier):
        async def verify_batch_async(self, jobs):
            out = []
            for j in jobs:
                if "closed" in j["employer"].lower():
                    st = JobStatus.CLOSED.value
                elif "uncertain" in j["employer"].lower():
                    st = JobStatus.NEEDS_RECHECK.value
                else:
                    st = JobStatus.VERIFIED_OPEN.value
                out.append({
                    "job_id": j["job_id"], "status": st, "http_status": 200,
                    "final_url": j["application_url"],
                    "checks": {"reason": f"Test status {st}"},
                    "checked_at": datetime.now(timezone.utc).isoformat(),
                })
            return out

    container.job_intelligence.registry = SourceRegistry(container.settings, container.llm, adapters=[FakeAdapter()])  # type: ignore[list-item]
    container.job_intelligence.verifier = FakeVerifier()

    out = container.job_intelligence.discover_and_match(
        resume_id=rid,
        preferred_location="India",
        verify_availability=True,
        force_refresh=True,
    )
    assert out["dedup_summary"]["duplicates_removed"] == 1
    assert out["verification_summary"]["closed_excluded"] == 1

    # Section A: Top 5 eligible/potentially eligible, Senior NOT_ELIGIBLE & Closed excluded!
    top5_employers = [j["employer"] for j in out["top_resume_matches"]]
    assert top5_employers[0] == "AcmeAI"
    assert "BigTech" not in top5_employers
    assert "ClosedCo" not in top5_employers
    assert "NOT calibrated" in out["score_disclaimer"]

    # Section B: STRICTLY VERIFIED_OPEN only (fewer than 10 -> NOT padded with NEEDS_RECHECK or CLOSED!)
    top10_employers = [j["employer"] for j in out["top_active_opportunities"]]
    assert len(top10_employers) == 3  # AcmeAI, BetaCloud, BigTech (all VERIFIED_OPEN)
    assert "UncertainCo" not in top10_employers
    assert "ClosedCo" not in top10_employers

    # Real filter & sort check
    hyb_only = filter_and_sort_jobs(out["filtered_jobs"], work_modes=["Hybrid"], sort_by="company")
    assert [j["employer"] for j in hyb_only] == ["BetaCloud"]
    by_company = filter_and_sort_jobs(out["filtered_jobs"], sort_by="company")
    assert by_company[0]["employer"] == "AcmeAI"

    # API routes for Save / Application Tracker / Skill Gap / Interview Prep (+ launch mock!)
    app = create_app(container=container)
    with TestClient(app) as client:
        beta_id = next(j["job_id"] for j in out["top_resume_matches"] if j["employer"] == "BetaCloud")

        assert client.post(f"/api/jobs/{beta_id}/save", json={"resume_id": rid}).status_code == 200
        assert len(client.get("/api/jobs/saved", params={"resume_id": rid}).json()["jobs"]) == 1

        upd = client.put(
            f"/api/jobs/{beta_id}/application",
            json={"resume_id": rid, "status": "INTERVIEW", "applied_at": fresh, "notes": "Round 1 scheduled"},
        )
        assert upd.status_code == 200 and upd.json()["status"] == "INTERVIEW"
        assert len(client.get("/api/jobs/applications", params={"resume_id": rid, "status": "INTERVIEW"}).json()["applications"]) == 1

        gap = client.post(f"/api/jobs/{beta_id}/skill-gap", json={"resume_id": rid, "use_llm": False})
        assert gap.status_code == 200
        gap_rep = gap.json()["report"]
        assert "Go" in gap_rep["missing_mandatory_skills"]
        assert "Redis" in gap_rep["missing_preferred_skills"]
        assert gap_rep["recommended_learning_order"][0]["priority"] == "Mandatory"

        prep = client.post(
            f"/api/jobs/{beta_id}/interview-prep",
            json={"resume_id": rid, "start_mock": True, "difficulty": "intermediate"},
        )
        assert prep.status_code == 200
        cats = {q["category"] for q in prep.json()["questions"]}
        assert {"technical", "required_skill", "job_description", "project", "scenario", "role_fundamentals", "hr"}.issubset(cats)
        assert prep.json()["mock_interview"]["total_questions"] >= 5

        assert client.delete(f"/api/jobs/{beta_id}/save", params={"resume_id": rid}).status_code == 200
        assert client.delete(f"/api/jobs/{beta_id}/application", params={"resume_id": rid}).status_code == 200


def test_labelled_matching_benchmark_metrics(container: AppContainer) -> None:
    """Measure Precision@5, NDCG@5, eligibility accuracy, and latency on a labelled set."""
    res = container.resumes.analyze_bytes(filename="bench.txt", content=_FRESHER_RESUME)
    profile = container.job_intelligence.get_or_build_profile(res["resume_id"])

    labelled = [
        ("j1", "AI/ML Intern", "Python PyTorch SQL FastAPI FAISS 2027 batch", "Bengaluru, India", 2, EligibilityStatus.ELIGIBLE),
        ("j2", "Python Backend Intern", "Python FastAPI SQLite SQL Docker internship", "Hyderabad, India", 2, EligibilityStatus.ELIGIBLE),
        ("j3", "ML Engineer New Grad", "PyTorch Python Machine Learning 0-1 years experience", "Remote", 2, EligibilityStatus.ELIGIBLE),
        ("j4", "React Full-Stack Intern", "React Python FastAPI SQL internship", "Pune, India", 1, EligibilityStatus.ELIGIBLE),
        ("j5", "Data Science Intern", "Python SQL Pandas machine learning 2027", "India", 1, EligibilityStatus.ELIGIBLE),
        ("j6", "Senior Staff ML Engineer", "Requires 6+ years experience Python PyTorch", "Bengaluru, India", 0, EligibilityStatus.NOT_ELIGIBLE),
        ("j7", "Java Legacy Accountant", "Accounting payroll audit SAP 5+ years experience", "Berlin, Germany", 0, EligibilityStatus.NOT_ELIGIBLE),
    ]
    jobs = []
    rel_map: dict[str, int] = {}
    exp_elig: dict[str, EligibilityStatus] = {}
    for jid, title, desc, loc, rel, elig_st in labelled:
        nj = normalize_raw_job({
            "company": f"Comp_{jid}", "title": title, "description": desc,
            "location": loc, "url": f"https://boards.greenhouse.io/c/{jid}",
            "source": "Greenhouse ATS", "source_type": "official_ats",
            "verification_status": JobStatus.VERIFIED_OPEN.value,
        })
        assert nj is not None
        stored = container.store.upsert_job(nj.to_dict())
        jobs.append(stored)
        rel_map[stored["job_id"]] = rel
        exp_elig[stored["job_id"]] = elig_st

    t0 = time.perf_counter()
    ranked = container.job_intelligence.matcher.score_and_rank(
        profile=profile,
        raw_resume_text=res["raw_text"],
        jobs=jobs,
        preferred_location="India",
        persist_matches=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    top5 = ranked[:5]
    p_at_5 = sum(1 for r in top5 if rel_map[r["job_id"]] > 0) / 5.0
    dcg = sum((2 ** rel_map[r["job_id"]] - 1) / math.log2(i + 2) for i, r in enumerate(top5))
    ideal_rels = sorted(rel_map.values(), reverse=True)[:5]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal_rels))
    ndcg_at_5 = dcg / idcg if idcg > 0 else 0.0
    elig_acc = sum(1 for r in ranked if r["eligibility_status"] == exp_elig[r["job_id"]].value) / len(ranked)

    assert p_at_5 >= 0.8
    assert ndcg_at_5 >= 0.8
    assert elig_acc >= 0.85
    assert elapsed_ms < 5000.0


def test_indiana_not_india_and_architect_engineer3_not_eligible_for_fresher() -> None:
    indiana_job = normalize_raw_job({
        "company": "Databricks",
        "title": "Sr. Forward Deployed Engineer",
        "description": "Python SQL cloud.",
        "location": "Chicago, Illinois; Indiana; Remote - Texas",
        "url": "https://boards.greenhouse.io/databricks/jobs/indiana-1",
        "source": "Greenhouse ATS",
        "source_type": "official_ats",
    })
    assert indiana_job is not None
    assert indiana_job.country == "United States"

    from preppilot.jobs.models import CandidateProfile

    fresher = CandidateProfile(
        resume_id="res_test",
        education={"degree": "B.Tech", "specialization": "Computer Science", "graduation_year": 2027},
        experience_months=0,
        skills=["Python", "Java", "SQL"],
    )
    for senior_title in ("Architect, Software Development", "Software Engineer 3 - Enterprise Architecture"):
        s_job = normalize_raw_job({
            "company": "Zscaler",
            "title": senior_title,
            "description": "Design distributed systems using Java and Python.",
            "location": "Bengaluru, India",
            "url": f"https://boards.greenhouse.io/zscaler/jobs/{senior_title.replace(' ', '-')}",
            "source": "Greenhouse ATS",
            "source_type": "official_ats",
        })
        assert s_job is not None
        elig = evaluate_eligibility(fresher, s_job.to_dict(), preferred_location="India")
        assert elig.status == EligibilityStatus.NOT_ELIGIBLE, (senior_title, elig)
