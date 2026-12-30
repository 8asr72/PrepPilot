"""HTTP API client used by the PrepPilot Streamlit frontend."""

from __future__ import annotations

from typing import Any

import httpx


class PrepPilotClient:
    """Thin wrapper around the FastAPI REST endpoints."""

    def __init__(self, base_url: str, timeout: float = 90.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.request(method, url, **kwargs)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(f"API error ({resp.status_code}): {detail}")
        return resp.json()

    # Health & config
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/health")

    def update_config(
        self,
        *,
        groq_api_key: str | None = None,
        groq_model: str | None = None,
        groq_vision_model: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/config",
            json={
                "groq_api_key": groq_api_key,
                "groq_model": groq_model,
                "groq_vision_model": groq_vision_model,
            },
        )

    def list_groq_models(self) -> dict[str, Any]:
        return self._request("GET", "/api/config/models")

    # Documents
    def list_documents(self, subject: str | None = None) -> dict[str, Any]:
        params = {"subject": subject} if subject and subject != "All" else None
        return self._request("GET", "/api/documents", params=params)

    def upload_document(
        self,
        *,
        filename: str,
        content: bytes,
        subject: str,
        chunking_strategy: str,
        chunk_size: int,
        chunk_overlap: int,
        pdf_password: str = "",
    ) -> dict[str, Any]:
        url = f"{self.base_url}/api/documents/upload"
        form_data: dict[str, str] = {
            "subject": subject,
            "chunking_strategy": chunking_strategy,
            "chunk_size": str(chunk_size),
            "chunk_overlap": str(chunk_overlap),
        }
        if pdf_password.strip():
            form_data["pdf_password"] = pdf_password.strip()
        # Allow extra time for multi-page handwritten/scanned PDF vision, Office media, ZIP, or Whisper audio.
        with httpx.Client(timeout=600.0) as client:
            resp = client.post(
                url,
                files={"file": (filename, content)},
                data=form_data,
            )
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(f"API error ({resp.status_code}): {detail}")
        return resp.json()

    def get_document_chunks(self, doc_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/documents/{doc_id}/chunks")

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/api/documents/{doc_id}")

    def seed_samples(self) -> dict[str, Any]:
        return self._request("POST", "/api/documents/seed-samples")

    # Retrieval
    def search(
        self,
        *,
        query: str,
        mode: str,
        top_k: int = 5,
        subject: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/retrieval/search",
            json={
                "query": query,
                "mode": mode,
                "top_k": top_k,
                "subject": None if subject in (None, "All") else subject,
            },
        )

    # Chat
    def list_sessions(self) -> dict[str, Any]:
        return self._request("GET", "/api/chat/sessions")

    def create_session(
        self, *, title: str = "New Study Session", subject_filter: str | None = None
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/chat/sessions",
            json={"title": title, "subject_filter": subject_filter},
        )

    def get_session_messages(self, session_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/chat/sessions/{session_id}/messages")

    def delete_session(self, session_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/api/chat/sessions/{session_id}")

    def get_suggestions(
        self,
        *,
        query: str,
        limit: int = 3,
        use_llm_fallback: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/chat/suggestions",
            params={
                "q": query,
                "limit": limit,
                "use_llm_fallback": str(use_llm_fallback).lower(),
            },
        )

    def ask(
        self,
        *,
        question: str,
        session_id: str | None,
        subject: str | None,
        mode: str,
        top_k: int,
        explanation_style: str,
        allow_general_knowledge: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/chat/ask",
            json={
                "question": question,
                "session_id": session_id,
                "subject": None if subject in (None, "All") else subject,
                "mode": mode,
                "top_k": top_k,
                "explanation_style": explanation_style,
                "allow_general_knowledge": allow_general_knowledge,
            },
        )

    # Study tools
    def generate_questions(
        self, *, topic: str, difficulty: str, count: int, subject: str | None
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/study/questions",
            json={
                "topic": topic,
                "difficulty": difficulty,
                "count": count,
                "subject": None if subject in (None, "All") else subject,
            },
        )

    def generate_exercises(
        self, *, topic: str, difficulty: str, count: int, subject: str | None
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/study/exercises",
            json={
                "topic": topic,
                "difficulty": difficulty,
                "count": count,
                "subject": None if subject in (None, "All") else subject,
            },
        )

    def summarize_document(self, doc_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/study/summarize/{doc_id}")

    def related_topics(self, *, topic: str, subject: str | None) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/study/related-topics",
            json={
                "topic": topic,
                "subject": None if subject in (None, "All") else subject,
            },
        )

    # Resumes
    def list_resumes(self) -> dict[str, Any]:
        return self._request("GET", "/api/resumes")

    def upload_resume(self, *, filename: str, content: bytes) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/resumes/upload",
            files={"file": (filename, content)},
        )

    def seed_sample_resume(self) -> dict[str, Any]:
        return self._request("POST", "/api/resumes/seed-sample")

    def reanalyze_resume(self, resume_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/resumes/{resume_id}/reanalyze")

    def delete_resume(self, resume_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/api/resumes/{resume_id}")

    def get_resume_options(self) -> dict[str, Any]:
        return self._request("GET", "/api/resumes/options")

    def review_resume(
        self,
        *,
        resume_id: str,
        target_role: str,
        target_company: str = "General / Any company",
        job_description: str = "",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/resumes/{resume_id}/review",
            json={
                "target_role": target_role,
                "target_company": target_company,
                "job_description": job_description,
            },
        )

    def list_resume_reviews(self, resume_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/resumes/{resume_id}/reviews")

    def delete_resume_review(self, review_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/api/resumes/reviews/{review_id}")

    def match_resume_jobs(
        self,
        *,
        resume_id: str,
        preferred_level: str = "any",
        preferred_location: str = "",
        target_companies: list[str] | None = None,
        include_web_search: bool = True,
        max_age_days: int = 0,
        min_match_score: int = 30,
        limit: int = 24,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/resumes/{resume_id}/job-matches",
            json={
                "preferred_level": preferred_level,
                "preferred_location": preferred_location,
                "target_companies": target_companies,
                "include_web_search": include_web_search,
                "max_age_days": max_age_days,
                "min_match_score": min_match_score,
                "limit": limit,
            },
        )

    # Job Discovery, Verification, Tracking & Career Intelligence
    def get_candidate_profile(self, resume_id: str, *, rebuild: bool = False) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/api/resumes/{resume_id}/profile",
            params={"rebuild": str(rebuild).lower()},
        )

    def update_candidate_profile(self, resume_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        return self._request("PUT", f"/api/resumes/{resume_id}/profile", json=updates)

    def list_job_sources(self) -> dict[str, Any]:
        return self._request("GET", "/api/jobs/sources")

    def discover_jobs(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/api/jobs/discover"
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(url, json=payload)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(f"API error ({resp.status_code}): {detail}")
        return resp.json()

    def filter_jobs(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/jobs/filter", json=payload)

    def verify_job(self, job_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/jobs/{job_id}/verify")

    def save_job(self, job_id: str, resume_id: str) -> dict[str, Any]:
        return self._request("POST", f"/api/jobs/{job_id}/save", json={"resume_id": resume_id})

    def unsave_job(self, job_id: str, resume_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/api/jobs/{job_id}/save", params={"resume_id": resume_id})

    def list_saved_jobs(self, resume_id: str) -> dict[str, Any]:
        return self._request("GET", "/api/jobs/saved", params={"resume_id": resume_id})

    def upsert_job_application(
        self,
        *,
        job_id: str,
        resume_id: str,
        status: str,
        applied_at: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        return self._request(
            "PUT",
            f"/api/jobs/{job_id}/application",
            json={
                "resume_id": resume_id,
                "status": status,
                "applied_at": applied_at,
                "notes": notes,
            },
        )

    def list_job_applications(
        self, resume_id: str, status: str | None = None
    ) -> dict[str, Any]:
        params: dict[str, str] = {"resume_id": resume_id}
        if status and status.upper() != "ALL":
            params["status"] = status.upper()
        return self._request("GET", "/api/jobs/applications", params=params)

    def delete_job_application(self, job_id: str, resume_id: str) -> dict[str, Any]:
        return self._request(
            "DELETE", f"/api/jobs/{job_id}/application", params={"resume_id": resume_id}
        )

    def generate_skill_gap(
        self, job_id: str, resume_id: str, *, use_llm: bool = True
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/jobs/{job_id}/skill-gap",
            json={"resume_id": resume_id, "use_llm": use_llm},
        )

    def generate_job_interview_prep(
        self,
        job_id: str,
        resume_id: str,
        *,
        start_mock: bool = False,
        difficulty: str = "intermediate",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/jobs/{job_id}/interview-prep",
            json={
                "resume_id": resume_id,
                "start_mock": start_mock,
                "difficulty": difficulty,
            },
        )

    # Mock interviews
    def start_mock_interview(
        self,
        *,
        mode: str,
        subject: str | None,
        resume_id: str | None,
        difficulty: str,
        num_questions: int,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/mock-interviews",
            json={
                "mode": mode,
                "subject": subject,
                "resume_id": resume_id,
                "difficulty": difficulty,
                "num_questions": num_questions,
            },
        )

    def get_mock_interview(self, interview_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/mock-interviews/{interview_id}")

    def submit_mock_answer(
        self, *, interview_id: str, turn_id: str, user_answer: str
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/mock-interviews/{interview_id}/answer",
            json={"turn_id": turn_id, "user_answer": user_answer},
        )

    def mock_progress(self) -> dict[str, Any]:
        return self._request("GET", "/api/mock-interviews/progress")

    # Evaluation
    def run_evaluation(
        self,
        *,
        name: str,
        top_k: int,
        modes: list[str],
        include_rag_quality: bool,
        use_ragas: bool,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/evaluation/run",
            json={
                "name": name,
                "top_k": top_k,
                "modes": modes,
                "include_rag_quality": include_rag_quality,
                "use_ragas": use_ragas,
            },
        )

    def list_evaluation_runs(self) -> dict[str, Any]:
        return self._request("GET", "/api/evaluation/runs")
