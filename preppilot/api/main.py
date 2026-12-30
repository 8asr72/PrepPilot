"""FastAPI backend exposing all PrepPilot RAG, study, resume, mock interview & eval APIs."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from preppilot.api.schemas import (
    AskRequest,
    CandidateProfileUpdateRequest,
    CreateSessionRequest,
    EvaluationRunRequest,
    GenerateExercisesRequest,
    GenerateQuestionsRequest,
    JobApplicationUpdateRequest,
    JobDiscoverRequest,
    JobFilterRequest,
    JobInterviewPrepRequest,
    JobMatchRequest,
    RelatedTopicsRequest,
    ResumeReviewRequest,
    RuntimeConfigUpdate,
    SaveJobRequest,
    SearchRequest,
    SkillGapRequest,
    StartMockInterviewRequest,
    SubmitMockAnswerRequest,
)
from preppilot.api.state import AppContainer
from preppilot.config import Settings

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        if container is not None:
            fastapi_app.state.container = container
        elif not hasattr(fastapi_app.state, "container"):
            fastapi_app.state.container = AppContainer.build(Settings())
        yield

    fastapi_app = FastAPI(
        title="PrepPilot API",
        version="1.0.0",
        description=(
            "AI-powered technical interview preparation platform combining PyMuPDF ingestion, "
            "Sentence Transformers + FAISS vector search, BM25 + RRF + Cross-Encoder reranking, "
            "Groq RAG, resume analysis, mock interviews, and retrieval evaluation."
        ),
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_c(req: Request) -> AppContainer:
        return req.app.state.container

    # ------------------------------------------------------------------
    # Health & Runtime Config
    # ------------------------------------------------------------------
    @fastapi_app.get("/api/health")
    def health(request: Request) -> dict:
        return get_c(request).health_payload()

    @fastapi_app.post("/api/config")
    def update_config(payload: RuntimeConfigUpdate, request: Request) -> dict:
        c = get_c(request)
        if (
            payload.groq_api_key is not None
            or payload.groq_model is not None
            or payload.groq_vision_model is not None
            or payload.groq_audio_model is not None
        ):
            new_key = (
                payload.groq_api_key
                if payload.groq_api_key is not None
                else c.llm.api_key
            )
            c.llm.update_key(
                new_key,
                model=payload.groq_model,
                vision_model=payload.groq_vision_model,
                audio_model=payload.groq_audio_model,
            )
        return c.health_payload()

    @fastapi_app.get("/api/config/models")
    def list_groq_models(request: Request) -> dict:
        c = get_c(request)
        fallback_models = [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "llama-3.1-8b-instant",
            "qwen/qwen3.8-27b",
        ]
        if not c.llm.is_configured:
            return {
                "models": fallback_models,
                "current_model": c.llm.model,
                "current_vision_model": c.llm.vision_model,
                "source": "defaults",
            }
        try:
            models = c.llm.list_chat_models()
            return {
                "models": models or fallback_models,
                "current_model": c.llm.model,
                "current_vision_model": c.llm.vision_model,
                "source": "groq_live" if models else "defaults",
            }
        except Exception as exc:
            logger.warning("Failed to fetch live Groq models: %s", exc)
            return {
                "models": fallback_models,
                "current_model": c.llm.model,
                "current_vision_model": c.llm.vision_model,
                "source": "defaults",
                "error": str(exc),
            }

    # ------------------------------------------------------------------
    # Document Ingestion & Knowledge Base
    # ------------------------------------------------------------------
    @fastapi_app.post("/api/documents/upload")
    async def upload_document(
        request: Request,
        file: UploadFile = File(...),
        subject: str = Form("General"),
        chunking_strategy: Literal["fixed", "recursive"] = Form("recursive"),
        chunk_size: int = Form(700),
        chunk_overlap: int = Form(120),
        pdf_password: str = Form(""),
    ) -> dict:
        c = get_c(request)
        content = await file.read()
        try:
            doc = c.ingestion.ingest_bytes(
                filename=file.filename or "uploaded.pdf",
                content=content,
                subject=subject,
                strategy=chunking_strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                pdf_password=pdf_password.strip() or None,
            )
            if not doc.get("deduplicated"):
                c.autocomplete.index_chunks(
                    c.store.get_all_chunks(doc_ids=[doc["doc_id"]])
                )
            return doc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @fastapi_app.get("/api/documents")
    def list_documents(
        request: Request,
        subject: str | None = Query(default=None),
    ) -> dict:
        c = get_c(request)
        docs = c.store.list_documents(subject=subject)
        return {
            "documents": docs,
            "subject_stats": c.store.get_subject_stats(),
            "total_chunks": c.retriever.total_chunks,
        }

    @fastapi_app.get("/api/documents/{doc_id}/chunks")
    def list_document_chunks(doc_id: str, request: Request) -> dict:
        c = get_c(request)
        doc = c.store.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        chunks = c.store.get_all_chunks(doc_ids=[doc_id])
        return {"document": doc, "chunks": chunks}

    @fastapi_app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str, request: Request) -> dict:
        c = get_c(request)
        deleted = c.ingestion.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        c.autocomplete.rebuild()
        return {"deleted": True, "doc_id": doc_id, "chunks_indexed": c.retriever.total_chunks}

    @fastapi_app.post("/api/documents/seed-samples")
    def seed_samples(request: Request) -> dict:
        """Generate sample technical PDFs for all 7 core subjects and ingest them idempotently."""
        c = get_c(request)
        from scripts.seed_samples import generate_sample_pdfs

        created = generate_sample_pdfs(c.settings.sample_docs_dir)
        existing_keys = {
            (d["filename"], d["subject"]): d for d in c.store.list_documents()
        }
        ingested: list[dict] = []
        for subject, path in created["study_docs"]:
            key = (path.name, subject)
            if key in existing_keys:
                ingested.append({**existing_keys[key], "deduplicated": True})
                continue
            doc = c.ingestion.ingest_file(file_path=path, subject=subject)
            c.autocomplete.index_chunks(c.store.get_all_chunks(doc_ids=[doc["doc_id"]]))
            ingested.append(doc)
        return {
            "seeded_count": sum(1 for d in ingested if not d.get("deduplicated")),
            "documents": ingested,
            "sample_resume_path": str(created["resume_path"]),
        }

    # ------------------------------------------------------------------
    # Retrieval Explorer (Compare Vector vs BM25 vs RRF vs Cross-Encoder)
    # ------------------------------------------------------------------
    @fastapi_app.post("/api/retrieval/search")
    def search_retrieval(payload: SearchRequest, request: Request) -> dict:
        c = get_c(request)
        resp = c.retriever.retrieve(
            payload.query,
            mode=payload.mode,
            top_k=payload.top_k,
            subject=payload.subject,
            doc_ids=payload.doc_ids,
        )
        return {
            "query": resp.query,
            "meta": resp.to_meta(),
            "results": [ch.to_citation() for ch in resp.chunks],
        }

    # ------------------------------------------------------------------
    # Conversational RAG Q&A & Session Memory
    # ------------------------------------------------------------------
    @fastapi_app.post("/api/chat/sessions")
    def create_session(payload: CreateSessionRequest, request: Request) -> dict:
        return get_c(request).store.create_chat_session(
            title=payload.title, subject_filter=payload.subject_filter
        )

    @fastapi_app.get("/api/chat/sessions")
    def list_sessions(request: Request) -> dict:
        return {"sessions": get_c(request).store.list_chat_sessions()}

    @fastapi_app.get("/api/chat/sessions/{session_id}/messages")
    def get_session_messages(session_id: str, request: Request) -> dict:
        c = get_c(request)
        session = c.store.get_chat_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found.")
        return {
            "session": session,
            "messages": c.store.get_chat_messages(session_id),
        }

    @fastapi_app.delete("/api/chat/sessions/{session_id}")
    def delete_session(session_id: str, request: Request) -> dict:
        deleted = get_c(request).store.delete_chat_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found.")
        return {"deleted": True, "session_id": session_id}

    @fastapi_app.get("/api/chat/suggestions")
    def get_chat_suggestions(
        request: Request,
        q: str = Query(default="", min_length=0),
        limit: int = Query(default=3, ge=1, le=6),
        use_llm_fallback: bool = Query(default=False),
    ) -> dict:
        c = get_c(request)
        items = c.autocomplete.suggest(
            q, limit=limit, use_llm_fallback=use_llm_fallback
        )
        return {
            "query": q,
            "suggestions": items,
            "engine_stats": c.autocomplete.stats,
        }

    @fastapi_app.post("/api/chat/ask")
    def ask_question(payload: AskRequest, request: Request) -> dict:
        c = get_c(request)
        result = c.rag.ask(
            question=payload.question,
            session_id=payload.session_id,
            subject=payload.subject,
            doc_ids=payload.doc_ids,
            mode=payload.mode,
            top_k=payload.top_k,
            explanation_style=payload.explanation_style,
            allow_general_knowledge=payload.allow_general_knowledge,
            persist=True,
        )
        c.autocomplete.record_query(payload.question)
        return result

    # ------------------------------------------------------------------
    # Study Assistant (Questions, Exercises, Summaries, Related Topics)
    # ------------------------------------------------------------------
    @fastapi_app.post("/api/study/questions")
    def generate_questions(payload: GenerateQuestionsRequest, request: Request) -> dict:
        return get_c(request).study.generate_questions(
            topic=payload.topic,
            difficulty=payload.difficulty,
            count=payload.count,
            subject=payload.subject,
            doc_ids=payload.doc_ids,
        )

    @fastapi_app.post("/api/study/exercises")
    def generate_exercises(payload: GenerateExercisesRequest, request: Request) -> dict:
        return get_c(request).study.generate_exercises(
            topic=payload.topic,
            difficulty=payload.difficulty,
            count=payload.count,
            subject=payload.subject,
        )

    @fastapi_app.post("/api/study/summarize/{doc_id}")
    def summarize_document(doc_id: str, request: Request) -> dict:
        try:
            return get_c(request).study.summarize_document(doc_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.post("/api/study/related-topics")
    def related_topics(payload: RelatedTopicsRequest, request: Request) -> dict:
        return get_c(request).study.suggest_related_topics(
            topic=payload.topic,
            subject=payload.subject,
        )

    # ------------------------------------------------------------------
    # Resume Analysis
    # ------------------------------------------------------------------
    @fastapi_app.post("/api/resumes/upload")
    async def upload_resume(request: Request, file: UploadFile = File(...)) -> dict:
        content = await file.read()
        try:
            return get_c(request).resumes.analyze_bytes(
                filename=file.filename or "resume.pdf",
                content=content,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @fastapi_app.post("/api/resumes/seed-sample")
    def seed_sample_resume(request: Request) -> dict:
        c = get_c(request)
        from scripts.seed_samples import generate_sample_pdfs

        created = generate_sample_pdfs(c.settings.sample_docs_dir)
        path = created["resume_path"]
        return c.resumes.analyze_bytes(filename=path.name, content=path.read_bytes())

    @fastapi_app.get("/api/resumes")
    def list_resumes(request: Request) -> dict:
        return {"resumes": get_c(request).store.list_resumes()}

    @fastapi_app.get("/api/resumes/options")
    def resume_options() -> dict:
        from preppilot.interview.resume_reviewer import (
            TARGET_COMPANIES,
            TARGET_ROLES,
        )

        return {
            "roles": list(TARGET_ROLES),
            "companies": list(TARGET_COMPANIES),
        }

    @fastapi_app.delete("/api/resumes/reviews/{review_id}")
    def delete_resume_review(review_id: str, request: Request) -> dict:
        deleted = get_c(request).store.delete_resume_review(review_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Resume review not found.")
        return {"deleted": True, "review_id": review_id}

    @fastapi_app.get("/api/resumes/{resume_id}")
    def get_resume(resume_id: str, request: Request) -> dict:
        res = get_c(request).store.get_resume(resume_id)
        if not res:
            raise HTTPException(status_code=404, detail="Resume not found.")
        return res

    @fastapi_app.post("/api/resumes/{resume_id}/review")
    def review_resume(
        resume_id: str,
        payload: ResumeReviewRequest,
        request: Request,
    ) -> dict:
        try:
            return get_c(request).resume_reviewer.review_resume(
                resume_id=resume_id,
                target_role=payload.target_role,
                target_company=payload.target_company,
                job_description=payload.job_description,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.get("/api/resumes/{resume_id}/reviews")
    def list_resume_reviews(resume_id: str, request: Request) -> dict:
        c = get_c(request)
        if not c.store.get_resume(resume_id):
            raise HTTPException(status_code=404, detail="Resume not found.")
        return {"reviews": c.store.list_resume_reviews(resume_id=resume_id)}

    @fastapi_app.post("/api/resumes/{resume_id}/job-matches")
    def match_resume_jobs(
        resume_id: str,
        payload: JobMatchRequest,
        request: Request,
    ) -> dict:
        try:
            return get_c(request).job_matcher.match_roles_and_jobs(
                resume_id=resume_id,
                preferred_level=payload.preferred_level,
                preferred_location=payload.preferred_location,
                target_companies=payload.target_companies,
                include_web_search=payload.include_web_search,
                max_age_days=payload.max_age_days,
                min_match_score=payload.min_match_score,
                limit=payload.limit,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.post("/api/resumes/{resume_id}/reanalyze")
    def reanalyze_resume(resume_id: str, request: Request) -> dict:
        try:
            return get_c(request).resumes.reanalyze_resume(resume_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.delete("/api/resumes/{resume_id}")
    def delete_resume(resume_id: str, request: Request) -> dict:
        deleted = get_c(request).store.delete_resume(resume_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Resume not found.")
        return {"deleted": True, "resume_id": resume_id}

    # ------------------------------------------------------------------
    # Candidate Profile, Job Discovery, Verification & Career Intelligence
    # ------------------------------------------------------------------
    @fastapi_app.get("/api/resumes/{resume_id}/profile")
    def get_candidate_profile(
        resume_id: str,
        request: Request,
        rebuild: bool = Query(default=False),
    ) -> dict:
        try:
            prof = get_c(request).job_intelligence.get_or_build_profile(
                resume_id, force_rebuild=rebuild
            )
            return prof.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.put("/api/resumes/{resume_id}/profile")
    def update_candidate_profile(
        resume_id: str,
        payload: CandidateProfileUpdateRequest,
        request: Request,
    ) -> dict:
        try:
            updates = {k: v for k, v in payload.model_dump().items() if v is not None}
            prof = get_c(request).job_intelligence.update_profile(resume_id, updates)
            return prof.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.get("/api/jobs/sources")
    def list_job_sources(request: Request) -> dict:
        return {"sources": get_c(request).job_intelligence.source_statuses()}

    @fastapi_app.post("/api/jobs/discover")
    def discover_jobs(payload: JobDiscoverRequest, request: Request) -> dict:
        try:
            return get_c(request).job_intelligence.discover_and_match(
                resume_id=payload.resume_id,
                extra_roles=payload.extra_roles,
                preferred_location=payload.preferred_location,
                country=payload.country,
                city_filter=payload.city,
                preferred_work_mode=payload.preferred_work_mode,
                region=payload.region,
                employment_types=payload.employment_types,
                work_modes=payload.work_modes,
                company_filter=payload.company_filter,
                title_filter=payload.title_filter,
                max_experience_years=payload.max_experience_years,
                min_salary=payload.min_salary,
                max_salary=payload.max_salary,
                eligibility_statuses=payload.eligibility_statuses,
                verification_statuses=payload.verification_statuses,
                sort_by=payload.sort_by,
                include_web_search=payload.include_web_search,
                verify_availability=payload.verify_availability,
                force_refresh=payload.force_refresh,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.post("/api/jobs/filter")
    def filter_jobs(payload: JobFilterRequest, request: Request) -> dict:
        return get_c(request).job_intelligence.filter_cached_jobs(
            resume_id=payload.resume_id,
            region=payload.region,
            country=payload.country,
            city=payload.city,
            employment_types=payload.employment_types,
            work_modes=payload.work_modes,
            company_filter=payload.company_filter,
            title_filter=payload.title_filter,
            max_experience_years=payload.max_experience_years,
            min_salary=payload.min_salary,
            max_salary=payload.max_salary,
            eligibility_statuses=payload.eligibility_statuses,
            verification_statuses=payload.verification_statuses,
            sort_by=payload.sort_by,
            preferred_location=payload.preferred_location,
        )

    @fastapi_app.get("/api/jobs/saved")
    def list_saved_jobs(
        request: Request,
        resume_id: str = Query(...),
    ) -> dict:
        return {"jobs": get_c(request).store.list_saved_jobs(resume_id)}

    @fastapi_app.get("/api/jobs/applications")
    def list_job_applications(
        request: Request,
        resume_id: str = Query(...),
        status: str | None = Query(default=None),
    ) -> dict:
        return {
            "applications": get_c(request).store.list_job_applications(
                resume_id=resume_id, status=status
            )
        }

    @fastapi_app.get("/api/jobs/{job_id}")
    def get_job_detail(job_id: str, request: Request) -> dict:
        c = get_c(request)
        job = c.store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return {
            "job": job,
            "verification_history": c.store.list_job_verification_history(job_id),
        }

    @fastapi_app.post("/api/jobs/{job_id}/verify")
    def verify_job(job_id: str, request: Request) -> dict:
        try:
            return get_c(request).job_intelligence.verify_single_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.post("/api/jobs/{job_id}/save")
    def save_job(job_id: str, payload: SaveJobRequest, request: Request) -> dict:
        c = get_c(request)
        if not c.store.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        if not c.store.get_resume(payload.resume_id):
            raise HTTPException(status_code=404, detail="Resume not found.")
        return c.store.save_job(resume_id=payload.resume_id, job_id=job_id)

    @fastapi_app.delete("/api/jobs/{job_id}/save")
    def unsave_job(
        job_id: str,
        request: Request,
        resume_id: str = Query(...),
    ) -> dict:
        removed = get_c(request).store.unsave_job(resume_id=resume_id, job_id=job_id)
        return {"deleted": removed, "job_id": job_id}

    @fastapi_app.put("/api/jobs/{job_id}/application")
    def upsert_job_application(
        job_id: str,
        payload: JobApplicationUpdateRequest,
        request: Request,
    ) -> dict:
        c = get_c(request)
        if not c.store.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        if not c.store.get_resume(payload.resume_id):
            raise HTTPException(status_code=404, detail="Resume not found.")
        try:
            valid_status = c.job_intelligence.validate_application_status(payload.status)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return c.store.upsert_job_application(
            resume_id=payload.resume_id,
            job_id=job_id,
            status=valid_status,
            applied_at=payload.applied_at,
            notes=payload.notes,
        )

    @fastapi_app.delete("/api/jobs/{job_id}/application")
    def delete_job_application(
        job_id: str,
        request: Request,
        resume_id: str = Query(...),
    ) -> dict:
        removed = get_c(request).store.delete_job_application(
            resume_id=resume_id, job_id=job_id
        )
        return {"deleted": removed, "job_id": job_id}

    @fastapi_app.post("/api/jobs/{job_id}/skill-gap")
    def job_skill_gap(
        job_id: str, payload: SkillGapRequest, request: Request
    ) -> dict:
        try:
            return get_c(request).job_intelligence.generate_skill_gap(
                resume_id=payload.resume_id,
                job_id=job_id,
                use_llm=payload.use_llm,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.post("/api/jobs/{job_id}/interview-prep")
    def job_interview_prep(
        job_id: str, payload: JobInterviewPrepRequest, request: Request
    ) -> dict:
        try:
            return get_c(request).job_intelligence.generate_interview_prep(
                resume_id=payload.resume_id,
                job_id=job_id,
                start_mock=payload.start_mock,
                difficulty=payload.difficulty,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Mock Interviews & Progress Analytics
    # ------------------------------------------------------------------
    @fastapi_app.post("/api/mock-interviews")
    def start_mock_interview(
        payload: StartMockInterviewRequest, request: Request
    ) -> dict:
        try:
            return get_c(request).mock.start_interview(
                mode=payload.mode,
                subject=payload.subject,
                resume_id=payload.resume_id,
                difficulty=payload.difficulty,
                num_questions=payload.num_questions,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @fastapi_app.get("/api/mock-interviews")
    def list_mock_interviews(request: Request) -> dict:
        return {"interviews": get_c(request).store.list_mock_interviews()}

    @fastapi_app.get("/api/mock-interviews/progress")
    def mock_interview_progress(request: Request) -> dict:
        return get_c(request).mock.get_progress_summary()

    @fastapi_app.get("/api/mock-interviews/{interview_id}")
    def get_mock_interview(interview_id: str, request: Request) -> dict:
        item = get_c(request).store.get_mock_interview(interview_id)
        if not item:
            raise HTTPException(status_code=404, detail="Mock interview not found.")
        return item

    @fastapi_app.post("/api/mock-interviews/{interview_id}/answer")
    def submit_mock_answer(
        interview_id: str,
        payload: SubmitMockAnswerRequest,
        request: Request,
    ) -> dict:
        try:
            return get_c(request).mock.submit_answer(
                interview_id=interview_id,
                turn_id=payload.turn_id,
                user_answer=payload.user_answer,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # RAG Evaluation & Benchmarking
    # ------------------------------------------------------------------
    @fastapi_app.post("/api/evaluation/run")
    def run_evaluation(payload: EvaluationRunRequest, request: Request) -> dict:
        return get_c(request).benchmark.run(
            name=payload.name,
            cases=payload.custom_cases,
            modes=payload.modes,
            top_k=payload.top_k,
            include_rag_quality=payload.include_rag_quality,
            use_ragas=payload.use_ragas,
        )

    @fastapi_app.get("/api/evaluation/runs")
    def list_evaluation_runs(request: Request) -> dict:
        return {"runs": get_c(request).store.list_evaluation_runs()}

    return fastapi_app


app = create_app()
