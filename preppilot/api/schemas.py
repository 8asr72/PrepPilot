"""Pydantic request and response schemas for the PrepPilot FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalModeLiteral = Literal["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_rerank"]
DifficultyLiteral = Literal["beginner", "intermediate", "advanced"]
ExplanationStyleLiteral = Literal["concise", "detailed", "step_by_step"]


class RuntimeConfigUpdate(BaseModel):
    groq_api_key: str | None = None
    groq_model: str | None = None
    groq_vision_model: str | None = None
    groq_audio_model: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    mode: RetrievalModeLiteral = "hybrid_rrf_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    subject: str | None = None
    doc_ids: list[str] | None = None


class CreateSessionRequest(BaseModel):
    title: str = "New Study Session"
    subject_filter: str | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    session_id: str | None = None
    subject: str | None = None
    doc_ids: list[str] | None = None
    mode: RetrievalModeLiteral = "hybrid_rrf_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    explanation_style: ExplanationStyleLiteral = "concise"
    allow_general_knowledge: bool = False


class GenerateQuestionsRequest(BaseModel):
    topic: str = Field(..., min_length=2)
    difficulty: DifficultyLiteral = "intermediate"
    count: int = Field(default=5, ge=1, le=12)
    subject: str | None = None
    doc_ids: list[str] | None = None


class GenerateExercisesRequest(BaseModel):
    topic: str = Field(..., min_length=2)
    difficulty: DifficultyLiteral = "intermediate"
    count: int = Field(default=3, ge=1, le=8)
    subject: str | None = None


class RelatedTopicsRequest(BaseModel):
    topic: str = Field(..., min_length=2)
    subject: str | None = None


class StartMockInterviewRequest(BaseModel):
    mode: Literal["subject", "resume"] = "subject"
    subject: str | None = "DBMS"
    resume_id: str | None = None
    difficulty: DifficultyLiteral = "intermediate"
    num_questions: int = Field(default=4, ge=1, le=10)


class SubmitMockAnswerRequest(BaseModel):
    turn_id: str
    user_answer: str = Field(..., min_length=1)


class ResumeReviewRequest(BaseModel):
    target_role: str = Field(..., min_length=2)
    target_company: str = "General / Any company"
    job_description: str = ""


class JobMatchRequest(BaseModel):
    preferred_level: Literal["any", "intern", "entry", "mid"] = "any"
    preferred_location: str = ""
    target_companies: list[str] | None = None
    include_web_search: bool = True
    max_age_days: int = Field(default=0, ge=0, le=365)
    min_match_score: int = Field(default=30, ge=0, le=95)
    limit: int = Field(default=24, ge=1, le=40)


class EvaluationRunRequest(BaseModel):
    name: str = "Retrieval Benchmark"
    top_k: int = Field(default=5, ge=1, le=15)
    modes: list[RetrievalModeLiteral] = Field(
        default_factory=lambda: [
            "vector_only",
            "bm25_only",
            "hybrid_rrf",
            "hybrid_rrf_rerank",
        ]
    )
    include_rag_quality: bool = True
    use_ragas: bool = False
    custom_cases: list[dict[str, Any]] | None = None
