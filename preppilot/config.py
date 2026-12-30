"""Centralized configuration for PrepPilot using Pydantic Settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SUBJECTS: tuple[str, ...] = (
    "DBMS",
    "OS",
    "CN",
    "DSA",
    "Java",
    "Python",
    "SQL",
    "System Design",
    "General",
)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional `.env` file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "PrepPilot"
    app_version: str = "1.0.0"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    preppilot_api_url: str = "http://127.0.0.1:8000"

    # Storage paths
    preppilot_data_dir: str = "data"

    # Groq LLM, Vision OCR & Audio Transcription
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_vision_model: str = "qwen/qwen3.8-27b"
    groq_audio_model: str = "whisper-large-v3-turbo"
    groq_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    groq_max_tokens: int = Field(default=2048, ge=128, le=8192)
    pdf_vision_dpi: int = Field(default=200, ge=100, le=350)
    vision_max_image_px: int = Field(default=1800, ge=800, le=3000)
    vision_batch_size: int = Field(default=2, ge=1, le=3)
    vision_max_retries: int = Field(default=4, ge=0, le=8)
    max_embedded_images: int = Field(default=15, ge=1, le=40)
    pdf_scanned_text_threshold: int = Field(default=40, ge=0, le=500)

    # Embedder / Reranker selection
    preppilot_embedder: Literal["sentence_transformers", "local_hash"] = (
        "sentence_transformers"
    )
    embedding_model: str = "all-MiniLM-L6-v2"

    preppilot_reranker: Literal["cross_encoder", "lexical"] = "cross_encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    auto_fallback_local_models: bool = True

    # Chunking defaults
    default_chunking_strategy: Literal["fixed", "recursive"] = "recursive"
    default_chunk_size: int = Field(default=1000, ge=150, le=4000)
    default_chunk_overlap: int = Field(default=150, ge=0, le=1000)

    # Retrieval defaults
    default_top_k: int = Field(default=5, ge=1, le=20)
    initial_candidate_k: int = Field(default=20, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    min_relevance_score: float = Field(default=0.12, ge=0.0, le=1.0)

    # Supported subjects (extensible via config)
    subjects: tuple[str, ...] = DEFAULT_SUBJECTS

    # Job Discovery, Verification & Matching (all optional; never fabricated when unset)
    jsearch_api_key: str = ""
    jsearch_host: str = "jsearch.p.rapidapi.com"
    greenhouse_board_slugs: str = ""
    lever_board_slugs: str = ""
    ashby_board_slugs: str = ""
    job_cache_ttl_minutes: int = Field(default=30, ge=1, le=1440)
    job_verification_ttl_minutes: int = Field(default=60, ge=1, le=1440)
    job_request_timeout_seconds: float = Field(default=8.0, ge=2.0, le=30.0)
    job_max_concurrent_requests: int = Field(default=8, ge=1, le=20)
    job_verify_max_jobs: int = Field(default=30, ge=5, le=100)
    job_weight_skills: float = Field(default=0.35, ge=0.0, le=1.0)
    job_weight_semantic: float = Field(default=0.25, ge=0.0, le=1.0)
    job_weight_projects: float = Field(default=0.20, ge=0.0, le=1.0)
    job_weight_education: float = Field(default=0.10, ge=0.0, le=1.0)
    job_weight_location: float = Field(default=0.10, ge=0.0, le=1.0)

    @property
    def data_dir(self) -> Path:
        raw = Path(self.preppilot_data_dir)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw)

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def resumes_dir(self) -> Path:
        return self.data_dir / "resumes"

    @property
    def indexes_dir(self) -> Path:
        return self.data_dir / "indexes"

    @property
    def sample_docs_dir(self) -> Path:
        return self.data_dir / "sample_docs"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "preppilot.db"

    def ensure_dirs(self) -> None:
        """Create required runtime directories if missing."""
        for path in (
            self.data_dir,
            self.uploads_dir,
            self.resumes_dir,
            self.indexes_dir,
            self.sample_docs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
