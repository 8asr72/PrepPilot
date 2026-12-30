"""Application service container wiring all modular PrepPilot components."""

from __future__ import annotations

from dataclasses import dataclass

from preppilot.config import Settings
from preppilot.db.sqlite_store import SQLiteStore
from preppilot.evaluation.benchmark import RAGBenchmark
from preppilot.ingestion.pipeline import IngestionPipeline
from preppilot.interview.job_matcher import JobMatcher
from preppilot.interview.mock_interviewer import MockInterviewer
from preppilot.interview.resume_analyzer import ResumeAnalyzer
from preppilot.interview.resume_reviewer import ResumeReviewer
from preppilot.jobs.service import JobIntelligenceService
from preppilot.llm.groq_client import GroqLLMClient
from preppilot.rag.autocomplete import AutocompleteEngine
from preppilot.rag.pipeline import RAGPipeline
from preppilot.rag.study_assistant import StudyAssistant
from preppilot.retrieval.embeddings import EmbeddingProvider, create_embedder
from preppilot.retrieval.hybrid_retriever import HybridRetriever
from preppilot.retrieval.reranker import RerankerProvider, create_reranker


@dataclass
class AppContainer:
    """Holds all initialized runtime services for dependency injection and testing."""

    settings: Settings
    store: SQLiteStore
    embedder: EmbeddingProvider
    reranker: RerankerProvider
    retriever: HybridRetriever
    ingestion: IngestionPipeline
    llm: GroqLLMClient
    rag: RAGPipeline
    autocomplete: AutocompleteEngine
    study: StudyAssistant
    resumes: ResumeAnalyzer
    resume_reviewer: ResumeReviewer
    job_matcher: JobMatcher
    job_intelligence: JobIntelligenceService
    mock: MockInterviewer
    benchmark: RAGBenchmark

    @classmethod
    def build(
        cls,
        settings: Settings | None = None,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: RerankerProvider | None = None,
    ) -> AppContainer:
        cfg = settings or Settings()
        cfg.ensure_dirs()

        store = SQLiteStore(cfg.db_path)
        emb = embedder or create_embedder(
            backend=cfg.preppilot_embedder,
            model_name=cfg.embedding_model,
            auto_fallback=cfg.auto_fallback_local_models,
        )
        rr = reranker or create_reranker(
            backend=cfg.preppilot_reranker,
            model_name=cfg.reranker_model,
            auto_fallback=cfg.auto_fallback_local_models,
        )
        existing_chunks = store.get_all_chunks()
        retriever = HybridRetriever(
            settings=cfg,
            embedder=emb,
            reranker=rr,
            existing_chunks=existing_chunks,
        )
        llm = GroqLLMClient(settings=cfg)

        def _get_vision_transcriber():
            if not llm.is_configured:
                return None
            return lambda img_bytes, mime, hint: llm.transcribe_image(
                img_bytes, mime_type=mime, context_hint=hint
            ).text

        def _get_batch_vision_transcriber():
            if not llm.is_configured:
                return None
            return lambda images, hint: llm.transcribe_images_batch(
                images, context_hint=hint
            )

        def _get_audio_transcriber():
            if not llm.is_configured:
                return None
            return lambda audio_bytes, filename: llm.transcribe_audio(
                audio_bytes, filename=filename
            ).text

        ingestion = IngestionPipeline(
            settings=cfg,
            store=store,
            retriever=retriever,
            vision_transcriber_provider=_get_vision_transcriber,
            batch_vision_transcriber_provider=_get_batch_vision_transcriber,
            audio_transcriber_provider=_get_audio_transcriber,
        )
        rag = RAGPipeline(settings=cfg, store=store, retriever=retriever, llm=llm)
        autocomplete = AutocompleteEngine(store=store, llm=llm)
        study = StudyAssistant(store=store, retriever=retriever, llm=llm)
        resumes = ResumeAnalyzer(settings=cfg, store=store, llm=llm)
        resume_reviewer = ResumeReviewer(store=store, llm=llm)
        job_matcher = JobMatcher(store=store, llm=llm)
        mock = MockInterviewer(
            store=store, retriever=retriever, llm=llm, study_assistant=study
        )
        job_intelligence = JobIntelligenceService(
            settings=cfg,
            store=store,
            embedder=emb,
            reranker=rr,
            llm=llm,
            mock_interviewer=mock,
        )
        benchmark = RAGBenchmark(
            settings=cfg, store=store, retriever=retriever, rag=rag
        )

        return cls(
            settings=cfg,
            store=store,
            embedder=emb,
            reranker=rr,
            retriever=retriever,
            ingestion=ingestion,
            llm=llm,
            rag=rag,
            autocomplete=autocomplete,
            study=study,
            resumes=resumes,
            resume_reviewer=resume_reviewer,
            job_matcher=job_matcher,
            job_intelligence=job_intelligence,
            mock=mock,
            benchmark=benchmark,
        )

    def health_payload(self) -> dict:
        return {
            "status": "ok",
            "app": self.settings.app_name,
            "version": self.settings.app_version,
            "subjects": list(self.settings.subjects),
            "documents_count": len(self.store.list_documents()),
            "chunks_indexed": self.retriever.total_chunks,
            "embedder": {
                "backend": self.embedder.backend_name,
                "model": self.embedder.model_name,
                "dimension": self.embedder.dimension,
                "is_fallback": self.embedder.is_fallback,
                "fallback_reason": self.embedder.fallback_reason,
            },
            "reranker": {
                "backend": self.reranker.backend_name,
                "model": self.reranker.model_name,
                "is_fallback": self.reranker.is_fallback,
                "fallback_reason": self.reranker.fallback_reason,
            },
            "llm": {
                "provider": "groq" if self.llm.is_configured else "offline_extractive",
                "model": self.llm.model,
                "vision_model": self.llm.vision_model,
                "audio_model": self.llm.audio_model,
                "configured": self.llm.is_configured,
            },
            "job_sources": self.job_intelligence.source_statuses(),
        }
