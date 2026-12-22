"""End-to-end document ingestion pipeline."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Any, Callable

from preppilot.config import Settings
from preppilot.db.sqlite_store import SQLiteStore
from preppilot.ingestion.chunker import ChunkingStrategy, chunk_pages
from preppilot.ingestion.pdf_extractor import (
    SUPPORTED_DOCUMENT_EXTENSIONS,
    AudioTranscriber,
    BatchVisionTranscriber,
    VisionTranscriber,
    extract_document_pages,
)
from preppilot.retrieval.hybrid_retriever import HybridRetriever


def _sanitize_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "document.pdf"


class IngestionPipeline:
    """Validates, stores, extracts, chunks, persists, and indexes study documents."""

    ALLOWED_EXTENSIONS = set(SUPPORTED_DOCUMENT_EXTENSIONS)

    def __init__(
        self,
        settings: Settings,
        store: SQLiteStore,
        retriever: HybridRetriever,
        vision_transcriber_provider: Callable[[], VisionTranscriber | None] | None = None,
        batch_vision_transcriber_provider: Callable[[], BatchVisionTranscriber | None] | None = None,
        audio_transcriber_provider: Callable[[], AudioTranscriber | None] | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.retriever = retriever
        self.vision_transcriber_provider = vision_transcriber_provider
        self.batch_vision_transcriber_provider = batch_vision_transcriber_provider
        self.audio_transcriber_provider = audio_transcriber_provider

    def ingest_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        subject: str,
        strategy: ChunkingStrategy | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        pdf_password: str | None = None,
        allow_duplicate: bool = False,
    ) -> dict[str, Any]:
        """Ingest uploaded bytes into SQLite + FAISS + BM25."""
        if not content:
            raise ValueError("Uploaded file is empty.")

        safe_name = _sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in self.ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(self.ALLOWED_EXTENSIONS))}"
            )

        content_hash = hashlib.sha256(content).hexdigest()
        if not allow_duplicate:
            existing = self.store.find_document_by_hash(content_hash)
            if existing:
                return {**existing, "deduplicated": True}

        chosen_strategy: ChunkingStrategy = strategy or self.settings.default_chunking_strategy
        chosen_size = chunk_size if chunk_size is not None else self.settings.default_chunk_size
        chosen_overlap = (
            chunk_overlap if chunk_overlap is not None else self.settings.default_chunk_overlap
        )

        if chosen_overlap >= chosen_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")

        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        saved_path = self.settings.uploads_dir / f"{doc_id}_{safe_name}"
        saved_path.write_bytes(content)

        try:
            transcriber = (
                self.vision_transcriber_provider()
                if self.vision_transcriber_provider is not None
                else None
            )
            batch_transcriber = (
                self.batch_vision_transcriber_provider()
                if self.batch_vision_transcriber_provider is not None
                else None
            )
            audio_transcriber = (
                self.audio_transcriber_provider()
                if self.audio_transcriber_provider is not None
                else None
            )
            extraction_summary: dict[str, Any] = {}
            pages = extract_document_pages(
                saved_path,
                vision_transcriber=transcriber,
                batch_vision_transcriber=batch_transcriber,
                audio_transcriber=audio_transcriber,
                pdf_password=pdf_password,
                scanned_text_threshold=self.settings.pdf_scanned_text_threshold,
                vision_dpi=self.settings.pdf_vision_dpi,
                max_image_px=self.settings.vision_max_image_px,
                vision_batch_size=self.settings.vision_batch_size,
                max_embedded_images=self.settings.max_embedded_images,
                stats_out=extraction_summary,
            )
            if not pages:
                raise ValueError(
                    "No readable text could be extracted from this document. "
                    "If it is a scanned, handwritten, or audio file, configure GROQ_API_KEY to enable transcription."
                )

            chunks = chunk_pages(
                pages,
                doc_id=doc_id,
                filename=safe_name,
                subject=subject,
                strategy=chosen_strategy,
                chunk_size=chosen_size,
                chunk_overlap=chosen_overlap,
            )
            if not chunks:
                raise ValueError("Chunking produced zero chunks.")

            chunk_dicts = [c.to_dict() for c in chunks]
            record = self.store.create_document(
                doc_id=doc_id,
                filename=safe_name,
                subject=subject,
                file_path=str(saved_path),
                file_size_bytes=len(content),
                page_count=len(pages),
                chunking_strategy=chosen_strategy,
                chunk_size=chosen_size,
                chunk_overlap=chosen_overlap,
                content_hash=content_hash,
                chunks=chunk_dicts,
            )
            self.retriever.add_chunks(chunk_dicts)
            return {
                **record,
                "deduplicated": False,
                "extraction_summary": extraction_summary,
            }
        except Exception:
            # Clean up orphan file on failure
            if saved_path.exists():
                saved_path.unlink(missing_ok=True)
            raise

    def ingest_file(
        self,
        *,
        file_path: Path,
        subject: str,
        strategy: ChunkingStrategy | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        pdf_password: str | None = None,
        allow_duplicate: bool = False,
    ) -> dict[str, Any]:
        """Convenience wrapper to ingest a file from disk."""
        path = Path(file_path)
        return self.ingest_bytes(
            filename=path.name,
            content=path.read_bytes(),
            subject=subject,
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            pdf_password=pdf_password,
            allow_duplicate=allow_duplicate,
        )

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from disk, SQLite, and rebuild retrieval indexes."""
        record = self.store.get_document(doc_id)
        if not record:
            return False
        file_path = Path(record["file_path"])
        deleted = self.store.delete_document(doc_id)
        if deleted:
            if file_path.exists():
                file_path.unlink(missing_ok=True)
            remaining = self.store.get_all_chunks()
            self.retriever.rebuild(remaining)
        return deleted
