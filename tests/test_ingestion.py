"""Tests for PDF extraction, text cleaning, fixed & recursive chunking, and ingestion."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

from preppilot.api.state import AppContainer
from preppilot.ingestion.chunker import chunk_pages, fixed_size_chunk, recursive_chunk
from preppilot.ingestion.pdf_extractor import PageContent, clean_text, extract_pdf_pages


def test_clean_text_removes_artifacts_and_repairs_hyphens() -> None:
    raw = "Data-\nbase   normalization\x00\n\n\nPage 2 of 10\n• First\tpoint"
    cleaned = clean_text(raw)
    assert "Database normalization" in cleaned
    assert "Page 2 of 10" not in cleaned
    assert "\x00" not in cleaned
    assert "- First point" in cleaned


def test_fixed_size_and_recursive_chunking_with_overlap() -> None:
    para = (
        "ACID properties ensure reliable database transactions. "
        "Atomicity means all or nothing commits. "
        "Consistency guarantees valid state transitions with constraints. "
        "Isolation prevents concurrent interference among transactions. "
        "Durability persists committed data even after crashes via WAL logs.\n\n"
        "Normalization eliminates insertion, update, and deletion anomalies."
    )
    fixed = fixed_size_chunk(para, chunk_size=140, chunk_overlap=30)
    assert len(fixed) >= 2
    assert all(len(c) <= 155 for c in fixed)

    rec = recursive_chunk(para, chunk_size=160, chunk_overlap=30)
    assert len(rec) >= 2
    assert any("Normalization" in c for c in rec)


def test_chunk_pages_attaches_metadata() -> None:
    pages = [
        PageContent(page_number=1, text="TCP uses SYN, SYN-ACK, ACK three-way handshake."),
        PageContent(page_number=2, text="DNS translates domain names to IP addresses."),
    ]
    chunks = chunk_pages(
        pages,
        doc_id="doc_test",
        filename="cn.pdf",
        subject="CN",
        strategy="recursive",
        chunk_size=200,
        chunk_overlap=20,
    )
    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert chunks[0].metadata["subject"] == "CN"
    assert chunks[0].metadata["doc_id"] == "doc_test"


def test_pdf_extraction_and_dedup_ingestion(container: AppContainer, tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample_os.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 72), "Deadlocks require mutual exclusion, hold and wait, no preemption, circular wait.")
    doc.save(str(pdf_path))
    doc.close()

    pages = extract_pdf_pages(pdf_path)
    assert len(pages) == 1
    assert "Deadlocks" in pages[0].text

    first = container.ingestion.ingest_file(file_path=pdf_path, subject="OS", strategy="fixed", chunk_size=300, chunk_overlap=40)
    assert first["deduplicated"] is False
    assert first["chunk_count"] >= 1
    assert container.retriever.total_chunks == first["chunk_count"]

    second = container.ingestion.ingest_file(file_path=pdf_path, subject="OS")
    assert second["deduplicated"] is True
    assert container.retriever.total_chunks == first["chunk_count"]

    assert container.ingestion.delete_document(first["doc_id"]) is True
    assert container.retriever.total_chunks == 0
