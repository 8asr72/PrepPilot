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


def test_scanned_handwritten_pdf_and_mixed_pdf_vision(container: AppContainer, tmp_path: Path) -> None:
    import io
    import pytest
    from PIL import Image, ImageDraw
    from preppilot.ingestion.pipeline import IngestionPipeline

    # Build a synthetic scanned-image PDF (zero selectable text layer)
    img = Image.new("RGB", (600, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "Sigmoid function sigma(x) = 1 / (1 + e^-x)", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    scanned_pdf = tmp_path / "handwritten.pdf"
    doc = fitz.open()
    p1 = doc.new_page(width=600, height=300)
    p1.insert_image(fitz.Rect(0, 0, 600, 300), stream=img_bytes)
    doc.save(str(scanned_pdf))
    doc.close()

    # Without vision transcriber configured, raises clear GROQ_API_KEY error
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        container.ingestion.ingest_file(file_path=scanned_pdf, subject="General")

    # With mocked vision transcriber, transcribes scanned PDF and standalone PNG cleanly
    calls: list[str] = []

    def fake_vision(img_b: bytes, mime: str, hint: str) -> str:
        assert mime == "image/jpeg"
        calls.append(hint)
        return "Backpropagation updates weights using chain rule: dL/dW = (dL/dy)*(dy/dz)*(dz/dW)."

    pipe = IngestionPipeline(
        settings=container.settings,
        store=container.store,
        retriever=container.retriever,
        vision_transcriber_provider=lambda: fake_vision,
    )
    res = pipe.ingest_file(file_path=scanned_pdf, subject="General")
    assert res["extraction_summary"]["vision_pages"] == 1
    assert len(calls) == 1

    # Mixed PDF: page 1 typed (>=40 chars, no image), page 2 scanned image -> vision called ONLY once
    calls.clear()
    mixed_pdf = tmp_path / "mixed.pdf"
    doc = fitz.open()
    mp1 = doc.new_page()
    mp1.insert_text((50, 72), "This is a typed digital page explaining gradient descent convergence clearly and accurately.")
    mp2 = doc.new_page(width=600, height=300)
    mp2.insert_image(fitz.Rect(0, 0, 600, 300), stream=img_bytes)
    doc.save(str(mixed_pdf))
    doc.close()

    mixed_res = pipe.ingest_file(file_path=mixed_pdf, subject="General")
    assert mixed_res["extraction_summary"]["text_pages"] == 1
    assert mixed_res["extraction_summary"]["vision_pages"] == 1
    assert len(calls) == 1

    # Standalone image upload
    png_path = tmp_path / "notebook_photo.png"
    png_path.write_bytes(img_bytes)
    img_res = pipe.ingest_file(file_path=png_path, subject="General")
    assert img_res["extraction_summary"]["vision_pages"] == 1


def test_universal_formats_csv_json_html_pptx_xlsx_and_docx_images(
    container: AppContainer, tmp_path: Path
) -> None:
    import io
    import zipfile
    from docx import Document as DocxDocument
    from PIL import Image
    from preppilot.ingestion.pipeline import IngestionPipeline

    # CSV
    csv_path = tmp_path / "topics.csv"
    csv_path.write_text("Subject,Topic,Difficulty\nDBMS,BCNF,Intermediate\nOS,Deadlocks,Beginner\n", encoding="utf-8")
    assert container.ingestion.ingest_file(file_path=csv_path, subject="DBMS")["chunk_count"] >= 1

    # JSON
    json_path = tmp_path / "notes.json"
    json_path.write_text('{"concept": "Vanishing Gradient", "fix": "Use ReLU or BatchNorm"}', encoding="utf-8")
    assert container.ingestion.ingest_file(file_path=json_path, subject="General")["chunk_count"] >= 1

    # HTML (script/style stripped)
    html_path = tmp_path / "page.html"
    html_path.write_text(
        "<html><head><style>.x{color:red}</style><script>alert(1)</script></head>"
        "<body><h1>TCP Handshake</h1><p>SYN, SYN-ACK, ACK establish reliable connections.</p></body></html>",
        encoding="utf-8",
    )
    html_res = container.ingestion.ingest_file(file_path=html_path, subject="CN")
    chunks = container.store.get_all_chunks(doc_ids=[html_res["doc_id"]])
    assert "TCP Handshake" in chunks[0]["text"]
    assert "alert(1)" not in chunks[0]["text"]

    # Minimal PPTX (slide + speaker note)
    pptx_path = tmp_path / "slides.pptx"
    with zipfile.ZipFile(pptx_path, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:t>Neural Networks</a:t><a:t>Sigmoid activation maps to (0,1)</a:t></p:sld>',
        )
        zf.writestr(
            "ppt/notesSlides/notesSlide1.xml",
            '<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:t>Mention vanishing gradient in deep layers.</a:t></p:notes>',
        )
    pptx_res = container.ingestion.ingest_file(file_path=pptx_path, subject="General")
    pptx_chunks = container.store.get_all_chunks(doc_ids=[pptx_res["doc_id"]])
    assert "Neural Networks" in pptx_chunks[0]["text"]
    assert "vanishing gradient" in pptx_chunks[0]["text"]

    # Minimal XLSX (shared string + sheet name)
    xlsx_path = tmp_path / "sheet.xlsx"
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheets><sheet name="Algorithms"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/sharedStrings.xml",
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<si><t>Dijkstra</t></si><si><t>O((V+E) log V)</t></si></sst>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row></sheetData></worksheet>',
        )
    xlsx_res = container.ingestion.ingest_file(file_path=xlsx_path, subject="DSA")
    xlsx_chunks = container.store.get_all_chunks(doc_ids=[xlsx_res["doc_id"]])
    assert "Dijkstra" in xlsx_chunks[0]["text"]
    assert "O((V+E) log V)" in xlsx_chunks[0]["text"]

    # DOCX with embedded image
    img = Image.new("RGB", (200, 100), "white")
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    docx_path = tmp_path / "with_image.docx"
    d = DocxDocument()
    d.add_paragraph("Deep learning lab notes.")
    d.add_picture(io.BytesIO(img_buf.getvalue()))
    d.save(str(docx_path))

    pipe = IngestionPipeline(
        settings=container.settings,
        store=container.store,
        retriever=container.retriever,
        vision_transcriber_provider=lambda: (lambda b, m, h: "Handwritten diagram: Forward -> Loss -> Backward"),
    )
    docx_res = pipe.ingest_file(file_path=docx_path, subject="General")
    docx_chunks = container.store.get_all_chunks(doc_ids=[docx_res["doc_id"]])
    assert "Deep learning lab notes." in docx_chunks[0]["text"]
    assert "Forward -> Loss -> Backward" in docx_chunks[0]["text"]


def test_batched_pdf_vision_and_missing_marker_fallback(
    container: AppContainer, tmp_path: Path
) -> None:
    import io
    from PIL import Image
    from preppilot.ingestion.pipeline import IngestionPipeline

    img = Image.new("RGB", (400, 200), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    two_page_pdf = tmp_path / "two_scanned.pdf"
    doc = fitz.open()
    for _ in range(2):
        p = doc.new_page(width=400, height=200)
        p.insert_image(fitz.Rect(0, 0, 400, 200), stream=img_bytes)
    doc.save(str(two_page_pdf))
    doc.close()

    # Case 1: Batch returns both markers -> 1 batch call, 0 single-page fallbacks
    batch_calls: list[list[int]] = []
    single_calls: list[str] = []

    def full_batch(items: list[tuple[bytes, str, int]], hint: str) -> dict[int, str]:
        pnums = [p for _, _, p in items]
        batch_calls.append(pnums)
        return {1: "Page one notes on CNNs.", 2: "Page two notes on RNNs."}

    def track_single(b: bytes, m: str, h: str) -> str:
        single_calls.append(h)
        return "Fallback single page text."

    pipe = IngestionPipeline(
        settings=container.settings,
        store=container.store,
        retriever=container.retriever,
        vision_transcriber_provider=lambda: track_single,
        batch_vision_transcriber_provider=lambda: full_batch,
    )
    res1 = pipe.ingest_file(file_path=two_page_pdf, subject="General")
    assert res1["extraction_summary"]["vision_pages"] == 2
    assert batch_calls == [[1, 2]]
    assert single_calls == []

    # Case 2: Batch omits page 2 marker -> single-page fallback runs ONLY for page 2
    two_page_pdf_2 = tmp_path / "two_scanned_partial.pdf"
    doc = fitz.open()
    for idx in range(2):
        p = doc.new_page(width=400, height=200)
        p.insert_image(fitz.Rect(0, 0, 400, 200), stream=img_bytes)
        if idx == 1:
            p.draw_rect(fitz.Rect(10, 10, 20, 20), color=(0, 0, 0))
    doc.save(str(two_page_pdf_2))
    doc.close()

    batch_calls.clear()
    single_calls.clear()

    def partial_batch(items: list[tuple[bytes, str, int]], hint: str) -> dict[int, str]:
        batch_calls.append([p for _, _, p in items])
        return {1: "Page one notes only."}

    pipe2 = IngestionPipeline(
        settings=container.settings,
        store=container.store,
        retriever=container.retriever,
        vision_transcriber_provider=lambda: track_single,
        batch_vision_transcriber_provider=lambda: partial_batch,
    )
    res2 = pipe2.ingest_file(file_path=two_page_pdf_2, subject="General")
    assert res2["extraction_summary"]["vision_pages"] == 2
    assert batch_calls == [[1, 2]]
    assert len(single_calls) == 1
    assert "page 2" in single_calls[0].lower()

    # Also verify marker parsing handles missing/partial markers cleanly
    from preppilot.llm.groq_client import parse_batched_page_output

    parsed = parse_batched_page_output(
        "=== PAGE 1 ===\nFirst page text\n=== PAGE 2 ===\nSecond page text",
        [1, 2],
    )
    assert parsed == {1: "First page text", 2: "Second page text"}
    parsed_partial = parse_batched_page_output("=== PAGE 1 ===\nOnly first page", [1, 2])
    assert parsed_partial == {1: "Only first page"}


def test_call_with_retry_retries_429_and_succeeds() -> None:
    import pytest
    from preppilot.llm.groq_client import call_with_retry

    class RateLimitError(Exception):
        status_code = 429

    attempts = 0
    sleeps: list[float] = []

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RateLimitError("Too many requests")
        return "ok"

    result = call_with_retry(flaky, max_retries=4, base_delay=0.1, sleep_fn=sleeps.append)
    assert result == "ok"
    assert attempts == 3
    assert len(sleeps) == 2

    # Non-retryable error fails immediately without sleeping
    non_retry_attempts = 0
    non_retry_sleeps: list[float] = []

    def bad_input() -> str:
        nonlocal non_retry_attempts
        non_retry_attempts += 1
        raise ValueError("invalid payload")

    with pytest.raises(ValueError, match="invalid payload"):
        call_with_retry(bad_input, max_retries=4, sleep_fn=non_retry_sleeps.append)
    assert non_retry_attempts == 1
    assert non_retry_sleeps == []


def test_prepare_image_for_vision_lifts_dark_photo() -> None:
    import io
    from PIL import Image, ImageDraw, ImageStat
    from preppilot.ingestion.pdf_extractor import prepare_image_for_vision

    # Dim phone-captured notebook paper (gray paper ~85, dark ink ~25)
    dark = Image.new("RGB", (300, 200), (85, 85, 85))
    draw = ImageDraw.Draw(dark)
    draw.rectangle((40, 40, 120, 60), fill=(25, 25, 25))
    buf = io.BytesIO()
    dark.save(buf, format="PNG")
    before_luma = ImageStat.Stat(dark.convert("L")).mean[0]
    assert before_luma < 115

    out_bytes, mime = prepare_image_for_vision(buf.getvalue(), max_px=1800)
    assert mime == "image/jpeg"
    with Image.open(io.BytesIO(out_bytes)) as after_img:
        after_luma = ImageStat.Stat(after_img.convert("L")).mean[0]
    assert after_luma > before_luma


def test_password_protected_pdf_extraction(container: AppContainer, tmp_path: Path) -> None:
    import pytest

    enc_pdf = tmp_path / "encrypted.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 72), "Secret B+ tree indexing notes for DBMS interview preparation.")
    doc.save(
        str(enc_pdf),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw="secret",
        owner_pw="owner",
    )
    doc.close()

    with pytest.raises(ValueError, match="password"):
        container.ingestion.ingest_file(file_path=enc_pdf, subject="DBMS")

    with pytest.raises(ValueError, match="password"):
        container.ingestion.ingest_file(file_path=enc_pdf, subject="DBMS", pdf_password="wrong")

    ok = container.ingestion.ingest_file(file_path=enc_pdf, subject="DBMS", pdf_password="secret")
    assert ok["chunk_count"] >= 1
    chunks = container.store.get_all_chunks(doc_ids=[ok["doc_id"]])
    assert "B+ tree" in chunks[0]["text"]


def test_pptx_and_xlsx_embedded_images_use_vision(
    container: AppContainer, tmp_path: Path
) -> None:
    import io
    import zipfile
    from PIL import Image
    from preppilot.ingestion.pipeline import IngestionPipeline

    img = Image.new("RGB", (200, 120), "white")
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    png_bytes = img_buf.getvalue()

    pptx_path = tmp_path / "with_media.pptx"
    with zipfile.ZipFile(pptx_path, "w") as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:t>CNN Architecture</a:t></p:sld>',
        )
        zf.writestr("ppt/media/diagram1.png", png_bytes)

    xlsx_path = tmp_path / "with_media.xlsx"
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheets><sheet name="Metrics"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row><c t="inlineStr"><is><t>Accuracy 95%</t></is></c></row></sheetData></worksheet>',
        )
        zf.writestr("xl/media/chart1.png", png_bytes)

    seen_hints: list[str] = []

    def fake_vision(b: bytes, m: str, h: str) -> str:
        seen_hints.append(h)
        return "Diagram shows Conv -> ReLU -> MaxPool -> Dense layers."

    pipe = IngestionPipeline(
        settings=container.settings,
        store=container.store,
        retriever=container.retriever,
        vision_transcriber_provider=lambda: fake_vision,
    )
    p_res = pipe.ingest_file(file_path=pptx_path, subject="General")
    p_text = " ".join(c["text"] for c in container.store.get_all_chunks(doc_ids=[p_res["doc_id"]]))
    assert "CNN Architecture" in p_text
    assert "MaxPool" in p_text

    x_res = pipe.ingest_file(file_path=xlsx_path, subject="General")
    x_text = " ".join(c["text"] for c in container.store.get_all_chunks(doc_ids=[x_res["doc_id"]]))
    assert "Accuracy 95%" in x_text
    assert "MaxPool" in x_text
    assert len(seen_hints) == 2


def test_zip_bundle_extraction_and_zip_slip_guard(
    container: AppContainer, tmp_path: Path
) -> None:
    import zipfile
    import pytest

    good_zip = tmp_path / "bundle.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("notes.txt", "Operating systems scheduling uses round robin and MLFQ.")
        zf.writestr("topics.csv", "Subject,Topic\nCN,HTTP/3 QUIC\n")

    res = container.ingestion.ingest_file(file_path=good_zip, subject="General")
    all_text = "\n".join(c["text"] for c in container.store.get_all_chunks(doc_ids=[res["doc_id"]]))
    assert "[File: notes.txt, p.1]" in all_text
    assert "[File: topics.csv, p.1]" in all_text
    assert "round robin" in all_text
    assert "QUIC" in all_text

    bad_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.txt", "should never be extracted")

    with pytest.raises(ValueError, match="Unsafe path"):
        container.ingestion.ingest_file(file_path=bad_zip, subject="General")


def test_audio_upload_whisper_mock_and_missing_key_error(
    container: AppContainer, tmp_path: Path
) -> None:
    import pytest
    from preppilot.ingestion.pipeline import IngestionPipeline

    mp3_path = tmp_path / "lecture.mp3"
    mp3_path.write_bytes(b"ID3fake-audio-bytes")

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        container.ingestion.ingest_file(file_path=mp3_path, subject="DBMS")

    pipe = IngestionPipeline(
        settings=container.settings,
        store=container.store,
        retriever=container.retriever,
        audio_transcriber_provider=lambda: (
            lambda audio_b, name: "Today we cover MVCC, two-phase locking, and serializability."
        ),
    )
    res = pipe.ingest_file(file_path=mp3_path, subject="DBMS")
    assert res["extraction_summary"]["audio_pages"] == 1
    chunks = container.store.get_all_chunks(doc_ids=[res["doc_id"]])
    assert "MVCC" in chunks[0]["text"]
