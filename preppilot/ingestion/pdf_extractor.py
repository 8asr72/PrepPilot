"""Document extraction using PyMuPDF (PDF) plus DOCX/TXT support for resumes."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF


@dataclass(slots=True)
class PageContent:
    """Extracted and cleaned text for a single document page."""

    page_number: int
    text: str


_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_MULTISPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PAGE_NUMBER_LINE_RE = re.compile(r"^\s*(?:page\s*)?\d+\s*(?:of|/)\s*\d+\s*$", re.IGNORECASE)
_BULLET_RE = re.compile(r"[•▪◦●■]\s*")


def clean_text(raw: str) -> str:
    """Normalize extracted document text while keeping paragraph boundaries.

    Removes control characters, repairs hyphenated line wraps, normalizes
    bullet points and whitespace, and drops standalone 'Page X of Y' lines.
    """
    if not raw:
        return ""
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHAR_RE.sub("", text)
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = _BULLET_RE.sub("- ", text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        stripped = _MULTISPACE_RE.sub(" ", line).strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if _PAGE_NUMBER_LINE_RE.match(stripped):
            continue
        cleaned_lines.append(stripped)

    result = "\n".join(cleaned_lines)
    result = _MULTI_NEWLINE_RE.sub("\n\n", result)
    return result.strip()


def extract_pdf_pages(file_path: Path) -> list[PageContent]:
    """Extract cleaned page-by-page text from a PDF using PyMuPDF."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    pages: list[PageContent] = []
    with fitz.open(str(path)) as doc:
        for index, page in enumerate(doc, start=1):
            raw_text = page.get_text("text", sort=True)
            cleaned = clean_text(raw_text)
            if cleaned:
                pages.append(PageContent(page_number=index, text=cleaned))
    return pages


def extract_docx_pages(file_path: Path) -> list[PageContent]:
    """Extract text from a DOCX file as a single logical page (or page-break chunks)."""
    from docx import Document as DocxDocument

    doc = DocxDocument(str(file_path))
    parts: list[str] = []
    for p in doc.paragraphs:
        if p.text.strip():
            parts.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    cleaned = clean_text("\n".join(parts))
    return [PageContent(page_number=1, text=cleaned)] if cleaned else []


def extract_txt_pages(file_path: Path) -> list[PageContent]:
    """Extract text from UTF-8 / Latin-1 plain-text or markdown documents."""
    path = Path(file_path)
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="latin-1", errors="ignore")
    cleaned = clean_text(raw)
    return [PageContent(page_number=1, text=cleaned)] if cleaned else []


def extract_document_pages(file_path: Path) -> list[PageContent]:
    """Dispatch extraction based on file extension (.pdf, .docx, .txt, .md)."""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_pages(file_path)
    if suffix == ".docx":
        return extract_docx_pages(file_path)
    if suffix in {".txt", ".md"}:
        return extract_txt_pages(file_path)
    raise ValueError(
        f"Unsupported document format '{suffix}'. Supported: .pdf, .docx, .txt, .md"
    )


def extract_plain_text(file_path: Path) -> str:
    """Return full cleaned text joined across all pages."""
    pages = extract_document_pages(file_path)
    return "\n\n".join(p.text for p in pages)
