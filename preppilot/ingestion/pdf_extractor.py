"""Universal document extraction supporting typed/handwritten/encrypted PDFs, Word, PPTX, XLSX, images, audio/video, ZIP, and structured data."""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

import pymupdf as fitz  # PyMuPDF

logger = logging.getLogger(__name__)

# Single-image callback: (image_bytes, mime_type, context_hint) -> text
VisionTranscriber = Callable[[bytes, str, str], str]
# Batched callback: ([(image_bytes, mime_type, page_number), ...], context_hint) -> {page_number: text}
BatchVisionTranscriber = Callable[[list[tuple[bytes, str, int]], str], dict[int, str]]
# Audio/video callback: (audio_bytes, filename) -> transcript text
AudioTranscriber = Callable[[bytes, str], str]

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)
AUDIO_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".mp4"}
)
ARCHIVE_EXTENSIONS: frozenset[str] = frozenset({".zip"})

SUPPORTED_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".docx", ".txt", ".md", ".csv", ".tsv", ".json", ".html", ".htm", ".pptx", ".xlsx"}
    | IMAGE_EXTENSIONS
    | AUDIO_VIDEO_EXTENSIONS
    | ARCHIVE_EXTENSIONS
)

MAX_ZIP_FILES = 25
MAX_ZIP_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB bomb guard


@dataclass(slots=True)
class PageContent:
    """Extracted and cleaned text for a single document page, slide, sheet, image, or transcript."""

    page_number: int
    text: str
    method: str = "text"  # "text" | "vision" | "text+vision" | "audio"


_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_MULTISPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:page\s*)?\d+\s*(?:of|/)\s*\d+\s*$", re.IGNORECASE
)
_BULLET_RE = re.compile(
    r"[•‣▪◦●■∙\uf0b7\uf0a7\uf0d8\uf076\uf0fc\u2022\u2023\u25aa\u25e6\u25cf\u25a0]\s*"
)


def clean_text(raw: str) -> str:
    """Normalize extracted document text while keeping paragraph boundaries."""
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


def prepare_image_for_vision(raw_bytes: bytes, *, max_px: int = 1800) -> tuple[bytes, str]:
    """Normalize orientation, lighting (adaptive lift for dark photos), contrast, sharpness, and size."""
    from PIL import Image, ImageEnhance, ImageOps, ImageStat

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            rgba = img.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            img = bg
        elif img.mode != "RGB":
            img = img.convert("RGB")

        # Lift brightness gently on dim/shadowed phone photos before autocontrast
        mean_luma = ImageStat.Stat(img.convert("L")).mean[0]
        if mean_luma < 115:
            lift = min(1.6, 130.0 / max(40.0, mean_luma))
            img = ImageEnhance.Brightness(img).enhance(lift)

        img = ImageOps.autocontrast(img, cutoff=1)
        img = ImageEnhance.Sharpness(img).enhance(1.35)

        w, h = img.size
        longest = max(w, h)
        if longest > max_px:
            scale = max_px / float(longest)
            img = img.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.LANCZOS,
            )

        out = io.BytesIO()
        img.save(out, format="JPEG", quality=88, optimize=True)
        return out.getvalue(), "image/jpeg"


def _vision_required_error(kind: str) -> ValueError:
    return ValueError(
        f"This {kind} contains scanned/handwritten image content without embedded text. "
        "Configure GROQ_API_KEY in .env or Sidebar Settings to enable vision transcription."
    )


def _audio_required_error() -> ValueError:
    return ValueError(
        "Audio/video transcription requires GROQ_API_KEY in .env or Sidebar Settings (Groq Whisper)."
    )


def _empty_stats() -> dict[str, Any]:
    return {
        "text_pages": 0,
        "vision_pages": 0,
        "hybrid_pages": 0,
        "audio_pages": 0,
        "skipped_scanned_pages": 0,
        "vision_errors": [],
    }


def _transcribe_media_items(
    items: list[tuple[bytes, str, str]],
    *,
    vision_transcriber: VisionTranscriber | None,
    batch_vision_transcriber: BatchVisionTranscriber | None,
    context_hint: str,
    batch_size: int = 2,
    max_image_px: int = 1800,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Transcribe embedded images in batches with automatic single-image fallback."""
    if not items or (vision_transcriber is None and batch_vision_transcriber is None):
        return [], []

    prepared: list[tuple[bytes, str, int, str]] = []
    errors: list[str] = []
    for idx, (raw, _, label) in enumerate(items, start=1):
        try:
            jb, jm = prepare_image_for_vision(raw, max_px=max_image_px)
            prepared.append((jb, jm, idx, label))
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    label_by_id = {idx: label for _, _, idx, label in prepared}
    outputs: dict[int, str] = {}
    step = max(1, min(3, batch_size))

    for i in range(0, len(prepared), step):
        group = prepared[i : i + step]
        batch_payload = [(jb, jm, idx) for jb, jm, idx, _ in group]
        batch_res: dict[int, str] = {}
        if batch_vision_transcriber is not None and len(group) > 1:
            try:
                batch_res = batch_vision_transcriber(batch_payload, context_hint)
            except Exception as exc:
                logger.warning("Batched vision failed (%s); falling back per image.", exc)
        for jb, jm, idx, label in group:
            txt = clean_text(batch_res.get(idx, ""))
            if not txt and vision_transcriber is not None:
                try:
                    txt = clean_text(vision_transcriber(jb, jm, f"{context_hint} ({label})"))
                except Exception as exc:
                    errors.append(f"{label}: {exc}")
            if txt:
                outputs[idx] = txt

    ordered = [(label_by_id[idx], outputs[idx]) for idx in sorted(outputs)]
    return ordered, errors


def extract_pdf_pages(
    file_path: Path,
    *,
    vision_transcriber: VisionTranscriber | None = None,
    batch_vision_transcriber: BatchVisionTranscriber | None = None,
    pdf_password: str | None = None,
    scanned_text_threshold: int = 40,
    vision_dpi: int = 200,
    max_image_px: int = 1800,
    vision_batch_size: int = 2,
    stats_out: dict[str, Any] | None = None,
) -> list[PageContent]:
    """Extract text from typed, scanned, handwritten, mixed, or password-protected PDFs."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    stats = _empty_stats()
    vision_enabled = vision_transcriber is not None or batch_vision_transcriber is not None
    per_page_results: dict[int, PageContent] = {}
    pending_vision: list[tuple[int, bytes, str, str, bool]] = []  # (page_num, img_bytes, mime, cleaned_text, is_full)

    with fitz.open(str(path)) as doc:
        if doc.is_encrypted:
            pw = (pdf_password or "").strip()
            if not pw or not doc.authenticate(pw):
                raise ValueError(
                    "This PDF is password-protected. Enter the correct PDF password before uploading."
                )

        total_pages = len(doc)
        for index, page in enumerate(doc, start=1):
            raw_text = page.get_text("text", sort=True)
            cleaned = clean_text(raw_text)
            has_images = bool(page.get_images(full=True))

            needs_full_vision = len(cleaned) < scanned_text_threshold
            needs_supplement_vision = (
                not needs_full_vision and has_images and len(cleaned) < 220
            )

            if (needs_full_vision or needs_supplement_vision) and vision_enabled:
                pix = page.get_pixmap(dpi=vision_dpi, alpha=False)
                img_bytes, mime = prepare_image_for_vision(
                    pix.tobytes("png"), max_px=max_image_px
                )
                pending_vision.append((index, img_bytes, mime, cleaned, needs_full_vision))
            elif cleaned:
                # Detect image-based resume/document header banners on page 1 (e.g. Canva/black banner with name & email).
                if index == 1 and has_images and "@" not in cleaned and vision_transcriber is not None:
                    top_limit = page.rect.height * 0.25
                    has_top_image = False
                    for img_info in page.get_images(full=True):
                        for rect in page.get_image_rects(img_info[0]):
                            if rect.y0 < top_limit and rect.width > page.rect.width * 0.3:
                                has_top_image = True
                                break
                        if has_top_image:
                            break
                    if has_top_image:
                        try:
                            clip = fitz.Rect(0, 0, page.rect.width, top_limit)
                            banner_pix = page.get_pixmap(dpi=vision_dpi, clip=clip, alpha=False)
                            b_bytes, b_mime = prepare_image_for_vision(
                                banner_pix.tobytes("png"), max_px=max_image_px
                            )
                            banner_txt = clean_text(
                                vision_transcriber(b_bytes, b_mime, f"{path.name} top header banner")
                            )
                            if banner_txt and banner_txt.lower() not in cleaned.lower():
                                cleaned = f"[Header banner image text]\n{banner_txt}\n\n{cleaned}"
                                per_page_results[index] = PageContent(
                                    page_number=index, text=cleaned, method="text+vision"
                                )
                                stats["hybrid_pages"] += 1
                                continue
                        except Exception as exc:
                            logger.debug("Header banner vision extraction skipped: %s", exc)

                per_page_results[index] = PageContent(page_number=index, text=cleaned, method="text")
                stats["text_pages"] += 1
            elif needs_full_vision:
                stats["skipped_scanned_pages"] += 1

    # Process scanned/handwritten pages in compact batches (cuts API calls ~2x-3x)
    step = max(1, min(3, vision_batch_size))
    for i in range(0, len(pending_vision), step):
        group = pending_vision[i : i + step]
        batch_outputs: dict[int, str] = {}
        if batch_vision_transcriber is not None and len(group) > 1:
            try:
                batch_outputs = batch_vision_transcriber(
                    [(ib, mm, pn) for pn, ib, mm, _, _ in group],
                    f"{path.name} ({total_pages} pages)",
                )
            except Exception as exc:
                logger.warning("Batched PDF vision call failed (%s); retrying per page.", exc)

        for pn, ib, mm, existing_cleaned, is_full in group:
            transcribed = clean_text(batch_outputs.get(pn, ""))
            if not transcribed and vision_transcriber is not None:
                try:
                    hint = f"{path.name}, page {pn} of {total_pages}"
                    transcribed = clean_text(vision_transcriber(ib, mm, hint))
                except Exception as exc:
                    err_msg = f"Page {pn}: {exc}"
                    logger.warning("Vision transcription failed (%s)", err_msg)
                    stats["vision_errors"].append(err_msg)

            if transcribed:
                if is_full:
                    per_page_results[pn] = PageContent(
                        page_number=pn, text=transcribed, method="vision"
                    )
                    stats["vision_pages"] += 1
                elif transcribed.lower() not in existing_cleaned.lower():
                    combined = f"{existing_cleaned}\n\n[Visual content on page {pn}]\n{transcribed}"
                    per_page_results[pn] = PageContent(
                        page_number=pn, text=combined, method="text+vision"
                    )
                    stats["hybrid_pages"] += 1
                else:
                    per_page_results[pn] = PageContent(
                        page_number=pn, text=existing_cleaned, method="text"
                    )
                    stats["text_pages"] += 1
            elif existing_cleaned:
                per_page_results[pn] = PageContent(
                    page_number=pn, text=existing_cleaned, method="text"
                )
                stats["text_pages"] += 1
            elif is_full:
                stats["skipped_scanned_pages"] += 1

    if stats_out is not None:
        stats_out.update(stats)

    pages = [per_page_results[p] for p in sorted(per_page_results)]
    if not pages and stats["skipped_scanned_pages"] > 0:
        if stats["vision_errors"]:
            raise ValueError(
                f"Vision transcription failed on this scanned PDF: {stats['vision_errors'][0]}"
            )
        raise _vision_required_error("PDF")
    return pages


def extract_image_pages(
    file_path: Path,
    *,
    vision_transcriber: VisionTranscriber | None = None,
    max_image_px: int = 1800,
    stats_out: dict[str, Any] | None = None,
) -> list[PageContent]:
    """Extract text, equations, and diagram descriptions from an image file via vision LLM."""
    if vision_transcriber is None:
        raise _vision_required_error("image")
    path = Path(file_path)
    img_bytes, mime = prepare_image_for_vision(path.read_bytes(), max_px=max_image_px)
    transcribed = clean_text(vision_transcriber(img_bytes, mime, path.name))
    if not transcribed:
        raise ValueError("No readable text or content could be transcribed from this image.")
    if stats_out is not None:
        stats_out.update({**_empty_stats(), "vision_pages": 1})
    return [PageContent(page_number=1, text=transcribed, method="vision")]


def extract_audio_pages(
    file_path: Path,
    *,
    audio_transcriber: AudioTranscriber | None = None,
    stats_out: dict[str, Any] | None = None,
) -> list[PageContent]:
    """Transcribe audio/video lecture recordings via Groq Whisper."""
    if audio_transcriber is None:
        raise _audio_required_error()
    path = Path(file_path)
    transcript = clean_text(audio_transcriber(path.read_bytes(), path.name))
    if not transcript:
        raise ValueError("No speech content could be transcribed from this audio/video file.")
    if stats_out is not None:
        stats_out.update({**_empty_stats(), "audio_pages": 1})
    return [PageContent(page_number=1, text=transcript, method="audio")]


def extract_docx_pages(
    file_path: Path,
    *,
    vision_transcriber: VisionTranscriber | None = None,
    batch_vision_transcriber: BatchVisionTranscriber | None = None,
    max_image_px: int = 1800,
    max_embedded_images: int = 15,
    vision_batch_size: int = 2,
    stats_out: dict[str, Any] | None = None,
) -> list[PageContent]:
    """Extract paragraphs, tables, and embedded images from a DOCX file."""
    from docx import Document as DocxDocument

    path = Path(file_path)
    doc = DocxDocument(str(path))
    parts: list[str] = []
    for p in doc.paragraphs:
        if p.text.strip():
            parts.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)

    vision_count = 0
    vision_errors: list[str] = []
    if vision_transcriber is not None or batch_vision_transcriber is not None:
        with zipfile.ZipFile(str(path), "r") as zf:
            media = sorted(
                name
                for name in zf.namelist()
                if name.startswith("word/media/")
                and Path(name).suffix.lower() in IMAGE_EXTENSIONS
            )[:max_embedded_images]
            items = [(zf.read(m), "", f"image {i}") for i, m in enumerate(media, start=1)]
        transcribed, vision_errors = _transcribe_media_items(
            items,
            vision_transcriber=vision_transcriber,
            batch_vision_transcriber=batch_vision_transcriber,
            context_hint=path.name,
            batch_size=vision_batch_size,
            max_image_px=max_image_px,
        )
        for label, txt in transcribed:
            parts.append(f"[Embedded {label}]\n{txt}")
            vision_count += 1

    cleaned = clean_text("\n".join(parts))
    if not cleaned:
        return []
    method = "text+vision" if vision_count and len(parts) > vision_count else ("vision" if vision_count else "text")
    if stats_out is not None:
        stats_out.update(
            {
                **_empty_stats(),
                "text_pages": 1 if method == "text" else 0,
                "vision_pages": 1 if method == "vision" else 0,
                "hybrid_pages": 1 if method == "text+vision" else 0,
                "vision_errors": vision_errors,
            }
        )
    return [PageContent(page_number=1, text=cleaned, method=method)]


def extract_txt_pages(file_path: Path) -> list[PageContent]:
    """Extract text from UTF-8 / Latin-1 plain-text or markdown documents."""
    path = Path(file_path)
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="latin-1", errors="ignore")
    cleaned = clean_text(raw)
    return [PageContent(page_number=1, text=cleaned, method="text")] if cleaned else []


def extract_csv_pages(file_path: Path, *, rows_per_page: int = 80) -> list[PageContent]:
    """Extract CSV/TSV files into readable row-by-row pages preserving column headers."""
    path = Path(file_path)
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="latin-1", errors="ignore")

    reader = list(csv.reader(io.StringIO(raw), delimiter=delimiter))
    if not reader:
        return []
    headers = [h.strip() or f"col_{i + 1}" for i, h in enumerate(reader[0])]
    data_rows = reader[1:] or [reader[0]]

    formatted_rows: list[str] = []
    for row in data_rows:
        pairs = [
            f"{headers[i] if i < len(headers) else f'col_{i + 1}'}: {val.strip()}"
            for i, val in enumerate(row)
            if val.strip()
        ]
        if pairs:
            formatted_rows.append(" | ".join(pairs))

    pages: list[PageContent] = []
    for idx in range(0, len(formatted_rows), rows_per_page):
        chunk_text = clean_text("\n".join(formatted_rows[idx : idx + rows_per_page]))
        if chunk_text:
            pages.append(
                PageContent(
                    page_number=(idx // rows_per_page) + 1,
                    text=chunk_text,
                    method="text",
                )
            )
    return pages


def extract_json_pages(file_path: Path) -> list[PageContent]:
    """Extract structured JSON documents cleanly into searchable text."""
    path = Path(file_path)
    raw = path.read_text(encoding="utf-8", errors="ignore")
    try:
        parsed = json.loads(raw)
        pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        pretty = raw
    cleaned = clean_text(pretty)
    return [PageContent(page_number=1, text=cleaned, method="text")] if cleaned else []


class _SimpleHTMLTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: list[str] = []
        self._block_tags = {
            "p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section"
        }

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in ("script", "style", "noscript"):
            self._skip = True
        elif low in self._block_tags:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in ("script", "style", "noscript"):
            self._skip = False
        elif low in self._block_tags:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def extract_html_pages(file_path: Path) -> list[PageContent]:
    """Extract clean readable text from HTML files while skipping scripts/styles."""
    raw = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    parser = _SimpleHTMLTextParser()
    parser.feed(raw)
    cleaned = clean_text(parser.get_text())
    return [PageContent(page_number=1, text=cleaned, method="text")] if cleaned else []


def _slide_sort_key(name: str) -> int:
    m = re.search(r"(\d+)\.xml$", name)
    return int(m.group(1)) if m else 0


def _collect_xml_text(xml_bytes: bytes, *, tag_suffix: str = "}t") -> list[str]:
    root = ET.fromstring(xml_bytes)
    lines: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith(tag_suffix) and elem.text and elem.text.strip():
            lines.append(elem.text.strip())
    return lines


def extract_pptx_pages(
    file_path: Path,
    *,
    vision_transcriber: VisionTranscriber | None = None,
    batch_vision_transcriber: BatchVisionTranscriber | None = None,
    max_image_px: int = 1800,
    max_embedded_images: int = 15,
    vision_batch_size: int = 2,
    stats_out: dict[str, Any] | None = None,
) -> list[PageContent]:
    """Extract text, speaker notes, and embedded images from a PPTX archive."""
    path = Path(file_path)
    pages: list[PageContent] = []
    stats = _empty_stats()
    with zipfile.ZipFile(str(path), "r") as zf:
        names = set(zf.namelist())
        slides = sorted(
            (n for n in names if re.match(r"ppt/slides/slide\d+\.xml$", n)),
            key=_slide_sort_key,
        )
        for idx, slide_name in enumerate(slides, start=1):
            parts = _collect_xml_text(zf.read(slide_name), tag_suffix="}t")
            num = _slide_sort_key(slide_name)
            notes_name = f"ppt/notesSlides/notesSlide{num}.xml"
            if notes_name in names:
                note_lines = _collect_xml_text(zf.read(notes_name), tag_suffix="}t")
                if note_lines:
                    parts.append("Notes: " + " ".join(note_lines))
            cleaned = clean_text("\n".join(parts))
            if cleaned:
                pages.append(PageContent(page_number=idx, text=cleaned, method="text"))
                stats["text_pages"] += 1

        if vision_transcriber is not None or batch_vision_transcriber is not None:
            media = sorted(
                n
                for n in names
                if n.startswith("ppt/media/") and Path(n).suffix.lower() in IMAGE_EXTENSIONS
            )[:max_embedded_images]
            items = [(zf.read(m), "", f"slide image {i}") for i, m in enumerate(media, start=1)]
            transcribed, errors = _transcribe_media_items(
                items,
                vision_transcriber=vision_transcriber,
                batch_vision_transcriber=batch_vision_transcriber,
                context_hint=path.name,
                batch_size=vision_batch_size,
                max_image_px=max_image_px,
            )
            stats["vision_errors"].extend(errors)
            if transcribed:
                joined = clean_text("\n\n".join(f"[{lbl}]\n{txt}" for lbl, txt in transcribed))
                pages.append(
                    PageContent(page_number=len(pages) + 1, text=joined, method="vision")
                )
                stats["vision_pages"] += 1

    if stats_out is not None:
        stats_out.update(stats)
    return pages


def extract_xlsx_pages(
    file_path: Path,
    *,
    vision_transcriber: VisionTranscriber | None = None,
    batch_vision_transcriber: BatchVisionTranscriber | None = None,
    max_image_px: int = 1800,
    max_embedded_images: int = 15,
    vision_batch_size: int = 2,
    stats_out: dict[str, Any] | None = None,
) -> list[PageContent]:
    """Extract cell text across sheets plus embedded images from an XLSX workbook."""
    path = Path(file_path)
    pages: list[PageContent] = []
    stats = _empty_stats()
    with zipfile.ZipFile(str(path), "r") as zf:
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.iter():
                if si.tag.endswith("}si"):
                    txt = "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t"))
                    shared_strings.append(txt)

        sheet_names: dict[int, str] = {}
        if "xl/workbook.xml" in names:
            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            for idx, sh in enumerate(
                (e for e in wb_root.iter() if e.tag.endswith("}sheet")), start=1
            ):
                sheet_names[idx] = sh.attrib.get("name", f"Sheet {idx}")

        sheets = sorted(
            (n for n in names if re.match(r"xl/worksheets/sheet\d+\.xml$", n)),
            key=_slide_sort_key,
        )
        for idx, sheet_path in enumerate(sheets, start=1):
            root = ET.fromstring(zf.read(sheet_path))
            rows_out: list[str] = []
            sheet_title = sheet_names.get(_slide_sort_key(sheet_path), f"Sheet {idx}")
            for row in root.iter():
                if not row.tag.endswith("}row"):
                    continue
                vals: list[str] = []
                for cell in row:
                    if not cell.tag.endswith("}c"):
                        continue
                    cell_type = cell.attrib.get("t", "")
                    val_text = ""
                    if cell_type == "inlineStr":
                        val_text = "".join(
                            t.text or "" for t in cell.iter() if t.tag.endswith("}t")
                        )
                    else:
                        v_elem = next((ch for ch in cell if ch.tag.endswith("}v")), None)
                        if v_elem is not None and v_elem.text is not None:
                            raw_v = v_elem.text
                            if cell_type == "s":
                                try:
                                    val_text = shared_strings[int(raw_v)]
                                except (ValueError, IndexError):
                                    val_text = raw_v
                            else:
                                val_text = raw_v
                    if val_text.strip():
                        vals.append(val_text.strip())
                if vals:
                    rows_out.append(" | ".join(vals))
            if rows_out:
                text = clean_text(f"Sheet: {sheet_title}\n" + "\n".join(rows_out))
                pages.append(PageContent(page_number=idx, text=text, method="text"))
                stats["text_pages"] += 1

        if vision_transcriber is not None or batch_vision_transcriber is not None:
            media = sorted(
                n
                for n in names
                if n.startswith("xl/media/") and Path(n).suffix.lower() in IMAGE_EXTENSIONS
            )[:max_embedded_images]
            items = [(zf.read(m), "", f"sheet image {i}") for i, m in enumerate(media, start=1)]
            transcribed, errors = _transcribe_media_items(
                items,
                vision_transcriber=vision_transcriber,
                batch_vision_transcriber=batch_vision_transcriber,
                context_hint=path.name,
                batch_size=vision_batch_size,
                max_image_px=max_image_px,
            )
            stats["vision_errors"].extend(errors)
            if transcribed:
                joined = clean_text("\n\n".join(f"[{lbl}]\n{txt}" for lbl, txt in transcribed))
                pages.append(
                    PageContent(page_number=len(pages) + 1, text=joined, method="vision")
                )
                stats["vision_pages"] += 1

    if stats_out is not None:
        stats_out.update(stats)
    return pages


def extract_zip_pages(
    file_path: Path,
    *,
    vision_transcriber: VisionTranscriber | None = None,
    batch_vision_transcriber: BatchVisionTranscriber | None = None,
    audio_transcriber: AudioTranscriber | None = None,
    pdf_password: str | None = None,
    scanned_text_threshold: int = 40,
    vision_dpi: int = 200,
    max_image_px: int = 1800,
    vision_batch_size: int = 2,
    max_embedded_images: int = 15,
    stats_out: dict[str, Any] | None = None,
) -> list[PageContent]:
    """Safely unpack and extract all supported files from a ZIP archive (no nested zips)."""
    stats = _empty_stats()
    pages: list[PageContent] = []
    total_uncompressed = 0

    with zipfile.ZipFile(str(file_path), "r") as zf, tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp).resolve()
        members = [m for m in zf.infolist() if not m.is_dir()]
        if len(members) > MAX_ZIP_FILES:
            raise ValueError(
                f"ZIP archive contains {len(members)} files (limit: {MAX_ZIP_FILES}). Split into smaller archives."
            )

        for info in members:
            # Zip-slip protection: reject absolute paths and '..' traversal
            member_path = Path(info.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe path detected inside ZIP archive: {info.filename}")

            ext = member_path.suffix.lower()
            if ext in ARCHIVE_EXTENSIONS or ext not in SUPPORTED_DOCUMENT_EXTENSIONS:
                continue

            total_uncompressed += info.file_size
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ValueError("ZIP archive exceeds 50 MB uncompressed safety limit.")

            dest = (tmp_root / member_path).resolve()
            if not dest.is_relative_to(tmp_root):
                raise ValueError(f"Unsafe path detected inside ZIP archive: {info.filename}")

            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(info))

            inner_stats: dict[str, Any] = {}
            try:
                inner_pages = extract_document_pages(
                    dest,
                    vision_transcriber=vision_transcriber,
                    batch_vision_transcriber=batch_vision_transcriber,
                    audio_transcriber=audio_transcriber,
                    pdf_password=pdf_password,
                    scanned_text_threshold=scanned_text_threshold,
                    vision_dpi=vision_dpi,
                    max_image_px=max_image_px,
                    vision_batch_size=vision_batch_size,
                    max_embedded_images=max_embedded_images,
                    stats_out=inner_stats,
                )
                for key in ("text_pages", "vision_pages", "hybrid_pages", "audio_pages", "skipped_scanned_pages"):
                    stats[key] += int(inner_stats.get(key, 0))
                stats["vision_errors"].extend(inner_stats.get("vision_errors", []))

                for ip in inner_pages:
                    pages.append(
                        PageContent(
                            page_number=len(pages) + 1,
                            text=f"[File: {info.filename}, p.{ip.page_number}]\n{ip.text}",
                            method=ip.method,
                        )
                    )
            except Exception as exc:
                stats["vision_errors"].append(f"{info.filename}: {exc}")

    if stats_out is not None:
        stats_out.update(stats)
    if not pages:
        err = stats["vision_errors"][0] if stats["vision_errors"] else "No supported readable files found in ZIP."
        raise ValueError(err)
    return pages


def extract_document_pages(
    file_path: Path,
    *,
    vision_transcriber: VisionTranscriber | None = None,
    batch_vision_transcriber: BatchVisionTranscriber | None = None,
    audio_transcriber: AudioTranscriber | None = None,
    pdf_password: str | None = None,
    scanned_text_threshold: int = 40,
    vision_dpi: int = 200,
    max_image_px: int = 1800,
    vision_batch_size: int = 2,
    max_embedded_images: int = 15,
    stats_out: dict[str, Any] | None = None,
) -> list[PageContent]:
    """Dispatch extraction across PDFs, Word, PPTX, XLSX, images, audio/video, ZIP, and structured data."""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_pages(
            file_path,
            vision_transcriber=vision_transcriber,
            batch_vision_transcriber=batch_vision_transcriber,
            pdf_password=pdf_password,
            scanned_text_threshold=scanned_text_threshold,
            vision_dpi=vision_dpi,
            max_image_px=max_image_px,
            vision_batch_size=vision_batch_size,
            stats_out=stats_out,
        )
    if suffix in IMAGE_EXTENSIONS:
        return extract_image_pages(
            file_path,
            vision_transcriber=vision_transcriber,
            max_image_px=max_image_px,
            stats_out=stats_out,
        )
    if suffix in AUDIO_VIDEO_EXTENSIONS:
        return extract_audio_pages(
            file_path,
            audio_transcriber=audio_transcriber,
            stats_out=stats_out,
        )
    if suffix in ARCHIVE_EXTENSIONS:
        return extract_zip_pages(
            file_path,
            vision_transcriber=vision_transcriber,
            batch_vision_transcriber=batch_vision_transcriber,
            audio_transcriber=audio_transcriber,
            pdf_password=pdf_password,
            scanned_text_threshold=scanned_text_threshold,
            vision_dpi=vision_dpi,
            max_image_px=max_image_px,
            vision_batch_size=vision_batch_size,
            max_embedded_images=max_embedded_images,
            stats_out=stats_out,
        )
    if suffix == ".docx":
        return extract_docx_pages(
            file_path,
            vision_transcriber=vision_transcriber,
            batch_vision_transcriber=batch_vision_transcriber,
            max_image_px=max_image_px,
            max_embedded_images=max_embedded_images,
            vision_batch_size=vision_batch_size,
            stats_out=stats_out,
        )
    if suffix in {".txt", ".md"}:
        pages = extract_txt_pages(file_path)
        if stats_out is not None:
            stats_out.update({**_empty_stats(), "text_pages": len(pages)})
        return pages
    if suffix in {".csv", ".tsv"}:
        pages = extract_csv_pages(file_path)
        if stats_out is not None:
            stats_out.update({**_empty_stats(), "text_pages": len(pages)})
        return pages
    if suffix == ".json":
        pages = extract_json_pages(file_path)
        if stats_out is not None:
            stats_out.update({**_empty_stats(), "text_pages": len(pages)})
        return pages
    if suffix in {".html", ".htm"}:
        pages = extract_html_pages(file_path)
        if stats_out is not None:
            stats_out.update({**_empty_stats(), "text_pages": len(pages)})
        return pages
    if suffix == ".pptx":
        return extract_pptx_pages(
            file_path,
            vision_transcriber=vision_transcriber,
            batch_vision_transcriber=batch_vision_transcriber,
            max_image_px=max_image_px,
            max_embedded_images=max_embedded_images,
            vision_batch_size=vision_batch_size,
            stats_out=stats_out,
        )
    if suffix == ".xlsx":
        return extract_xlsx_pages(
            file_path,
            vision_transcriber=vision_transcriber,
            batch_vision_transcriber=batch_vision_transcriber,
            max_image_px=max_image_px,
            max_embedded_images=max_embedded_images,
            vision_batch_size=vision_batch_size,
            stats_out=stats_out,
        )
    raise ValueError(
        f"Unsupported document format '{suffix}'. "
        f"Supported: {', '.join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))}"
    )


def extract_plain_text(
    file_path: Path,
    *,
    vision_transcriber: VisionTranscriber | None = None,
    batch_vision_transcriber: BatchVisionTranscriber | None = None,
    audio_transcriber: AudioTranscriber | None = None,
    pdf_password: str | None = None,
) -> str:
    """Return full cleaned text joined across all pages."""
    pages = extract_document_pages(
        file_path,
        vision_transcriber=vision_transcriber,
        batch_vision_transcriber=batch_vision_transcriber,
        audio_transcriber=audio_transcriber,
        pdf_password=pdf_password,
    )
    return "\n\n".join(p.text for p in pages)
