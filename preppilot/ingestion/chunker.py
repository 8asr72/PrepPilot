"""Fixed-size and recursive text chunking with overlap and rich metadata."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from preppilot.ingestion.pdf_extractor import PageContent

ChunkingStrategy = Literal["fixed", "recursive"]


@dataclass(slots=True)
class Chunk:
    """A single document segment prepared for embedding and indexing."""

    chunk_id: str
    doc_id: str
    filename: str
    subject: str
    page_number: int
    chunk_index: int
    strategy: ChunkingStrategy
    text: str
    char_count: int
    token_estimate: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "subject": self.subject,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "strategy": self.strategy,
            "text": self.text,
            "char_count": self.char_count,
            "token_estimate": self.token_estimate,
            "metadata": self.metadata,
        }


def _estimate_tokens(text: str) -> int:
    # Reasonable rule-of-thumb approximation (~4 chars/token)
    return max(1, math.ceil(len(text) / 4))


def fixed_size_chunk(
    text: str, *, chunk_size: int = 700, chunk_overlap: int = 120
) -> list[str]:
    """Split text into overlapping fixed-size character windows.

    Avoids cutting inside a word when a whitespace boundary is nearby so chunks
    stay readable while maintaining strict window size bounds.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = chunk_size - chunk_overlap
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer snapping backward to whitespace inside the last 15% of window
            snap_floor = start + int(chunk_size * 0.85)
            space_idx = cleaned.rfind(" ", snap_floor, end)
            if space_idx > start:
                end = space_idx
        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(segment)
        if end >= length:
            break
        start = max(start + 1, end - chunk_overlap)
        # Snap start forward to a word boundary if mid-word
        if start > 0 and start < length and not cleaned[start - 1].isspace():
            next_space = cleaned.find(" ", start, min(length, start + 30))
            if next_space != -1:
                start = next_space + 1

    return chunks


def _recursive_split(text: str, separators: list[str], chunk_size: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    if len(parts) == 1:
        if remaining_seps:
            return _recursive_split(text, remaining_seps, chunk_size)
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    pieces: list[str] = []
    for idx, part in enumerate(parts):
        piece = part if idx == len(parts) - 1 else part + sep
        if len(piece) <= chunk_size:
            if piece.strip():
                pieces.append(piece)
        elif remaining_seps:
            pieces.extend(_recursive_split(piece, remaining_seps, chunk_size))
        else:
            pieces.extend(
                piece[i : i + chunk_size] for i in range(0, len(piece), chunk_size)
            )
    return pieces


def recursive_chunk(
    text: str,
    *,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    separators: list[str] | None = None,
) -> list[str]:
    """Split text recursively along paragraph, line, sentence, and word boundaries.

    Preserves semantic locality and applies sliding character overlap across
    neighboring chunks so context spanning boundaries is never lost.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    seps = separators or ["\n\n", "\n", ". ", "; ", " ", ""]
    atomic_pieces = _recursive_split(cleaned, seps, chunk_size)

    chunks: list[str] = []
    current = ""

    for piece in atomic_pieces:
        candidate = (current + piece) if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current.strip():
            chunks.append(current.strip())
            if chunk_overlap > 0:
                tail = current[-chunk_overlap:]
                # Try starting overlap at a clean word boundary
                first_space = tail.find(" ")
                if 0 < first_space < len(tail) - 10:
                    tail = tail[first_space + 1 :]
                # Keep overlap without exceeding chunk_size: trim tail instead of dropping it
                combined = (tail + piece).lstrip()
                max_budget = chunk_size if len(current) >= 400 else int(chunk_size * 1.15)
                if len(combined) > max_budget:
                    allowed_tail = max(0, max_budget - len(piece) - 1)
                    if allowed_tail >= 40:
                        short_tail = current[-allowed_tail:]
                        sp = short_tail.find(" ")
                        if 0 < sp < len(short_tail) - 10:
                            short_tail = short_tail[sp + 1 :]
                        current = (short_tail + " " + piece).lstrip()
                    else:
                        current = piece
                else:
                    current = combined
            else:
                current = piece
        else:
            chunks.append(piece.strip())
            current = ""

    if current.strip():
        chunks.append(current.strip())

    # Final safety pass: ensure no chunk exceeds chunk_size drastically
    final: list[str] = []
    for ch in chunks:
        if len(ch) <= int(chunk_size * 1.15):
            final.append(ch)
        else:
            final.extend(
                fixed_size_chunk(ch, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            )
    return [c for c in final if c.strip()]


def chunk_pages(
    pages: list[PageContent],
    *,
    doc_id: str,
    filename: str,
    subject: str,
    strategy: ChunkingStrategy = "recursive",
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    """Convert extracted pages into metadata-enriched Chunk objects."""
    if strategy not in ("fixed", "recursive"):
        raise ValueError(f"Unsupported chunking strategy: {strategy}")

    splitter = fixed_size_chunk if strategy == "fixed" else recursive_chunk
    all_chunks: list[Chunk] = []
    chunk_index = 0

    for page in pages:
        segments = splitter(
            page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for seg_idx, segment in enumerate(segments):
            chunk_id = f"{doc_id}_p{page.page_number}_c{chunk_index}"
            all_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    filename=filename,
                    subject=subject,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    strategy=strategy,
                    text=segment,
                    char_count=len(segment),
                    token_estimate=_estimate_tokens(segment),
                    metadata={
                        "doc_id": doc_id,
                        "filename": filename,
                        "subject": subject,
                        "page_number": page.page_number,
                        "page_segment_index": seg_idx,
                        "strategy": strategy,
                        "chunk_size": chunk_size,
                        "chunk_overlap": chunk_overlap,
                    },
                )
            )
            chunk_index += 1

    return all_chunks
