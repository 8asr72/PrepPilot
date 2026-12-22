"""BM25 keyword retrieval index with technical CS/interview tokenization."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

# Keep CS symbols like c++, b+, tcp/ip, o(nlogn), acid, 3nf, sql intact
_TECH_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[+#/._-][a-zA-Z0-9+#]*)*")
_STOPWORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to",
        "in", "on", "for", "with", "by", "as", "at", "from", "that", "this",
        "it", "be", "can", "will", "into", "their", "they", "them", "we", "you",
        "about", "what", "which", "who", "how", "when", "where", "why", "does",
        "do", "did", "has", "have", "had", "been", "being", "also", "very",
    }
)


def tokenize_technical(text: str) -> list[str]:
    """Tokenize technical prose while preserving abbreviations and operators."""
    tokens: list[str] = []
    for raw in _TECH_TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip("._-")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        tokens.append(cleaned)
        # Also emit split parts for slash/underscore compounds like tcp/ip or primary_key
        if "/" in cleaned or "_" in cleaned:
            for part in re.split(r"[/_]+", cleaned):
                if part and part not in _STOPWORDS and part != cleaned:
                    tokens.append(part)
    return tokens


class BM25Store:
    """Keyword-based sparse retrieval index powered by BM25Okapi."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = self.index_dir / "bm25_chunks.json"
        self._lock = threading.RLock()
        self._chunks: list[dict[str, Any]] = []
        self._tokenized: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._chunks)

    def _fit(self) -> None:
        if self._tokenized:
            self._bm25 = BM25Okapi(self._tokenized)
        else:
            self._bm25 = None

    def load(self) -> bool:
        with self._lock:
            if not self.store_path.exists():
                return False
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                self._chunks = data.get("chunks", [])
                self._tokenized = [
                    tokenize_technical(c["text"]) or ["_empty_"] for c in self._chunks
                ]
                self._fit()
                return True
            except Exception:
                return False

    def save(self) -> None:
        with self._lock:
            self.store_path.write_text(
                json.dumps({"chunks": self._chunks}), encoding="utf-8"
            )

    def add(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return
        with self._lock:
            self._chunks.extend(chunks)
            self._tokenized.extend(
                tokenize_technical(c["text"]) or ["_empty_"] for c in chunks
            )
            self._fit()
            self.save()

    def rebuild(self, chunks: list[dict[str, Any]]) -> None:
        with self._lock:
            self._chunks = list(chunks)
            self._tokenized = [
                tokenize_technical(c["text"]) or ["_empty_"] for c in self._chunks
            ]
            self._fit()
            self.save()

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        subject: str | None = None,
        doc_ids: set[str] | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """Score corpus chunks with BM25Okapi and return top-k matching chunks."""
        with self._lock:
            if not self._bm25 or not self._chunks:
                return []
            q_tokens = tokenize_technical(query)
            if not q_tokens:
                return []
            scores = self._bm25.get_scores(q_tokens)

            ranked_indices = sorted(
                range(len(scores)), key=lambda i: float(scores[i]), reverse=True
            )
            results: list[tuple[dict[str, Any], float]] = []
            for idx in ranked_indices:
                score = float(scores[idx])
                if score <= 0.0:
                    break
                chunk = self._chunks[idx]
                if subject and subject.lower() != "all" and chunk["subject"] != subject:
                    continue
                if doc_ids and chunk["doc_id"] not in doc_ids:
                    continue
                results.append((chunk, score))
                if len(results) >= top_k:
                    break
            return results
