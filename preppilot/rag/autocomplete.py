"""Prefix Trie autocomplete engine with popularity ranking, LRU cache, and optional LLM fallback."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Any

from preppilot.db.sqlite_store import SQLiteStore
from preppilot.llm.groq_client import GroqLLMClient
from preppilot.retrieval.bm25_store import tokenize_technical

logger = logging.getLogger(__name__)

# Starter technical and study queries so predictions are useful from first launch.
SEED_QUERIES: tuple[str, ...] = (
    "explain python libraries",
    "explain python frameworks",
    "explain python generators and iterators",
    "explain python gil and concurrency",
    "explain python memory management",
    "explain acid in dbms",
    "explain normalization in dbms",
    "explain bcnf vs 3nf",
    "explain b+ tree indexing in dbms",
    "explain isolation levels in dbms",
    "explain processes vs threads in os",
    "explain deadlock and coffman conditions",
    "explain virtual memory and paging",
    "explain cpu scheduling algorithms",
    "explain mutex vs semaphore",
    "explain tcp three-way handshake",
    "explain tcp vs udp",
    "explain dns resolution pipeline",
    "explain https and tls handshake",
    "explain osi model layers",
    "explain hash table collision handling",
    "explain bfs vs dfs",
    "explain dijkstra algorithm",
    "explain dynamic programming memoization vs tabulation",
    "explain time and space complexity",
    "explain java hashmap internals",
    "explain java oops principles",
    "explain jvm memory and garbage collection",
    "explain method overloading vs overriding",
    "explain sql joins with examples",
    "explain sql window functions",
    "explain where vs having in sql",
    "explain cte vs subquery in sql",
    "compare arrays and linked lists",
    "compare shallow copy and deep copy in python",
    "compare rank dense_rank and row_number",
    "what is acid in dbms",
    "what is deadlock in os",
    "what is gil in python",
    "what is tlb and page fault",
)

_NORM_SPACE_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _NORM_SPACE_RE.sub(" ", text.strip().lower())


@dataclass(slots=True)
class TrieEntry:
    text: str
    source: str  # "history" | "document" | "seed" | "llm"
    count: int = 1
    last_used_ts: float = 0.0


@dataclass(slots=True)
class _TrieNode:
    children: dict[str, _TrieNode] = field(default_factory=dict)
    entry: TrieEntry | None = None


class PrefixTrie:
    """Character-level Prefix Trie supporting O(L) prefix lookup and popularity scoring."""

    SOURCE_PRIORITY = {
        "history": 3.0,
        "document": 2.0,
        "llm": 1.5,
        "seed": 1.0,
    }

    def __init__(self) -> None:
        self._root = _TrieNode()
        self._entries: dict[str, TrieEntry] = {}

    def insert(
        self,
        text: str,
        *,
        source: str = "seed",
        count: int = 1,
        last_used_ts: float | None = None,
    ) -> None:
        cleaned = _NORM_SPACE_RE.sub(" ", text.strip())
        key = _normalize(cleaned)
        if len(key) < 2:
            return
        ts = last_used_ts if last_used_ts is not None else time.time()

        existing = self._entries.get(key)
        if existing is not None:
            # Upgrade source priority (e.g., seed -> history) and accumulate popularity.
            if self.SOURCE_PRIORITY.get(source, 0.0) >= self.SOURCE_PRIORITY.get(existing.source, 0.0):
                existing.source = source
                existing.text = cleaned
            existing.count = max(existing.count, count) if source != "history" else max(existing.count + 1, count)
            existing.last_used_ts = max(existing.last_used_ts, ts)
            return

        node = self._root
        for ch in key:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
            node = nxt

        entry = TrieEntry(text=cleaned, source=source, count=max(1, count), last_used_ts=ts)
        node.entry = entry
        self._entries[key] = entry

    @staticmethod
    def _rank_key(entry: TrieEntry) -> tuple[float, float, int]:
        # Higher count and fresher timestamps sort first within each bucket.
        return (float(entry.count), entry.last_used_ts, -len(entry.text))

    def _collect(self, node: _TrieNode, out: list[TrieEntry]) -> None:
        if node.entry is not None:
            out.append(node.entry)
        for child in node.children.values():
            self._collect(child, out)

    def prefix_search(
        self,
        prefix: str,
        *,
        source_filter: str | None = None,
        limit: int = 10,
    ) -> list[TrieEntry]:
        key = _normalize(prefix)
        if not key:
            return []
        node = self._root
        for ch in key:
            nxt = node.children.get(ch)
            if nxt is None:
                return []
            node = nxt

        matches: list[TrieEntry] = []
        self._collect(node, matches)
        if source_filter == "history":
            matches = [m for m in matches if m.source == "history"]
        elif source_filter == "non_history":
            matches = [m for m in matches if m.source != "history"]
        matches.sort(key=self._rank_key, reverse=True)
        return matches[:limit]

    def substring_search(
        self,
        query: str,
        *,
        source_filter: str | None = None,
        limit: int = 10,
    ) -> list[TrieEntry]:
        key = _normalize(query)
        if not key:
            return []
        tokens = [t for t in key.split() if len(t) >= 2]
        matches: list[TrieEntry] = []
        for norm_key, entry in self._entries.items():
            if source_filter == "history" and entry.source != "history":
                continue
            if source_filter == "non_history" and entry.source == "history":
                continue
            if key in norm_key or (tokens and all(tok in norm_key for tok in tokens)):
                matches.append(entry)
        matches.sort(key=self._rank_key, reverse=True)
        return matches[:limit]

    @property
    def size(self) -> int:
        return len(self._entries)


def _extract_doc_phrases(chunks: list[dict[str, Any]], max_phrases: int = 120) -> list[str]:
    """Mine concise study phrases from uploaded document chunks for the Trie."""
    bigrams: Counter[str] = Counter()
    for ch in chunks:
        tokens = [
            t
            for t in tokenize_technical(ch.get("text", ""))
            if len(t) >= 3 and not t.isdigit()
        ]
        for i in range(len(tokens) - 1):
            a, b = tokens[i], tokens[i + 1]
            if a == b:
                continue
            bigrams[f"{a} {b}"] += 1

    phrases: list[str] = []
    for phrase, freq in bigrams.most_common(max_phrases):
        if freq >= 1:
            phrases.append(f"explain {phrase}")
    return phrases


def _parse_iso_ts(raw: str | None) -> float:
    if not raw:
        return 0.0
    try:
        from datetime import datetime

        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


class AutocompleteEngine:
    """Combines Prefix Trie, popularity/recency scoring, LRU cache, and optional small LLM fallback."""

    def __init__(
        self,
        store: SQLiteStore,
        llm: GroqLLMClient | None = None,
        *,
        cache_size: int = 256,
    ) -> None:
        self.store = store
        self.llm = llm
        self.cache_size = max(16, cache_size)
        self._lock = threading.RLock()
        self._trie = PrefixTrie()
        self._cache: OrderedDict[tuple[str, int, bool], list[dict[str, str]]] = OrderedDict()
        self.rebuild()

    def rebuild(self) -> None:
        """Populate the Trie from starter phrases, uploaded PDF chunks, and chat history."""
        with self._lock:
            trie = PrefixTrie()
            for phrase in SEED_QUERIES:
                trie.insert(phrase, source="seed", count=1, last_used_ts=0.0)

            chunks = self.store.get_all_chunks()
            for phrase in _extract_doc_phrases(chunks):
                trie.insert(phrase, source="document", count=2, last_used_ts=0.0)

            # Historical user messages from chat_messages
            for row in self.store.list_user_queries(limit=500):
                trie.insert(
                    row["content"],
                    source="history",
                    count=1,
                    last_used_ts=_parse_iso_ts(row.get("created_at")),
                )

            # Explicit popularity counts override/boost history counts
            for stat in self.store.list_search_stats(limit=500):
                trie.insert(
                    stat["display_text"],
                    source="history",
                    count=int(stat["count"]),
                    last_used_ts=_parse_iso_ts(stat.get("last_used_at")),
                )

            self._trie = trie
            self._cache.clear()

    def record_query(self, text: str) -> None:
        """Persist a submitted query, update popularity count, and refresh the Trie."""
        cleaned = _NORM_SPACE_RE.sub(" ", text.strip())
        if len(cleaned) < 2:
            return
        self.store.record_search(cleaned)
        with self._lock:
            self._trie.insert(cleaned, source="history", count=1, last_used_ts=time.time())
            self._cache.clear()

    def index_chunks(self, chunks: list[dict[str, Any]]) -> None:
        """Add mined phrases from newly uploaded document chunks to the Trie."""
        if not chunks:
            return
        with self._lock:
            for phrase in _extract_doc_phrases(chunks, max_phrases=40):
                self._trie.insert(phrase, source="document", count=2, last_used_ts=time.time())
            self._cache.clear()

    def _llm_complete(self, prefix: str, needed: int) -> list[str]:
        if not self.llm or not self.llm.is_configured or needed <= 0:
            return []
        try:
            prompt = (
                f"Suggest exactly {needed} concise technical study search queries that continue "
                f"or complete the partial query below. Return ONLY valid JSON:\n"
                f'{{"suggestions": ["...", "..."]}}\n\n'
                f"Partial query: {prefix}"
            )
            parsed, _ = self.llm.generate_json(
                prompt=prompt,
                system_prompt="Return short, realistic search autocomplete phrases as strict JSON.",
                temperature=0.2,
                max_tokens=80,
            )
            if not parsed or not isinstance(parsed.get("suggestions"), list):
                return []
            return [str(s).strip() for s in parsed["suggestions"] if str(s).strip()][:needed]
        except Exception as exc:
            logger.debug("LLM autocomplete fallback skipped: %s", exc)
            return []

    def _template_extensions(self, prefix: str, needed: int) -> list[str]:
        cleaned = _NORM_SPACE_RE.sub(" ", prefix.strip())
        lower = cleaned.lower()
        if needed <= 0:
            return []
        if lower.startswith("explain ") or lower.startswith("what is ") or lower.startswith("compare "):
            suffixes = ("key concepts", "with examples", "interview questions", "advantages and trade-offs")
        else:
            suffixes = ("explained", "interview questions", "with examples", "key concepts")
        return [f"{cleaned} {suf}" for suf in suffixes[:needed]]

    def suggest(
        self,
        query: str,
        *,
        limit: int = 3,
        use_llm_fallback: bool = False,
    ) -> list[dict[str, str]]:
        """Return up to `limit` suggestions: Row 1 prefers history, remaining are predictions."""
        cleaned = _NORM_SPACE_RE.sub(" ", query.strip())
        norm = _normalize(cleaned)
        if len(norm) < 2:
            return []

        limit = max(1, min(6, int(limit)))
        cache_key = (norm, limit, bool(use_llm_fallback))

        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return list(cached)

            results: list[dict[str, str]] = []
            seen: set[str] = {norm}

            # Row 1: best matching previous history query (prefix first, then substring fallback).
            hist_hits = self._trie.prefix_search(norm, source_filter="history", limit=5)
            if not hist_hits:
                hist_hits = self._trie.substring_search(norm, source_filter="history", limit=5)
            for item in hist_hits:
                item_norm = _normalize(item.text)
                if item_norm not in seen:
                    results.append(
                        {
                            "text": item.text,
                            "source": "history",
                            "label": "History",
                        }
                    )
                    seen.add(item_norm)
                    break

            # Remaining rows: Trie predictions from documents, LLM cache, and seeds.
            pred_needed = limit - len(results)
            if pred_needed > 0:
                preds = self._trie.prefix_search(norm, source_filter="non_history", limit=10)
                if len(preds) < pred_needed:
                    extra = self._trie.substring_search(norm, source_filter="non_history", limit=10)
                    preds = preds + extra
                for item in preds:
                    item_norm = _normalize(item.text)
                    if item_norm not in seen:
                        results.append(
                            {
                                "text": item.text,
                                "source": item.source,
                                "label": "Suggested",
                            }
                        )
                        seen.add(item_norm)
                        if len(results) >= limit:
                            break

        # Optional small-LLM fallback for rare/unseen prefixes (outside lock).
        if len(results) < limit and use_llm_fallback:
            for text in self._llm_complete(cleaned, limit - len(results)):
                item_norm = _normalize(text)
                if item_norm not in seen:
                    results.append({"text": text, "source": "llm", "label": "Suggested"})
                    seen.add(item_norm)
                    with self._lock:
                        self._trie.insert(text, source="llm", count=1, last_used_ts=time.time())

        # Deterministic template fallback so rows remain helpful even on brand-new topics.
        if len(results) < limit:
            for text in self._template_extensions(cleaned, limit - len(results)):
                item_norm = _normalize(text)
                if item_norm not in seen:
                    results.append({"text": text, "source": "prediction", "label": "Suggested"})
                    seen.add(item_norm)
                    if len(results) >= limit:
                        break

        final = results[:limit]
        with self._lock:
            self._cache[cache_key] = list(final)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return final

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "trie_entries": self._trie.size,
                "cache_entries": len(self._cache),
            }
