"""Study assistant utilities: interview Q gen, practice exercises, summarization, related topics."""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

from preppilot.db.sqlite_store import SQLiteStore
from preppilot.ingestion.pdf_extractor import extract_plain_text
from preppilot.llm import prompts
from preppilot.llm.groq_client import GroqLLMClient
from preppilot.retrieval.bm25_store import tokenize_technical
from preppilot.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)


def _extract_sentences(text: str, limit: int = 12) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 35]
    return parts[:limit]


def _extract_key_terms(text: str, limit: int = 8) -> list[str]:
    tokens = [t for t in tokenize_technical(text) if len(t) >= 3 and not t.isdigit()]
    common = Counter(tokens).most_common(limit)
    return [term for term, _ in common]


class StudyAssistant:
    """Generates questions, exercises, summaries, and next-topic recommendations."""

    def __init__(
        self,
        store: SQLiteStore,
        retriever: HybridRetriever,
        llm: GroqLLMClient,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.llm = llm

    def _gather_context(
        self, *, topic: str, subject: str | None = None, doc_ids: list[str] | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        resp = self.retriever.retrieve(
            topic,
            mode="hybrid_rrf_rerank",
            top_k=6,
            subject=subject,
            doc_ids=doc_ids,
        )
        context = prompts.format_context_block(resp.chunks)
        citations = [c.to_citation() for c in resp.chunks]
        return context, citations

    def generate_questions(
        self,
        *,
        topic: str,
        difficulty: str = "intermediate",
        count: int = 5,
        subject: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate beginner/intermediate/advanced technical interview questions."""
        context, citations = self._gather_context(
            topic=topic, subject=subject, doc_ids=doc_ids
        )
        if not citations:
            return {
                "topic": topic,
                "difficulty": difficulty,
                "provider": "none",
                "questions": [],
                "citations": [],
                "note": "No matching study material found. Please upload documents first.",
            }

        if self.llm.is_configured:
            try:
                parsed, resp = self.llm.generate_json(
                    prompt=prompts.build_interview_questions_prompt(
                        topic=topic,
                        difficulty=difficulty,
                        count=count,
                        context=context,
                    )
                )
                if parsed and isinstance(parsed.get("questions"), list):
                    return {
                        "topic": topic,
                        "difficulty": difficulty,
                        "provider": resp.provider,
                        "questions": parsed["questions"][:count],
                        "citations": citations,
                    }
            except Exception as exc:
                logger.warning("Groq Q generation failed; using offline generator: %s", exc)

        raw_text = "\n".join(c["text"] for c in citations)
        terms = _extract_key_terms(raw_text, limit=max(count, 8))
        templates = {
            "beginner": [
                "What is {term}, and why is it important in {topic}?",
                "Define {term} with a simple example from your notes.",
                "List the main characteristics of {term}.",
                "How does {term} differ from related concepts in {topic}?",
                "When would you use {term}?",
            ],
            "intermediate": [
                "Explain how {term} works internally and its key trade-offs in {topic}.",
                "Compare {term} with an alternative approach. When is each preferred?",
                "Walk through a practical scenario involving {term}.",
                "What common mistakes or performance pitfalls occur with {term}?",
                "How does {term} affect time/space complexity or reliability?",
            ],
            "advanced": [
                "Analyze edge cases and failure modes of {term} in production {topic} systems.",
                "How would you optimize or scale a design that relies heavily on {term}?",
                "Design a solution combining {term} and constraints discussed in your notes.",
                "What theoretical guarantees and limitations apply to {term}?",
                "Debug a subtle correctness or concurrency issue caused by misuse of {term}.",
            ],
        }
        bank = templates.get(difficulty.lower(), templates["intermediate"])
        questions: list[dict[str, Any]] = []
        for i in range(count):
            raw_term = terms[i % len(terms)]
            term = raw_term.upper() if len(raw_term) <= 4 else raw_term.title()
            q_text = bank[i % len(bank)].format(term=term, topic=topic)
            cite = citations[i % len(citations)]
            questions.append(
                {
                    "question": q_text,
                    "difficulty": difficulty,
                    "topic": topic,
                    "expected_key_points": [
                        f"Reference the role of {term} from {cite['filename']} (p.{cite['page_number']})",
                        "Give a concise concrete example",
                        "Mention trade-offs or limitations",
                    ],
                    "follow_up": f"What happens if {term} fails or faces high load?",
                }
            )
        return {
            "topic": topic,
            "difficulty": difficulty,
            "provider": "offline_template",
            "questions": questions,
            "citations": citations,
        }

    def generate_exercises(
        self,
        *,
        topic: str,
        difficulty: str = "intermediate",
        count: int = 3,
        subject: str | None = None,
    ) -> dict[str, Any]:
        """Generate topic-wise practice exercises grounded in uploaded materials."""
        context, citations = self._gather_context(topic=topic, subject=subject)
        if not citations:
            return {
                "topic": topic,
                "difficulty": difficulty,
                "provider": "none",
                "exercises": [],
                "citations": [],
            }

        if self.llm.is_configured:
            try:
                parsed, resp = self.llm.generate_json(
                    prompt=prompts.build_practice_exercises_prompt(
                        topic=topic,
                        difficulty=difficulty,
                        count=count,
                        context=context,
                    )
                )
                if parsed and isinstance(parsed.get("exercises"), list):
                    return {
                        "topic": topic,
                        "difficulty": difficulty,
                        "provider": resp.provider,
                        "exercises": parsed["exercises"][:count],
                        "citations": citations,
                    }
            except Exception as exc:
                logger.warning("Groq exercises failed; using offline generator: %s", exc)

        raw_text = "\n".join(c["text"] for c in citations)
        terms = _extract_key_terms(raw_text, limit=max(count + 2, 5))
        types = ["conceptual", "scenario", "coding"]
        exercises = []
        for i in range(count):
            term = terms[i % len(terms)]
            ex_type = types[i % len(types)]
            cite = citations[i % len(citations)]
            sents = _extract_sentences(cite["text"], limit=2)
            exercises.append(
                {
                    "title": f"{topic} Practice #{i + 1}: {term.title()}",
                    "type": ex_type,
                    "prompt": (
                        f"Using the concepts in your {topic} notes, explain or implement how "
                        f"'{term}' solves a real interview problem at {difficulty} level. "
                        f"Reference the key rules discussed in {cite['filename']}."
                    ),
                    "hints": [
                        f"Review page {cite['page_number']} of {cite['filename']}",
                        "State time/space complexity or correctness invariants explicitly",
                    ],
                    "solution_outline": sents[0] if sents else cite["snippet"],
                }
            )
        return {
            "topic": topic,
            "difficulty": difficulty,
            "provider": "offline_template",
            "exercises": exercises,
            "citations": citations,
        }

    def summarize_document(self, doc_id: str) -> dict[str, Any]:
        """Summarize an uploaded technical study document."""
        doc = self.store.get_document(doc_id)
        if not doc:
            raise KeyError(f"Document not found: {doc_id}")

        chunks = self.store.get_all_chunks(doc_ids=[doc_id])
        if chunks:
            # Prefer stored chunks so vision-transcribed PDFs/images are summarized without re-OCR.
            full_text = "\n\n".join(c["text"] for c in chunks)
        else:
            path = Path(doc["file_path"])
            full_text = extract_plain_text(path) if path.exists() else ""

        if self.llm.is_configured:
            try:
                if len(full_text) <= 12000:
                    resp = self.llm.generate(
                        prompt=prompts.build_summary_prompt(
                            filename=doc["filename"],
                            subject=doc["subject"],
                            text=full_text,
                        ),
                        max_tokens=2500,
                    )
                    summary_text = resp.text
                    provider = resp.provider
                else:
                    # Map-reduce summarization covers long 30-100+ page documents end-to-end.
                    section_size = 10000
                    sections = [
                        full_text[i : i + section_size]
                        for i in range(0, len(full_text), section_size)
                    ][:12]
                    partials: list[str] = []
                    for idx, sec in enumerate(sections, start=1):
                        sec_resp = self.llm.generate(
                            prompt=(
                                f"Summarize section {idx}/{len(sections)} of '{doc['filename']}' "
                                f"(Subject: {doc['subject']}) concisely, preserving key definitions, "
                                f"formulas, algorithms, and interview takeaways. Stay faithful only to the text.\n\n"
                                f"{sec}"
                            ),
                            max_tokens=900,
                        )
                        partials.append(f"Section {idx}:\n{sec_resp.text}")
                    merged_notes = "\n\n".join(partials)
                    final_resp = self.llm.generate(
                        prompt=prompts.build_summary_prompt(
                            filename=doc["filename"],
                            subject=doc["subject"],
                            text=merged_notes,
                        ),
                        max_tokens=2800,
                    )
                    summary_text = final_resp.text
                    provider = f"{final_resp.provider}_map_reduce"

                return {
                    "doc_id": doc_id,
                    "filename": doc["filename"],
                    "subject": doc["subject"],
                    "page_count": doc["page_count"],
                    "provider": provider,
                    "summary": summary_text,
                }
            except Exception as exc:
                logger.warning("Groq summary failed; using extractive summary: %s", exc)

        sents = _extract_sentences(full_text, limit=8)
        terms = _extract_key_terms(full_text, limit=8)
        bullets = "\n".join(f"- {s}" for s in sents) if sents else "- Document text is concise."
        summary = (
            "**Offline Extractive Summary** *(Configure `GROQ_API_KEY` for rich LLM summaries.)*\n\n"
            f"### Executive Highlights ({doc['filename']} — {doc['subject']})\n"
            f"{bullets}\n\n"
            "### Key Technical Terms\n"
            + ", ".join(f"`{t}`" for t in terms)
        )
        return {
            "doc_id": doc_id,
            "filename": doc["filename"],
            "subject": doc["subject"],
            "page_count": doc["page_count"],
            "provider": "offline_extractive",
            "summary": summary,
        }

    def suggest_related_topics(
        self, *, topic: str, subject: str | None = None
    ) -> dict[str, Any]:
        """Recommend next related topics to study."""
        context, _ = self._gather_context(topic=topic, subject=subject)
        if self.llm.is_configured and context:
            try:
                parsed, resp = self.llm.generate_json(
                    prompt=prompts.build_related_topics_prompt(
                        topic=topic, context=context
                    )
                )
                if parsed and isinstance(parsed.get("related_topics"), list):
                    return {
                        "topic": topic,
                        "provider": resp.provider,
                        "related_topics": parsed["related_topics"][:6],
                    }
            except Exception as exc:
                logger.warning("Groq related topics failed; using curriculum map: %s", exc)

        curriculum_map: dict[str, list[tuple[str, str]]] = {
            "DBMS": [
                ("Normalization (1NF–BCNF)", "Eliminates redundancy and update anomalies."),
                ("Transactions & ACID Properties", "Core for concurrency and crash recovery interviews."),
                ("Indexing & B+ Trees", "Explains query latency optimization in relational DBs."),
                ("Isolation Levels & Locking", "Prevents dirty, non-repeatable, and phantom reads."),
                ("Query Optimization & Execution Plans", "Connects SQL writing with physical storage performance."),
            ],
            "OS": [
                ("Processes vs Threads", "Fundamental interview distinction in concurrency."),
                ("CPU Scheduling Algorithms", "FCFS, SJF, Round Robin, and MLFQ trade-offs."),
                ("Deadlocks & Banker's Algorithm", "Prevention, avoidance, detection, and recovery."),
                ("Virtual Memory & Paging", "Page faults, TLB, thrashing, and LRU replacement."),
                ("Synchronization Primitives", "Mutexes, semaphores, monitors, and race conditions."),
            ],
            "CN": [
                ("OSI vs TCP/IP Model", "Layer responsibilities and encapsulation."),
                ("TCP 3-Way Handshake & Flow Control", "Reliable transport and congestion control."),
                ("HTTP/HTTPS & TLS Handshake", "Core for backend and web system interviews."),
                ("DNS Resolution Pipeline", "Recursive vs iterative lookup and caching."),
                ("Subnetting & CIDR", "IP addressing and routing fundamentals."),
            ],
            "DSA": [
                ("Arrays, Hashing & Two Pointers", "Most frequent campus placement coding patterns."),
                ("Trees, BST & Heaps", "Hierarchical traversals and priority queue problems."),
                ("Graph Traversal (BFS/DFS/Dijkstra)", "Shortest path and connectivity interviews."),
                ("Dynamic Programming", "Memoization vs tabulation for optimal substructure."),
                ("Time & Space Complexity Analysis", "Big-O trade-offs and recurrence relations."),
            ],
            "Java": [
                ("OOP Principles & Polymorphism", "Encapsulation, abstraction, inheritance, overloading/overriding."),
                ("Java Collections Framework", "HashMap internals, ArrayList vs LinkedList, ConcurrentHashMap."),
                ("JVM Memory & Garbage Collection", "Heap, stack, metaspace, G1GC fundamentals."),
                ("Multithreading & ExecutorService", "synchronized, volatile, locks, and thread pools."),
                ("Streams & Lambda Expressions", "Modern functional Java patterns."),
            ],
            "Python": [
                ("Mutability, References & Shallow/Deep Copy", "Classic Python gotcha in interviews."),
                ("GIL & Concurrency (threading/asyncio/multiprocessing)", "Choosing the right parallelism model."),
                ("Generators, Iterators & Decorators", "Memory-efficient and idiomatic Python."),
                ("Data Structures & Complexity", "dict/set hashing, list resizing, deque."),
                ("Memory Management & GC", "Reference counting and cyclic garbage collection."),
            ],
            "SQL": [
                ("JOIN Types & Execution Order", "INNER, LEFT, RIGHT, FULL, and self joins."),
                ("Window Functions (RANK, ROW_NUMBER, LAG)", "Essential for analytical SQL interviews."),
                ("GROUP BY, HAVING & Subqueries", "Filtering before vs after aggregation."),
                ("CTEs & Recursive Queries", "Readable modular SQL expressions."),
                ("Indexing & SARGable Queries", "Avoiding full table scans."),
            ],
        }
        key = subject if subject in curriculum_map else None
        if key is None:
            lower_topic = topic.lower()
            for subj in curriculum_map:
                if subj.lower() in lower_topic:
                    key = subj
                    break
        entries = curriculum_map.get(key or "DSA", curriculum_map["DSA"])
        related = [
            {
                "topic": name,
                "why_it_matters": reason,
                "suggested_prompt": f"Explain {name} with an interview example and trade-offs.",
            }
            for name, reason in entries
        ]
        return {
            "topic": topic,
            "provider": "offline_curriculum",
            "related_topics": related,
        }
