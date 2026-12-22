"""Interactive mock interview engine with rubric evaluation and progress tracking."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any

from preppilot.db.sqlite_store import SQLiteStore
from preppilot.llm import prompts
from preppilot.llm.groq_client import GroqLLMClient
from preppilot.rag.study_assistant import StudyAssistant
from preppilot.retrieval.bm25_store import tokenize_technical
from preppilot.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

# Curated fallback questions when no notes exist yet for a selected subject
DEFAULT_SUBJECT_QUESTIONS: dict[str, list[tuple[str, str, str]]] = {
    "DBMS": [
        ("What are the ACID properties of a database transaction, and why is each important?", "Transactions & ACID", "A transaction must guarantee Atomicity (all or nothing), Consistency (valid state transitions), Isolation (concurrent execution appears serial), and Durability (committed changes survive crashes)."),
        ("Explain normalization up to BCNF and describe an anomaly prevented by 3NF.", "Normalization", "Normalization reduces redundancy and insertion, update, and deletion anomalies. 2NF removes partial dependencies, 3NF removes transitive dependencies on non-prime attributes, BCNF requires every determinant to be a superkey."),
        ("How does a B+ Tree index improve query performance compared to a full table scan?", "Indexing", "A B+ Tree keeps balanced height O(log n), stores data pointers only in linked leaf nodes enabling fast range scans, and minimizes disk I/O with high fan-out."),
        ("Compare dirty read, non-repeatable read, and phantom read with SQL isolation levels.", "Isolation Levels", "Dirty read reads uncommitted data (prevented by Read Committed). Non-repeatable read sees changed row on re-read (Repeatable Read). Phantom read sees new/deleted rows matching a range (Serializable or MVCC gap locking)."),
    ],
    "OS": [
        ("Explain the difference between a process and a thread, including memory sharing.", "Processes vs Threads", "A process has its own isolated virtual address space and PCB, whereas threads within a process share code, data, and heap segments while keeping separate stacks and registers."),
        ("What are the four Coffman conditions required for a deadlock?", "Deadlocks", "Mutual exclusion, hold and wait, no preemption, and circular wait. Breaking any one condition prevents deadlocks."),
        ("How does virtual memory paging work, and what happens on a page fault?", "Virtual Memory", "Virtual addresses split into page number and offset translated via page tables and TLB. On a page fault, the OS traps, loads the missing page from disk into a free or evicted frame, updates the table, and retries the instruction."),
        ("Compare a mutex and a counting semaphore.", "Synchronization", "A mutex provides binary ownership locking so only the owning thread unlocks it; a semaphore uses an integer counter supporting signaling across threads and limiting access to N resources."),
    ],
    "CN": [
        ("Walk through the TCP three-way handshake and explain why three steps are needed.", "TCP Handshake", "SYN, SYN-ACK, ACK synchronize sequence numbers in both directions and confirm bidirectional reachability before data transfer."),
        ("Compare TCP and UDP in terms of reliability, overhead, and typical use cases.", "Transport Layer", "TCP is connection-oriented, reliable, ordered with flow and congestion control (HTTP, SSH). UDP is connectionless, lightweight, and unordered (DNS, streaming, gaming)."),
        ("What happens step by step when you type a URL into a browser?", "Web & DNS", "Browser checks cache, resolves DNS, opens TCP connection, performs TLS handshake for HTTPS, sends HTTP request, receives response, and renders DOM/CSS/JS."),
        ("Explain the OSI model layers and map HTTP, TCP, IP, and Ethernet.", "OSI Model", "7 Application (HTTP), 6 Presentation, 5 Session, 4 Transport (TCP), 3 Network (IP), 2 Data Link (Ethernet), 1 Physical."),
    ],
    "DSA": [
        ("Compare arrays and linked lists for random access, insertion, and cache locality.", "Linear Structures", "Arrays offer O(1) random access and great CPU cache locality but O(n) middle insertion. Linked lists allow O(1) insertion given a node pointer but O(n) lookup and poorer cache locality."),
        ("Explain how hash tables handle collisions and their average vs worst-case complexity.", "Hashing", "Collisions are resolved with chaining or open addressing (linear/quadratic probing). Average lookup/insert is O(1) under low load factor; worst case degrades to O(n)."),
        ("When should you choose BFS over DFS on a graph?", "Graphs", "BFS uses a queue and finds shortest paths in unweighted graphs. DFS uses a stack/recursion and suits cycle detection, topological sorting, and exhaustive backtracking."),
        ("What is the difference between memoization and tabulation in dynamic programming?", "Dynamic Programming", "Both exploit optimal substructure and overlapping subproblems. Memoization is top-down recursion with caching; tabulation is bottom-up iterative table filling avoiding recursion stack overhead."),
    ],
    "Java": [
        ("How does HashMap work internally in Java 8+, including collision handling?", "Collections", "HashMap hashes keys into buckets using hashCode() and equals(). Collisions use linked lists converting to balanced red-black trees when a bucket exceeds threshold 8 and capacity is at least 64."),
        ("Explain the difference between ==, equals(), and the hashCode() contract.", "Core Java", "== compares references for objects or values for primitives. equals() defines logical equality. Equal objects must return the same hashCode()."),
        ("Compare method overloading and method overriding in Java.", "OOP", "Overloading is compile-time polymorphism with same name and different parameter lists. Overriding is runtime polymorphism via dynamic dispatch in subclasses with identical signature."),
        ("Describe JVM memory areas: Stack, Heap, and Metaspace.", "JVM Internals", "Each thread has a stack for frames and local primitives/references. Heap stores object instances managed by GC. Metaspace stores class metadata in native memory."),
    ],
    "Python": [
        ("Explain mutable vs immutable objects in Python and the default mutable argument pitfall.", "Core Python", "int, str, tuple are immutable; list, dict, set are mutable. Default arguments are evaluated once at function definition time, so mutating a default list persists across calls."),
        ("What is the Global Interpreter Lock (GIL), and how do you achieve parallelism in Python?", "Concurrency", "The GIL in CPython allows only one thread to execute Python bytecode at a time. Use asyncio for I/O-bound concurrency and multiprocessing or native extensions for CPU-bound parallelism."),
        ("How do generators differ from lists, and when is yield useful?", "Generators", "Generators compute values lazily one at a time using O(1) memory instead of materializing an entire list in RAM, ideal for streaming large datasets."),
        ("Explain shallow copy vs deep copy in Python.", "Memory & References", "A shallow copy creates a new outer container but references nested mutable objects; a deep copy recursively duplicates nested objects."),
    ],
    "SQL": [
        ("Compare INNER JOIN, LEFT JOIN, RIGHT JOIN, and FULL OUTER JOIN.", "JOINs", "INNER returns matching rows only. LEFT keeps all left rows with NULLs for unmatched right rows. RIGHT mirrors this. FULL OUTER keeps all rows from both sides."),
        ("Explain the difference between WHERE and HAVING clauses in SQL.", "Aggregation", "WHERE filters individual rows before GROUP BY aggregation; HAVING filters grouped aggregates after GROUP BY."),
        ("What are window functions like ROW_NUMBER, RANK, and DENSE_RANK?", "Window Functions", "Window functions compute rankings or running metrics across partitions without collapsing rows. RANK leaves gaps after ties; DENSE_RANK does not; ROW_NUMBER assigns unique sequential ints."),
        ("How do CTEs compare to subqueries, and how do indexes speed up queries?", "Query Optimization", "CTEs improve readability and allow reuse/recursion. Indexes such as B-Trees avoid full table scans on selective WHERE, JOIN, and ORDER BY predicates."),
    ],
}


def _heuristic_evaluate_answer(
    *,
    question: str,
    topic: str,
    user_answer: str,
    reference_context: str,
) -> dict[str, Any]:
    """Deterministic rubric evaluator used when Groq API is offline."""
    ans = user_answer.strip()
    words = ans.split()
    if len(words) < 5:
        return {
            "technical_correctness": 2.0,
            "completeness": 1.0,
            "clarity": 3.0,
            "feedback": "Your answer is too brief to demonstrate technical understanding. Aim for a structured definition, mechanism, example, and trade-off.",
            "strengths": ["Attempted the question promptly."],
            "gaps": ["Missing core definition", "Missing mechanism or example", "Too short for an interview response"],
            "ideal_answer_hint": reference_context[:280] if reference_context else "Explain the definition, how it works internally, and one concrete example.",
            "recommended_topics": [topic],
        }

    ref_tokens = set(tokenize_technical(reference_context or question))
    ans_tokens = set(tokenize_technical(ans))
    coverage = len(ref_tokens & ans_tokens) / max(1, min(len(ref_tokens), 18))

    # Structure/clarity cues
    has_structure = bool(re.search(r"(\bfor example\b|\be\.g\.\b|\bbecause\b|\bwhereas\b|\bhowever\b|\bfirst\b|\bsecond\b|1\.|- )", ans.lower()))
    word_count = len(words)
    length_score = min(1.0, word_count / 65.0)

    correctness = round(min(10.0, max(2.5, 3.5 + 6.5 * min(1.0, coverage * 1.4))), 1)
    completeness = round(min(10.0, max(2.0, 2.0 + 4.5 * length_score + 3.5 * min(1.0, coverage * 1.3))), 1)
    clarity = round(min(10.0, max(3.5, 5.0 + (2.5 if has_structure else 0.5) + (1.5 if 25 <= word_count <= 220 else 0.5))), 1)

    strengths: list[str] = []
    gaps: list[str] = []
    matched = sorted(ref_tokens & ans_tokens)[:5]
    missing = sorted(ref_tokens - ans_tokens)[:4]

    if matched:
        strengths.append(f"Mentioned relevant technical terms: {', '.join(matched)}.")
    if has_structure:
        strengths.append("Used clear reasoning, comparison, or example cues.")
    if not strengths:
        strengths.append("Provided a coherent attempt addressing the prompt.")

    if missing and coverage < 0.65:
        gaps.append(f"Consider also covering concepts such as: {', '.join(missing)}.")
    if word_count < 35:
        gaps.append("Expand with internal working details, complexity, or an example.")
    if not has_structure:
        gaps.append("Structure your response with Definition -> How it works -> Example -> Trade-off.")

    feedback = (
        f"Offline rubric evaluation (*set `GROQ_API_KEY` for nuanced LLM feedback*). "
        f"Your response shows {'strong' if correctness >= 7 else 'partial'} keyword alignment with core concepts for {topic}."
    )
    return {
        "technical_correctness": correctness,
        "completeness": completeness,
        "clarity": clarity,
        "feedback": feedback,
        "strengths": strengths,
        "gaps": gaps,
        "ideal_answer_hint": reference_context[:320] if reference_context else f"Cover key fundamentals and trade-offs of {topic}.",
        "recommended_topics": [topic] if correctness < 7.0 else [],
    }


def _clamp_score(val: Any) -> float:
    try:
        return round(max(0.0, min(10.0, float(val))), 1)
    except (TypeError, ValueError):
        return 5.0


class MockInterviewer:
    """Runs subject-based or resume-based mock interviews and tracks progress in SQLite."""

    def __init__(
        self,
        store: SQLiteStore,
        retriever: HybridRetriever,
        llm: GroqLLMClient,
        study_assistant: StudyAssistant,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.study_assistant = study_assistant

    def start_interview(
        self,
        *,
        mode: str,
        subject: str | None = None,
        resume_id: str | None = None,
        difficulty: str = "intermediate",
        num_questions: int = 4,
    ) -> dict[str, Any]:
        if mode not in ("subject", "resume"):
            raise ValueError("mode must be 'subject' or 'resume'.")
        num_questions = max(1, min(10, int(num_questions)))

        questions: list[dict[str, Any]] = []
        if mode == "resume":
            if not resume_id:
                raise ValueError("resume_id is required for resume-mode mock interviews.")
            resume = self.store.get_resume(resume_id)
            if not resume:
                raise KeyError(f"Resume not found: {resume_id}")
            for q in resume.get("generated_questions", [])[:num_questions]:
                questions.append(
                    {
                        "question": q["question"],
                        "topic": q.get("topic", "Resume"),
                        "difficulty": q.get("difficulty", difficulty),
                        "reference_context": resume["raw_text"][:2000],
                    }
                )
            if not questions:
                questions.append(
                    {
                        "question": "Walk me through your strongest project and its architectural trade-offs.",
                        "topic": "Projects",
                        "difficulty": difficulty,
                        "reference_context": resume["raw_text"][:2000],
                    }
                )
        else:
            chosen_subject = subject or "DSA"
            # Try RAG-grounded generation first if documents exist for this subject
            gen = self.study_assistant.generate_questions(
                topic=chosen_subject,
                difficulty=difficulty,
                count=num_questions,
                subject=chosen_subject if chosen_subject.lower() != "all" else None,
            )
            if gen.get("provider") == "groq" and gen.get("questions"):
                ref_ctx = "\n".join(c["text"][:600] for c in gen.get("citations", [])[:3])
                for q in gen["questions"][:num_questions]:
                    questions.append(
                        {
                            "question": q["question"],
                            "topic": q.get("topic", chosen_subject),
                            "difficulty": q.get("difficulty", difficulty),
                            "reference_context": ref_ctx
                            + " "
                            + " ".join(q.get("expected_key_points", [])),
                        }
                    )
            else:
                # Curated high-quality interview bank + optional note context enrichment
                bank = DEFAULT_SUBJECT_QUESTIONS.get(
                    chosen_subject, DEFAULT_SUBJECT_QUESTIONS["DSA"]
                )
                for i in range(min(num_questions, len(bank))):
                    q_text, topic, hint = bank[i]
                    rag_hits = self.retriever.retrieve(
                        q_text,
                        mode="hybrid_rrf_rerank",
                        top_k=2,
                        subject=chosen_subject,
                    )
                    note_ctx = " ".join(c.text[:400] for c in rag_hits.chunks)
                    questions.append(
                        {
                            "question": q_text,
                            "topic": topic,
                            "difficulty": difficulty,
                            "reference_context": (hint + "\n" + note_ctx).strip(),
                        }
                    )

        return self.store.create_mock_interview(
            mode=mode,
            subject=subject,
            resume_id=resume_id,
            difficulty=difficulty,
            questions=questions,
        )

    def submit_answer(
        self,
        *,
        interview_id: str,
        turn_id: str,
        user_answer: str,
    ) -> dict[str, Any]:
        interview = self.store.get_mock_interview(interview_id)
        if not interview:
            raise KeyError(f"Mock interview not found: {interview_id}")

        target_turn = next(
            (t for t in interview["turns"] if t["turn_id"] == turn_id), None
        )
        if not target_turn:
            raise KeyError(f"Turn not found: {turn_id}")

        evaluation: dict[str, Any] | None = None
        eval_provider = "offline_rubric"

        if self.llm.is_configured:
            try:
                parsed, resp = self.llm.generate_json(
                    prompt=prompts.build_mock_eval_prompt(
                        question=target_turn["question_text"],
                        topic=target_turn["topic"],
                        difficulty=target_turn["difficulty"],
                        user_answer=user_answer,
                        reference_context=target_turn["reference_context"],
                    ),
                    max_tokens=900,
                )
                if parsed:
                    evaluation = parsed
                    eval_provider = resp.provider
            except Exception as exc:
                logger.warning("Groq answer eval failed; using offline rubric: %s", exc)

        if evaluation is None:
            evaluation = _heuristic_evaluate_answer(
                question=target_turn["question_text"],
                topic=target_turn["topic"],
                user_answer=user_answer,
                reference_context=target_turn["reference_context"],
            )

        corr = _clamp_score(evaluation.get("technical_correctness"))
        comp = _clamp_score(evaluation.get("completeness"))
        clar = _clamp_score(evaluation.get("clarity"))
        overall = round(0.45 * corr + 0.35 * comp + 0.20 * clar, 2)

        self.store.record_mock_turn_evaluation(
            turn_id=turn_id,
            user_answer=user_answer,
            correctness_score=corr,
            completeness_score=comp,
            clarity_score=clar,
            overall_score=overall,
            feedback=str(evaluation.get("feedback", "")),
            strengths=[str(x) for x in evaluation.get("strengths", [])],
            gaps=[str(x) for x in evaluation.get("gaps", [])],
            ideal_answer_hint=str(evaluation.get("ideal_answer_hint", "")),
        )

        # Auto-finalize if all questions have been answered
        refreshed = self.store.get_mock_interview(interview_id)
        assert refreshed is not None
        answered = [t for t in refreshed["turns"] if t["user_answer"] is not None]
        if len(answered) == len(refreshed["turns"]):
            refreshed = self._finalize(refreshed)

        turn_out = next(t for t in refreshed["turns"] if t["turn_id"] == turn_id)
        return {
            "provider": eval_provider,
            "turn": turn_out,
            "interview": refreshed,
        }

    def _finalize(self, interview: dict[str, Any]) -> dict[str, Any]:
        answered = [t for t in interview["turns"] if t["user_answer"] is not None]
        if not answered:
            return interview

        corr_avg = round(sum(t["correctness_score"] for t in answered) / len(answered), 2)
        comp_avg = round(sum(t["completeness_score"] for t in answered) / len(answered), 2)
        clar_avg = round(sum(t["clarity_score"] for t in answered) / len(answered), 2)
        overall = round(sum(t["overall_score"] for t in answered) / len(answered), 2)

        topic_scores: dict[str, list[float]] = defaultdict(list)
        for t in answered:
            topic_scores[t["topic"]].append(float(t["overall_score"]))

        weak_areas = sorted(
            [topic for topic, scores in topic_scores.items() if (sum(scores) / len(scores)) < 7.0],
            key=lambda tp: sum(topic_scores[tp]) / len(topic_scores[tp]),
        )
        recommendations: list[str] = []
        for area in weak_areas:
            recommendations.append(
                f"Review '{area}' fundamentals, trace one worked example, and re-attempt a practice question."
            )
        if comp_avg < 7.0:
            recommendations.append(
                "Improve completeness by explicitly mentioning complexity, edge cases, and trade-offs."
            )
        if clar_avg < 7.0:
            recommendations.append(
                "Structure answers using: Definition -> Internal Mechanism -> Example -> Trade-off."
            )
        if not recommendations:
            recommendations.append(
                "Strong performance! Move up one difficulty level or try a resume-deep-dive session."
            )

        return self.store.finalize_mock_interview(
            interview_id=interview["interview_id"],
            overall_score=overall,
            correctness_avg=corr_avg,
            completeness_avg=comp_avg,
            clarity_avg=clar_avg,
            weak_areas=weak_areas,
            recommendations=recommendations,
        )

    def get_progress_summary(self) -> dict[str, Any]:
        """Aggregate mock interview history, score trends, and recurring weak areas."""
        interviews = self.store.list_mock_interviews()
        completed = [i for i in interviews if i["status"] == "completed"]
        weak_counts: dict[str, int] = defaultdict(int)
        for item in completed:
            for w in item.get("weak_areas", []):
                weak_counts[w] += 1

        trend = [
            {
                "interview_id": i["interview_id"],
                "created_at": i["created_at"],
                "mode": i["mode"],
                "subject": i["subject"] or "Resume",
                "difficulty": i["difficulty"],
                "overall_score": i["overall_score"],
                "correctness_avg": i["correctness_avg"],
                "completeness_avg": i["completeness_avg"],
                "clarity_avg": i["clarity_avg"],
            }
            for i in reversed(completed)
        ]

        avg_overall = (
            round(sum(i["overall_score"] for i in completed) / len(completed), 2)
            if completed
            else 0.0
        )
        return {
            "total_interviews": len(interviews),
            "completed_interviews": len(completed),
            "average_overall_score": avg_overall,
            "recurring_weak_areas": [
                {"topic": k, "count": v}
                for k, v in sorted(weak_counts.items(), key=lambda x: x[1], reverse=True)
            ],
            "trend": trend,
            "recent_interviews": interviews[:15],
        }
