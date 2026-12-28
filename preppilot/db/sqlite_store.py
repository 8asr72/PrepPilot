"""SQLite persistence layer for PrepPilot.

Stores documents, chunks, chat sessions & memory, uploaded resumes,
mock interview sessions/turns/progress, and RAG evaluation runs.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    subject TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    chunking_strategy TEXT NOT NULL,
    chunk_size INTEGER NOT NULL,
    chunk_overlap INTEGER NOT NULL,
    content_hash TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    subject TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    strategy TEXT NOT NULL,
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    token_estimate INTEGER NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_subject ON chunks (subject);

CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    subject_filter TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    rewritten_query TEXT,
    citations_json TEXT NOT NULL DEFAULT '[]',
    retrieval_meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES chat_sessions (session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON chat_messages (session_id, created_at);

CREATE TABLE IF NOT EXISTS resumes (
    resume_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    parsed_json TEXT NOT NULL DEFAULT '{}',
    generated_questions_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mock_interviews (
    interview_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL CHECK (mode IN ('subject', 'resume')),
    subject TEXT,
    resume_id TEXT,
    difficulty TEXT NOT NULL,
    total_questions INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'in_progress',
    overall_score REAL,
    correctness_avg REAL,
    completeness_avg REAL,
    clarity_avg REAL,
    weak_areas_json TEXT NOT NULL DEFAULT '[]',
    recommendations_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY (resume_id) REFERENCES resumes (resume_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS mock_turns (
    turn_id TEXT PRIMARY KEY,
    interview_id TEXT NOT NULL,
    question_index INTEGER NOT NULL,
    topic TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    question_text TEXT NOT NULL,
    reference_context TEXT NOT NULL DEFAULT '',
    user_answer TEXT,
    correctness_score REAL,
    completeness_score REAL,
    clarity_score REAL,
    overall_score REAL,
    feedback TEXT,
    strengths_json TEXT NOT NULL DEFAULT '[]',
    gaps_json TEXT NOT NULL DEFAULT '[]',
    ideal_answer_hint TEXT,
    answered_at TEXT,
    FOREIGN KEY (interview_id) REFERENCES mock_interviews (interview_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_mock_turns_interview ON mock_turns (interview_id, question_index);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    run_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    top_k INTEGER NOT NULL,
    modes_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS search_stats (
    normalized_query TEXT PRIMARY KEY,
    display_text TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1,
    last_used_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS resume_reviews (
    review_id TEXT PRIMARY KEY,
    resume_id TEXT NOT NULL,
    target_role TEXT NOT NULL,
    target_company TEXT NOT NULL,
    job_description TEXT NOT NULL DEFAULT '',
    ats_score REAL NOT NULL,
    suitability_rating REAL NOT NULL,
    suitability_label TEXT NOT NULL,
    review_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (resume_id) REFERENCES resumes (resume_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_resume_reviews_resume ON resume_reviews (resume_id, created_at);
"""


class SQLiteStore:
    """Thread-safe SQLite repository for all application state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(SCHEMA_SQL)

    # ------------------------------------------------------------------
    # Documents & Chunks
    # ------------------------------------------------------------------
    def create_document(
        self,
        *,
        doc_id: str,
        filename: str,
        subject: str,
        file_path: str,
        file_size_bytes: int,
        page_count: int,
        chunking_strategy: str,
        chunk_size: int,
        chunk_overlap: int,
        content_hash: str,
        chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, subject, file_path, file_size_bytes,
                    page_count, chunk_count, chunking_strategy, chunk_size,
                    chunk_overlap, content_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    subject,
                    file_path,
                    file_size_bytes,
                    page_count,
                    len(chunks),
                    chunking_strategy,
                    chunk_size,
                    chunk_overlap,
                    content_hash,
                    now,
                ),
            )
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, filename, subject, page_number,
                    chunk_index, strategy, text, char_count, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c["chunk_id"],
                        doc_id,
                        filename,
                        subject,
                        c["page_number"],
                        c["chunk_index"],
                        c["strategy"],
                        c["text"],
                        c["char_count"],
                        c["token_estimate"],
                        json.dumps(c.get("metadata", {})),
                    )
                    for c in chunks
                ],
            )
        return self.get_document(doc_id)  # type: ignore[return-value]

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return dict(row) if row else None

    def find_document_by_hash(self, content_hash: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE content_hash = ? LIMIT 1",
                (content_hash,),
            ).fetchone()
            return dict(row) if row else None

    def list_documents(self, subject: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if subject and subject.lower() != "all":
                rows = conn.execute(
                    "SELECT * FROM documents WHERE subject = ? ORDER BY created_at DESC",
                    (subject,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def get_all_chunks(
        self,
        *,
        subject: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if subject and subject.lower() != "all":
            clauses.append("subject = ?")
            params.append(subject)
        if doc_ids:
            placeholders = ",".join("?" for _ in doc_ids)
            clauses.append(f"doc_id IN ({placeholders})")
            params.extend(doc_ids)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks {where} ORDER BY doc_id, chunk_index",
                params,
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["metadata"] = json.loads(item.pop("metadata_json", "{}"))
            result.append(item)
        return result

    def get_subject_stats(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT subject,
                       COUNT(*) AS doc_count,
                       COALESCE(SUM(page_count), 0) AS page_count,
                       COALESCE(SUM(chunk_count), 0) AS chunk_count
                FROM documents
                GROUP BY subject
                ORDER BY doc_count DESC, subject ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Chat Sessions & Conversation Memory
    # ------------------------------------------------------------------
    def create_chat_session(
        self, *, title: str = "New Study Session", subject_filter: str | None = None
    ) -> dict[str, Any]:
        session_id = _new_id("sess")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (session_id, title, subject_filter, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, title, subject_filter, now, now),
            )
        return self.get_chat_session(session_id)  # type: ignore[return-value]

    def get_chat_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_chat_sessions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.session_id) AS message_count
                FROM chat_sessions s
                ORDER BY s.updated_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_chat_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM chat_sessions WHERE session_id = ?", (session_id,)
            )
            return cur.rowcount > 0

    def add_chat_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        rewritten_query: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        retrieval_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        message_id = _new_id("msg")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    message_id, session_id, role, content, rewritten_query,
                    citations_json, retrieval_meta_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    session_id,
                    role,
                    content,
                    rewritten_query,
                    json.dumps(citations or []),
                    json.dumps(retrieval_meta or {}),
                    now,
                ),
            )
            conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
        return {
            "message_id": message_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "rewritten_query": rewritten_query,
            "citations": citations or [],
            "retrieval_meta": retrieval_meta or {},
            "created_at": now,
        }

    def update_chat_session_title(self, session_id: str, title: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                (title[:100], _utc_now(), session_id),
            )

    def get_chat_messages(
        self, session_id: str, limit: int | None = None
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if limit is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT *, rowid AS _rid FROM chat_messages
                        WHERE session_id = ?
                        ORDER BY created_at DESC, _rid DESC
                        LIMIT ?
                    ) sub
                    ORDER BY created_at ASC, _rid ASC
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT *, rowid AS _rid FROM chat_messages
                    WHERE session_id = ?
                    ORDER BY created_at ASC, _rid ASC
                    """,
                    (session_id,),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item.pop("_rid", None)
            item["citations"] = json.loads(item.pop("citations_json", "[]"))
            item["retrieval_meta"] = json.loads(item.pop("retrieval_meta_json", "{}"))
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Resumes
    # ------------------------------------------------------------------
    def create_resume(
        self,
        *,
        resume_id: str,
        filename: str,
        file_path: str,
        raw_text: str,
        parsed: dict[str, Any],
        generated_questions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO resumes (
                    resume_id, filename, file_path, raw_text,
                    parsed_json, generated_questions_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resume_id,
                    filename,
                    file_path,
                    raw_text,
                    json.dumps(parsed),
                    json.dumps(generated_questions),
                    now,
                ),
            )
        return self.get_resume(resume_id)  # type: ignore[return-value]

    def get_resume(self, resume_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM resumes WHERE resume_id = ?", (resume_id,)
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["parsed"] = json.loads(item.pop("parsed_json", "{}"))
        item["generated_questions"] = json.loads(
            item.pop("generated_questions_json", "[]")
        )
        return item

    def list_resumes(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT resume_id, filename, parsed_json, generated_questions_json, created_at "
                "FROM resumes ORDER BY created_at DESC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["parsed"] = json.loads(item.pop("parsed_json", "{}"))
            item["generated_questions"] = json.loads(
                item.pop("generated_questions_json", "[]")
            )
            out.append(item)
        return out

    def update_resume(
        self,
        *,
        resume_id: str,
        raw_text: str,
        parsed: dict[str, Any],
        generated_questions: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE resumes
                SET raw_text = ?, parsed_json = ?, generated_questions_json = ?
                WHERE resume_id = ?
                """,
                (
                    raw_text,
                    json.dumps(parsed),
                    json.dumps(generated_questions),
                    resume_id,
                ),
            )
            if cur.rowcount == 0:
                return None
        return self.get_resume(resume_id)

    def delete_resume(self, resume_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM resumes WHERE resume_id = ?", (resume_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Resume Improvement & ATS Reviews
    # ------------------------------------------------------------------
    def create_resume_review(
        self,
        *,
        resume_id: str,
        target_role: str,
        target_company: str,
        job_description: str = "",
        ats_score: float,
        suitability_rating: float,
        suitability_label: str,
        review: dict[str, Any],
    ) -> dict[str, Any]:
        review_id = _new_id("rev")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO resume_reviews (
                    review_id, resume_id, target_role, target_company,
                    job_description, ats_score, suitability_rating,
                    suitability_label, review_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    resume_id,
                    target_role,
                    target_company,
                    job_description[:8000],
                    float(ats_score),
                    float(suitability_rating),
                    suitability_label,
                    json.dumps(review),
                    now,
                ),
            )
        return self.get_resume_review(review_id)  # type: ignore[return-value]

    def get_resume_review(self, review_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM resume_reviews WHERE review_id = ?", (review_id,)
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["review"] = json.loads(item.pop("review_json", "{}"))
        return item

    def list_resume_reviews(
        self, *, resume_id: str | None = None, limit: int = 30
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if resume_id:
                rows = conn.execute(
                    "SELECT * FROM resume_reviews WHERE resume_id = ? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (resume_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM resume_reviews ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["review"] = json.loads(item.pop("review_json", "{}"))
            out.append(item)
        return out

    def delete_resume_review(self, review_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM resume_reviews WHERE review_id = ?", (review_id,)
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Mock Interviews & Progress Tracking
    # ------------------------------------------------------------------
    def create_mock_interview(
        self,
        *,
        mode: str,
        subject: str | None,
        resume_id: str | None,
        difficulty: str,
        questions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        interview_id = _new_id("mock")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO mock_interviews (
                    interview_id, mode, subject, resume_id, difficulty,
                    total_questions, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'in_progress', ?)
                """,
                (
                    interview_id,
                    mode,
                    subject,
                    resume_id,
                    difficulty,
                    len(questions),
                    now,
                ),
            )
            conn.executemany(
                """
                INSERT INTO mock_turns (
                    turn_id, interview_id, question_index, topic, difficulty,
                    question_text, reference_context
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        _new_id("turn"),
                        interview_id,
                        idx,
                        q.get("topic", subject or "General"),
                        q.get("difficulty", difficulty),
                        q["question"],
                        q.get("reference_context", ""),
                    )
                    for idx, q in enumerate(questions)
                ],
            )
        return self.get_mock_interview(interview_id)  # type: ignore[return-value]

    def get_mock_interview(self, interview_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM mock_interviews WHERE interview_id = ?",
                (interview_id,),
            ).fetchone()
            if not row:
                return None
            turns = conn.execute(
                "SELECT * FROM mock_turns WHERE interview_id = ? ORDER BY question_index ASC",
                (interview_id,),
            ).fetchall()
        item = dict(row)
        item["weak_areas"] = json.loads(item.pop("weak_areas_json", "[]"))
        item["recommendations"] = json.loads(item.pop("recommendations_json", "[]"))
        parsed_turns: list[dict[str, Any]] = []
        for t in turns:
            td = dict(t)
            td["strengths"] = json.loads(td.pop("strengths_json", "[]"))
            td["gaps"] = json.loads(td.pop("gaps_json", "[]"))
            parsed_turns.append(td)
        item["turns"] = parsed_turns
        return item

    def record_mock_turn_evaluation(
        self,
        *,
        turn_id: str,
        user_answer: str,
        correctness_score: float,
        completeness_score: float,
        clarity_score: float,
        overall_score: float,
        feedback: str,
        strengths: list[str],
        gaps: list[str],
        ideal_answer_hint: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE mock_turns
                SET user_answer = ?,
                    correctness_score = ?,
                    completeness_score = ?,
                    clarity_score = ?,
                    overall_score = ?,
                    feedback = ?,
                    strengths_json = ?,
                    gaps_json = ?,
                    ideal_answer_hint = ?,
                    answered_at = ?
                WHERE turn_id = ?
                """,
                (
                    user_answer,
                    correctness_score,
                    completeness_score,
                    clarity_score,
                    overall_score,
                    feedback,
                    json.dumps(strengths),
                    json.dumps(gaps),
                    ideal_answer_hint,
                    _utc_now(),
                    turn_id,
                ),
            )

    def finalize_mock_interview(
        self,
        *,
        interview_id: str,
        overall_score: float,
        correctness_avg: float,
        completeness_avg: float,
        clarity_avg: float,
        weak_areas: list[str],
        recommendations: list[str],
    ) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE mock_interviews
                SET status = 'completed',
                    overall_score = ?,
                    correctness_avg = ?,
                    completeness_avg = ?,
                    clarity_avg = ?,
                    weak_areas_json = ?,
                    recommendations_json = ?,
                    completed_at = ?
                WHERE interview_id = ?
                """,
                (
                    overall_score,
                    correctness_avg,
                    completeness_avg,
                    clarity_avg,
                    json.dumps(weak_areas),
                    json.dumps(recommendations),
                    _utc_now(),
                    interview_id,
                ),
            )
        return self.get_mock_interview(interview_id)  # type: ignore[return-value]

    def list_mock_interviews(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.*,
                       (SELECT COUNT(*) FROM mock_turns t
                        WHERE t.interview_id = m.interview_id AND t.user_answer IS NOT NULL) AS answered_count
                FROM mock_interviews m
                ORDER BY m.created_at DESC
                """
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["weak_areas"] = json.loads(item.pop("weak_areas_json", "[]"))
            item["recommendations"] = json.loads(item.pop("recommendations_json", "[]"))
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Evaluation Runs
    # ------------------------------------------------------------------
    def save_evaluation_run(
        self,
        *,
        name: str,
        top_k: int,
        modes: list[str],
        summary: dict[str, Any],
        details: list[dict[str, Any]],
    ) -> dict[str, Any]:
        run_id = _new_id("eval")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    run_id, name, top_k, modes_json, summary_json, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    name,
                    top_k,
                    json.dumps(modes),
                    json.dumps(summary),
                    json.dumps(details),
                    now,
                ),
            )
        return {
            "run_id": run_id,
            "name": name,
            "top_k": top_k,
            "modes": modes,
            "summary": summary,
            "details": details,
            "created_at": now,
        }

    def list_evaluation_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["modes"] = json.loads(item.pop("modes_json", "[]"))
            item["summary"] = json.loads(item.pop("summary_json", "{}"))
            item["details"] = json.loads(item.pop("details_json", "[]"))
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Search History & Popularity Stats (Autocomplete Trie)
    # ------------------------------------------------------------------
    def record_search(self, query_text: str) -> None:
        cleaned = " ".join(query_text.strip().split())
        if len(cleaned) < 2:
            return
        normalized = cleaned.lower()
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO search_stats (normalized_query, display_text, count, last_used_at)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(normalized_query) DO UPDATE SET
                    display_text = excluded.display_text,
                    count = search_stats.count + 1,
                    last_used_at = excluded.last_used_at
                """,
                (normalized, cleaned, now),
            )

    def list_search_stats(self, limit: int = 500) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT normalized_query, display_text, count, last_used_at
                FROM search_stats
                ORDER BY count DESC, last_used_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_user_queries(self, limit: int = 500) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT content, created_at
                FROM chat_messages
                WHERE role = 'user'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]
