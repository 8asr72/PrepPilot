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

CREATE TABLE IF NOT EXISTS candidate_profiles (
    resume_id TEXT PRIMARY KEY,
    profile_json TEXT NOT NULL,
    is_user_edited INTEGER NOT NULL DEFAULT 0,
    source_hash TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (resume_id) REFERENCES resumes (resume_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    canonical_key TEXT NOT NULL UNIQUE,
    canonical_url TEXT NOT NULL,
    employer TEXT NOT NULL,
    exact_title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    required_skills_json TEXT NOT NULL DEFAULT '[]',
    preferred_skills_json TEXT NOT NULL DEFAULT '[]',
    experience_min_months INTEGER,
    experience_max_months INTEGER,
    experience_text TEXT,
    education_req TEXT,
    grad_years_json TEXT NOT NULL DEFAULT '[]',
    work_authorization_req TEXT,
    location TEXT NOT NULL DEFAULT 'Not disclosed',
    city TEXT,
    country TEXT,
    work_mode TEXT NOT NULL DEFAULT 'Not disclosed',
    employment_type TEXT NOT NULL DEFAULT 'Not disclosed',
    salary_min REAL,
    salary_max REAL,
    salary_currency TEXT,
    salary_text TEXT,
    posted_at TEXT,
    deadline TEXT,
    application_url TEXT NOT NULL,
    primary_source TEXT NOT NULL,
    source_type TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'NEEDS_RECHECK',
    last_verified_at TEXT,
    verification_evidence_json TEXT NOT NULL DEFAULT '{}',
    raw_payload_json TEXT NOT NULL DEFAULT '{}',
    embedding_json TEXT,
    embedding_model TEXT,
    is_demo INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs (verification_status, posted_at);
CREATE INDEX IF NOT EXISTS idx_jobs_employer_title ON jobs (employer, exact_title);
CREATE INDEX IF NOT EXISTS idx_jobs_country ON jobs (country);
CREATE INDEX IF NOT EXISTS idx_jobs_employment_type ON jobs (employment_type);

CREATE TABLE IF NOT EXISTS job_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    external_id TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL,
    application_url TEXT NOT NULL,
    is_canonical INTEGER NOT NULL DEFAULT 0,
    fetched_at TEXT NOT NULL,
    UNIQUE (job_id, source_name, source_url),
    FOREIGN KEY (job_id) REFERENCES jobs (job_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_job_sources_job ON job_sources (job_id);

CREATE TABLE IF NOT EXISTS job_verification_history (
    verification_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    status TEXT NOT NULL,
    http_status INTEGER,
    final_url TEXT,
    checks_json TEXT NOT NULL DEFAULT '{}',
    checked_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs (job_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_job_ver_hist_job ON job_verification_history (job_id, checked_at);

CREATE TABLE IF NOT EXISTS resume_job_matches (
    resume_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    match_score REAL NOT NULL,
    eligibility_status TEXT NOT NULL,
    breakdown_json TEXT NOT NULL DEFAULT '{}',
    matched_skills_json TEXT NOT NULL DEFAULT '[]',
    missing_skills_json TEXT NOT NULL DEFAULT '[]',
    explanation TEXT NOT NULL DEFAULT '',
    computed_at TEXT NOT NULL,
    PRIMARY KEY (resume_id, job_id),
    FOREIGN KEY (resume_id) REFERENCES resumes (resume_id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES jobs (job_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_rjm_resume_score ON resume_job_matches (resume_id, match_score DESC);

CREATE TABLE IF NOT EXISTS saved_jobs (
    resume_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (resume_id, job_id),
    FOREIGN KEY (resume_id) REFERENCES resumes (resume_id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES jobs (job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS job_applications (
    application_id TEXT PRIMARY KEY,
    resume_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'SAVED',
    applied_at TEXT,
    notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE (resume_id, job_id),
    FOREIGN KEY (resume_id) REFERENCES resumes (resume_id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES jobs (job_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_job_apps_resume_status ON job_applications (resume_id, status);

CREATE TABLE IF NOT EXISTS skill_gap_reports (
    report_id TEXT PRIMARY KEY,
    resume_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    report_json TEXT NOT NULL,
    provider TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (resume_id, job_id),
    FOREIGN KEY (resume_id) REFERENCES resumes (resume_id) ON DELETE CASCADE,
    FOREIGN KEY (job_id) REFERENCES jobs (job_id) ON DELETE CASCADE
);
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

    # ------------------------------------------------------------------
    # Candidate Profiles (Cached & User-Editable)
    # ------------------------------------------------------------------
    def get_candidate_profile(self, resume_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM candidate_profiles WHERE resume_id = ?",
                (resume_id,),
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["profile"] = json.loads(item.pop("profile_json", "{}"))
        item["is_user_edited"] = bool(item["is_user_edited"])
        return item

    def upsert_candidate_profile(
        self,
        *,
        resume_id: str,
        profile: dict[str, Any],
        source_hash: str,
        is_user_edited: bool = False,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO candidate_profiles (
                    resume_id, profile_json, is_user_edited, source_hash, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(resume_id) DO UPDATE SET
                    profile_json = excluded.profile_json,
                    is_user_edited = excluded.is_user_edited,
                    source_hash = excluded.source_hash,
                    updated_at = excluded.updated_at
                """,
                (resume_id, json.dumps(profile), int(is_user_edited), source_hash, now),
            )
        return self.get_candidate_profile(resume_id)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Normalized Jobs, Sources, Verification History & Embeddings
    # ------------------------------------------------------------------
    @staticmethod
    def _decode_job_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["required_skills"] = json.loads(item.pop("required_skills_json", "[]"))
        item["preferred_skills"] = json.loads(item.pop("preferred_skills_json", "[]"))
        item["grad_years"] = json.loads(item.pop("grad_years_json", "[]"))
        item["verification_evidence"] = json.loads(item.pop("verification_evidence_json", "{}"))
        item["raw_payload"] = json.loads(item.pop("raw_payload_json", "{}"))
        emb_raw = item.pop("embedding_json", None)
        item["embedding"] = json.loads(emb_raw) if emb_raw else None
        item["is_demo"] = bool(item.get("is_demo", 0))
        return item

    def upsert_job(self, job: dict[str, Any]) -> dict[str, Any]:
        """Insert or update a deduplicated job row without duplicating across resumes."""
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT job_id, verification_status, last_verified_at, verification_evidence_json, "
                "embedding_json, embedding_model FROM jobs WHERE canonical_key = ? LIMIT 1",
                (job["canonical_key"],),
            ).fetchone()
            job_id = existing["job_id"] if existing else job["job_id"]
            if existing:
                # Preserve last verification unless caller supplies a newer verification timestamp
                ver_status = job.get("verification_status") or existing["verification_status"]
                ver_at = job.get("last_verified_at") or existing["last_verified_at"]
                ver_ev = (
                    json.dumps(job["verification_evidence"])
                    if job.get("verification_evidence")
                    else existing["verification_evidence_json"]
                )
                conn.execute(
                    """
                    UPDATE jobs SET
                        canonical_url = ?, employer = ?, exact_title = ?, description = ?,
                        required_skills_json = ?, preferred_skills_json = ?,
                        experience_min_months = ?, experience_max_months = ?, experience_text = ?,
                        education_req = ?, grad_years_json = ?, work_authorization_req = ?,
                        location = ?, city = ?, country = ?, work_mode = ?, employment_type = ?,
                        salary_min = ?, salary_max = ?, salary_currency = ?, salary_text = ?,
                        posted_at = COALESCE(?, posted_at), deadline = COALESCE(?, deadline),
                        application_url = ?, primary_source = ?, source_type = ?,
                        verification_status = ?, last_verified_at = ?, verification_evidence_json = ?,
                        raw_payload_json = ?, is_demo = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (
                        job["canonical_url"],
                        job["employer"],
                        job["exact_title"],
                        job.get("description", ""),
                        json.dumps(job.get("required_skills", [])),
                        json.dumps(job.get("preferred_skills", [])),
                        job.get("experience_min_months"),
                        job.get("experience_max_months"),
                        job.get("experience_text"),
                        job.get("education_req"),
                        json.dumps(job.get("grad_years", [])),
                        job.get("work_authorization_req"),
                        job.get("location", "Not disclosed"),
                        job.get("city"),
                        job.get("country"),
                        job.get("work_mode", "Not disclosed"),
                        job.get("employment_type", "Not disclosed"),
                        job.get("salary_min"),
                        job.get("salary_max"),
                        job.get("salary_currency"),
                        job.get("salary_text"),
                        job.get("posted_at"),
                        job.get("deadline"),
                        job["application_url"],
                        job["primary_source"],
                        job["source_type"],
                        ver_status,
                        ver_at,
                        ver_ev,
                        json.dumps(job.get("raw_payload", {})),
                        int(bool(job.get("is_demo", False))),
                        now,
                        job_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, canonical_key, canonical_url, employer, exact_title, description,
                        required_skills_json, preferred_skills_json,
                        experience_min_months, experience_max_months, experience_text,
                        education_req, grad_years_json, work_authorization_req,
                        location, city, country, work_mode, employment_type,
                        salary_min, salary_max, salary_currency, salary_text,
                        posted_at, deadline, application_url, primary_source, source_type,
                        verification_status, last_verified_at, verification_evidence_json,
                        raw_payload_json, is_demo, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        job["canonical_key"],
                        job["canonical_url"],
                        job["employer"],
                        job["exact_title"],
                        job.get("description", ""),
                        json.dumps(job.get("required_skills", [])),
                        json.dumps(job.get("preferred_skills", [])),
                        job.get("experience_min_months"),
                        job.get("experience_max_months"),
                        job.get("experience_text"),
                        job.get("education_req"),
                        json.dumps(job.get("grad_years", [])),
                        job.get("work_authorization_req"),
                        job.get("location", "Not disclosed"),
                        job.get("city"),
                        job.get("country"),
                        job.get("work_mode", "Not disclosed"),
                        job.get("employment_type", "Not disclosed"),
                        job.get("salary_min"),
                        job.get("salary_max"),
                        job.get("salary_currency"),
                        job.get("salary_text"),
                        job.get("posted_at"),
                        job.get("deadline"),
                        job["application_url"],
                        job["primary_source"],
                        job["source_type"],
                        job.get("verification_status", "NEEDS_RECHECK"),
                        job.get("last_verified_at"),
                        json.dumps(job.get("verification_evidence", {})),
                        json.dumps(job.get("raw_payload", {})),
                        int(bool(job.get("is_demo", False))),
                        now,
                        now,
                    ),
                )

            # Upsert primary & alternative source references
            sources = [
                {
                    "source_name": job["primary_source"],
                    "external_id": job.get("external_id", ""),
                    "source_url": job.get("canonical_url") or job["application_url"],
                    "application_url": job["application_url"],
                    "is_canonical": True,
                },
                *[
                    {
                        "source_name": s.get("source_name", "unknown"),
                        "external_id": s.get("external_id", ""),
                        "source_url": s.get("source_url") or s.get("application_url", ""),
                        "application_url": s.get("application_url", ""),
                        "is_canonical": False,
                    }
                    for s in (job.get("alt_sources") or [])
                ],
            ]
            for src in sources:
                if not src["source_url"]:
                    continue
                conn.execute(
                    """
                    INSERT INTO job_sources (
                        job_id, source_name, external_id, source_url, application_url, is_canonical, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id, source_name, source_url) DO UPDATE SET
                        external_id = excluded.external_id,
                        application_url = excluded.application_url,
                        is_canonical = excluded.is_canonical,
                        fetched_at = excluded.fetched_at
                    """,
                    (
                        job_id,
                        src["source_name"],
                        src["external_id"],
                        src["source_url"],
                        src["application_url"],
                        int(src["is_canonical"]),
                        now,
                    ),
                )
        return self.get_job(job_id)  # type: ignore[return-value]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            sources = conn.execute(
                "SELECT source_name, external_id, source_url, application_url, is_canonical, fetched_at "
                "FROM job_sources WHERE job_id = ? ORDER BY is_canonical DESC, fetched_at DESC",
                (job_id,),
            ).fetchall()
        item = self._decode_job_row(row)
        item["sources"] = [
            {**dict(s), "is_canonical": bool(s["is_canonical"])} for s in sources
        ]
        return item

    def list_jobs(
        self,
        *,
        include_demo: bool = False,
        include_closed: bool = False,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if not include_demo:
            clauses.append("is_demo = 0")
        if not include_closed:
            clauses.append("verification_status != 'CLOSED'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM jobs {where} ORDER BY COALESCE(posted_at, '') DESC, updated_at DESC LIMIT ?",
                params,
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = self._decode_job_row(r)
                out.append(d)
        return out

    def upsert_jobs_batch(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Insert or update many deduplicated jobs in ONE transaction (avoids 1000+ WAL commits)."""
        if not jobs:
            return []
        now = _utc_now()
        job_ids: list[str] = []
        with self._connect() as conn:
            for job in jobs:
                existing = conn.execute(
                    "SELECT job_id, verification_status, last_verified_at, verification_evidence_json "
                    "FROM jobs WHERE canonical_key = ? LIMIT 1",
                    (job["canonical_key"],),
                ).fetchone()
                job_id = existing["job_id"] if existing else job["job_id"]
                job_ids.append(job_id)
                if existing:
                    # Keep verification status, timestamp, and evidence atomic unless a fresh verification result is supplied
                    if job.get("last_verified_at") and job.get("verification_evidence"):
                        ver_status = job.get("verification_status") or existing["verification_status"]
                        ver_at = job["last_verified_at"]
                        ver_ev = json.dumps(job["verification_evidence"])
                    else:
                        ver_status = existing["verification_status"]
                        ver_at = existing["last_verified_at"]
                        ver_ev = existing["verification_evidence_json"]
                    conn.execute(
                        """
                        UPDATE jobs SET
                            canonical_url = ?, employer = ?, exact_title = ?, description = ?,
                            required_skills_json = ?, preferred_skills_json = ?,
                            experience_min_months = ?, experience_max_months = ?, experience_text = ?,
                            education_req = ?, grad_years_json = ?, work_authorization_req = ?,
                            location = ?, city = ?, country = ?, work_mode = ?, employment_type = ?,
                            salary_min = ?, salary_max = ?, salary_currency = ?, salary_text = ?,
                            posted_at = COALESCE(?, posted_at), deadline = COALESCE(?, deadline),
                            application_url = ?, primary_source = ?, source_type = ?,
                            verification_status = ?, last_verified_at = ?, verification_evidence_json = ?,
                            raw_payload_json = ?, is_demo = ?, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (
                            job["canonical_url"], job["employer"], job["exact_title"], job.get("description", ""),
                            json.dumps(job.get("required_skills", [])), json.dumps(job.get("preferred_skills", [])),
                            job.get("experience_min_months"), job.get("experience_max_months"), job.get("experience_text"),
                            job.get("education_req"), json.dumps(job.get("grad_years", [])), job.get("work_authorization_req"),
                            job.get("location", "Not disclosed"), job.get("city"), job.get("country"),
                            job.get("work_mode", "Not disclosed"), job.get("employment_type", "Not disclosed"),
                            job.get("salary_min"), job.get("salary_max"), job.get("salary_currency"), job.get("salary_text"),
                            job.get("posted_at"), job.get("deadline"),
                            job["application_url"], job["primary_source"], job["source_type"],
                            ver_status, ver_at, ver_ev,
                            json.dumps(job.get("raw_payload", {})), int(bool(job.get("is_demo", False))),
                            now, job_id,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            job_id, canonical_key, canonical_url, employer, exact_title, description,
                            required_skills_json, preferred_skills_json,
                            experience_min_months, experience_max_months, experience_text,
                            education_req, grad_years_json, work_authorization_req,
                            location, city, country, work_mode, employment_type,
                            salary_min, salary_max, salary_currency, salary_text,
                            posted_at, deadline, application_url, primary_source, source_type,
                            verification_status, last_verified_at, verification_evidence_json,
                            raw_payload_json, is_demo, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            job_id, job["canonical_key"], job["canonical_url"], job["employer"], job["exact_title"],
                            job.get("description", ""),
                            json.dumps(job.get("required_skills", [])), json.dumps(job.get("preferred_skills", [])),
                            job.get("experience_min_months"), job.get("experience_max_months"), job.get("experience_text"),
                            job.get("education_req"), json.dumps(job.get("grad_years", [])), job.get("work_authorization_req"),
                            job.get("location", "Not disclosed"), job.get("city"), job.get("country"),
                            job.get("work_mode", "Not disclosed"), job.get("employment_type", "Not disclosed"),
                            job.get("salary_min"), job.get("salary_max"), job.get("salary_currency"), job.get("salary_text"),
                            job.get("posted_at"), job.get("deadline"),
                            job["application_url"], job["primary_source"], job["source_type"],
                            job.get("verification_status", "NEEDS_RECHECK"), job.get("last_verified_at"),
                            json.dumps(job.get("verification_evidence", {})), json.dumps(job.get("raw_payload", {})),
                            int(bool(job.get("is_demo", False))), now, now,
                        ),
                    )
                conn.execute(
                    """
                    INSERT INTO job_sources (
                        job_id, source_name, external_id, source_url, application_url, is_canonical, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, 1, ?)
                    ON CONFLICT(job_id, source_name, source_url) DO UPDATE SET
                        external_id = excluded.external_id,
                        application_url = excluded.application_url,
                        is_canonical = 1,
                        fetched_at = excluded.fetched_at
                    """,
                    (
                        job_id, job["primary_source"], job.get("external_id", ""),
                        job.get("canonical_url") or job["application_url"], job["application_url"], now,
                    ),
                )
                for s in (job.get("alt_sources") or []):
                    src_url = s.get("source_url") or s.get("application_url", "")
                    if not src_url:
                        continue
                    conn.execute(
                        """
                        INSERT INTO job_sources (
                            job_id, source_name, external_id, source_url, application_url, is_canonical, fetched_at
                        ) VALUES (?, ?, ?, ?, ?, 0, ?)
                        ON CONFLICT(job_id, source_name, source_url) DO UPDATE SET
                            external_id = excluded.external_id,
                            application_url = excluded.application_url,
                            fetched_at = excluded.fetched_at
                        """,
                        (job_id, s.get("source_name", "unknown"), s.get("external_id", ""), src_url, s.get("application_url", ""), now),
                    )
            placeholders = ",".join("?" for _ in job_ids)
            rows = conn.execute(f"SELECT * FROM jobs WHERE job_id IN ({placeholders})", job_ids).fetchall()
        return [self._decode_job_row(r) for r in rows]

    def update_job_embeddings_batch(self, items: list[tuple[str, list[float], str]]) -> None:
        if not items:
            return
        now = _utc_now()
        with self._connect() as conn:
            conn.executemany(
                "UPDATE jobs SET embedding_json = ?, embedding_model = ?, updated_at = ? WHERE job_id = ?",
                [(json.dumps(emb), model, now, jid) for jid, emb, model in items],
            )

    def record_job_verifications_batch(self, results: list[dict[str, Any]]) -> None:
        if not results:
            return
        with self._connect() as conn:
            for vr in results:
                conn.execute(
                    """
                    INSERT INTO job_verification_history (
                        verification_id, job_id, status, http_status, final_url, checks_json, checked_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (_new_id("ver"), vr["job_id"], vr["status"], vr["http_status"], vr["final_url"], json.dumps(vr["checks"]), vr["checked_at"]),
                )
                conn.execute(
                    """
                    UPDATE jobs SET verification_status = ?, last_verified_at = ?, verification_evidence_json = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (vr["status"], vr["checked_at"], json.dumps(vr["checks"]), vr["checked_at"], vr["job_id"]),
                )

    def upsert_resume_job_matches_batch(self, matches: list[dict[str, Any]]) -> None:
        if not matches:
            return
        now = _utc_now()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO resume_job_matches (
                    resume_id, job_id, match_score, eligibility_status,
                    breakdown_json, matched_skills_json, missing_skills_json, explanation, computed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(resume_id, job_id) DO UPDATE SET
                    match_score = excluded.match_score,
                    eligibility_status = excluded.eligibility_status,
                    breakdown_json = excluded.breakdown_json,
                    matched_skills_json = excluded.matched_skills_json,
                    missing_skills_json = excluded.missing_skills_json,
                    explanation = excluded.explanation,
                    computed_at = excluded.computed_at
                """,
                [
                    (
                        m["resume_id"], m["job_id"], float(m["match_score"]), m["eligibility_status"],
                        json.dumps(m["breakdown"]), json.dumps(m["matched_skills"]), json.dumps(m["missing_skills"]),
                        m["explanation"], now,
                    )
                    for m in matches
                ],
            )

    def update_job_embedding(self, *, job_id: str, embedding: list[float], model_name: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET embedding_json = ?, embedding_model = ?, updated_at = ? WHERE job_id = ?",
                (json.dumps(embedding), model_name, _utc_now(), job_id),
            )

    def record_job_verification(
        self,
        *,
        job_id: str,
        status: str,
        http_status: int | None,
        final_url: str | None,
        checks: dict[str, Any],
        checked_at: str,
    ) -> dict[str, Any]:
        ver_id = _new_id("ver")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO job_verification_history (
                    verification_id, job_id, status, http_status, final_url, checks_json, checked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ver_id, job_id, status, http_status, final_url, json.dumps(checks), checked_at),
            )
            conn.execute(
                """
                UPDATE jobs SET
                    verification_status = ?,
                    last_verified_at = ?,
                    verification_evidence_json = ?,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (status, checked_at, json.dumps(checks), checked_at, job_id),
            )
        return {
            "verification_id": ver_id,
            "job_id": job_id,
            "status": status,
            "http_status": http_status,
            "final_url": final_url,
            "checks": checks,
            "checked_at": checked_at,
        }

    def list_job_verification_history(self, job_id: str, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM job_verification_history WHERE job_id = ? "
                "ORDER BY checked_at DESC LIMIT ?",
                (job_id, limit),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["checks"] = json.loads(item.pop("checks_json", "{}"))
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Resume-Job Matches
    # ------------------------------------------------------------------
    def upsert_resume_job_match(
        self,
        *,
        resume_id: str,
        job_id: str,
        match_score: float,
        eligibility_status: str,
        breakdown: dict[str, Any],
        matched_skills: list[str],
        missing_skills: list[str],
        explanation: str,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO resume_job_matches (
                    resume_id, job_id, match_score, eligibility_status,
                    breakdown_json, matched_skills_json, missing_skills_json, explanation, computed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(resume_id, job_id) DO UPDATE SET
                    match_score = excluded.match_score,
                    eligibility_status = excluded.eligibility_status,
                    breakdown_json = excluded.breakdown_json,
                    matched_skills_json = excluded.matched_skills_json,
                    missing_skills_json = excluded.missing_skills_json,
                    explanation = excluded.explanation,
                    computed_at = excluded.computed_at
                """,
                (
                    resume_id,
                    job_id,
                    float(match_score),
                    eligibility_status,
                    json.dumps(breakdown),
                    json.dumps(matched_skills),
                    json.dumps(missing_skills),
                    explanation,
                    now,
                ),
            )

    def list_resume_job_matches(self, resume_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.*, j.employer, j.exact_title, j.location, j.city, j.country,
                       j.work_mode, j.employment_type, j.salary_min, j.salary_max,
                       j.salary_currency, j.salary_text, j.experience_text,
                       j.experience_min_months, j.experience_max_months,
                       j.posted_at, j.deadline, j.application_url, j.primary_source,
                       j.source_type, j.verification_status, j.last_verified_at,
                       j.verification_evidence_json, j.required_skills_json,
                       j.preferred_skills_json, j.education_req, j.grad_years_json,
                       j.description, j.is_demo
                FROM resume_job_matches m
                JOIN jobs j ON j.job_id = m.job_id
                WHERE m.resume_id = ? AND j.is_demo = 0
                ORDER BY m.match_score DESC
                """,
                (resume_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["breakdown"] = json.loads(d.pop("breakdown_json", "{}"))
            d["matched_skills"] = json.loads(d.pop("matched_skills_json", "[]"))
            d["missing_skills"] = json.loads(d.pop("missing_skills_json", "[]"))
            d["verification_evidence"] = json.loads(d.pop("verification_evidence_json", "{}"))
            d["required_skills"] = json.loads(d.pop("required_skills_json", "[]"))
            d["preferred_skills"] = json.loads(d.pop("preferred_skills_json", "[]"))
            d["grad_years"] = json.loads(d.pop("grad_years_json", "[]"))
            d["is_demo"] = bool(d.get("is_demo", 0))
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Saved Jobs & Application Tracker
    # ------------------------------------------------------------------
    def save_job(self, *, resume_id: str, job_id: str) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO saved_jobs (resume_id, job_id, created_at) VALUES (?, ?, ?)",
                (resume_id, job_id, now),
            )
            # Ensure tracker entry starts as SAVED if not yet present
            conn.execute(
                """
                INSERT OR IGNORE INTO job_applications (
                    application_id, resume_id, job_id, status, applied_at, notes, updated_at
                ) VALUES (?, ?, ?, 'SAVED', NULL, '', ?)
                """,
                (_new_id("app"), resume_id, job_id, now),
            )
        return {"saved": True, "resume_id": resume_id, "job_id": job_id, "created_at": now}

    def unsave_job(self, *, resume_id: str, job_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM saved_jobs WHERE resume_id = ? AND job_id = ?",
                (resume_id, job_id),
            )
            return cur.rowcount > 0

    def list_saved_jobs(self, resume_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.created_at AS saved_at, j.*
                FROM saved_jobs s
                JOIN jobs j ON j.job_id = s.job_id
                WHERE s.resume_id = ?
                ORDER BY s.created_at DESC
                """,
                (resume_id,),
            ).fetchall()
        return [
            {**self._decode_job_row(r), "saved_at": r["saved_at"]}
            for r in rows
        ]

    def upsert_job_application(
        self,
        *,
        resume_id: str,
        job_id: str,
        status: str,
        applied_at: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT application_id, applied_at FROM job_applications WHERE resume_id = ? AND job_id = ?",
                (resume_id, job_id),
            ).fetchone()
            app_id = existing["application_id"] if existing else _new_id("app")
            eff_applied = applied_at
            if eff_applied is None and status == "APPLIED":
                eff_applied = (existing["applied_at"] if existing else None) or now[:10]
            elif eff_applied is None and existing:
                eff_applied = existing["applied_at"]
            conn.execute(
                """
                INSERT INTO job_applications (
                    application_id, resume_id, job_id, status, applied_at, notes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(resume_id, job_id) DO UPDATE SET
                    status = excluded.status,
                    applied_at = excluded.applied_at,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (app_id, resume_id, job_id, status, eff_applied, notes, now),
            )
            row = conn.execute(
                "SELECT a.*, j.employer, j.exact_title, j.location, j.application_url, "
                "j.verification_status, j.last_verified_at, j.primary_source "
                "FROM job_applications a JOIN jobs j ON j.job_id = a.job_id "
                "WHERE a.application_id = ?",
                (app_id,),
            ).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def list_job_applications(
        self, *, resume_id: str, status: str | None = None
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status and status.upper() != "ALL":
                rows = conn.execute(
                    "SELECT a.*, j.employer, j.exact_title, j.location, j.application_url, "
                    "j.verification_status, j.last_verified_at, j.primary_source "
                    "FROM job_applications a JOIN jobs j ON j.job_id = a.job_id "
                    "WHERE a.resume_id = ? AND a.status = ? ORDER BY a.updated_at DESC",
                    (resume_id, status.upper()),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT a.*, j.employer, j.exact_title, j.location, j.application_url, "
                    "j.verification_status, j.last_verified_at, j.primary_source "
                    "FROM job_applications a JOIN jobs j ON j.job_id = a.job_id "
                    "WHERE a.resume_id = ? ORDER BY a.updated_at DESC",
                    (resume_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_job_application(self, *, resume_id: str, job_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM job_applications WHERE resume_id = ? AND job_id = ?",
                (resume_id, job_id),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Skill Gap Reports
    # ------------------------------------------------------------------
    def upsert_skill_gap_report(
        self, *, resume_id: str, job_id: str, report: dict[str, Any], provider: str
    ) -> dict[str, Any]:
        now = _utc_now()
        report_id = _new_id("gap")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO skill_gap_reports (
                    report_id, resume_id, job_id, report_json, provider, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(resume_id, job_id) DO UPDATE SET
                    report_json = excluded.report_json,
                    provider = excluded.provider,
                    created_at = excluded.created_at
                """,
                (report_id, resume_id, job_id, json.dumps(report), provider, now),
            )
        return self.get_skill_gap_report(resume_id=resume_id, job_id=job_id)  # type: ignore[return-value]

    def get_skill_gap_report(self, *, resume_id: str, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM skill_gap_reports WHERE resume_id = ? AND job_id = ?",
                (resume_id, job_id),
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["report"] = json.loads(item.pop("report_json", "{}"))
        return item
