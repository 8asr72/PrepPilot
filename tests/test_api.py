"""End-to-end FastAPI TestClient verification across all PrepPilot endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from preppilot.api.main import create_app
from preppilot.api.state import AppContainer


def test_api_end_to_end(container: AppContainer) -> None:
    app = create_app(container)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        models_resp = client.get("/api/config/models")
        assert models_resp.status_code == 200
        assert "openai/gpt-oss-120b" in models_resp.json()["models"]

        # Upload a text document
        up = client.post(
            "/api/documents/upload",
            files={"file": ("notes_sql.txt", b"SQL window functions like RANK and DENSE_RANK compute over partitions without collapsing rows.")},
            data={"subject": "SQL", "chunking_strategy": "recursive", "chunk_size": "400", "chunk_overlap": "50"},
        )
        assert up.status_code == 200
        doc_id = up.json()["doc_id"]

        # List & chunks
        docs = client.get("/api/documents").json()
        assert len(docs["documents"]) == 1
        chunks = client.get(f"/api/documents/{doc_id}/chunks").json()
        assert len(chunks["chunks"]) >= 1

        # Search
        s_resp = client.post(
            "/api/retrieval/search",
            json={"query": "DENSE_RANK window functions", "mode": "hybrid_rrf_rerank", "top_k": 3},
        )
        assert s_resp.status_code == 200
        assert len(s_resp.json()["results"]) >= 1

        # Chat ask
        ask = client.post(
            "/api/chat/ask",
            json={"question": "How does DENSE_RANK work in SQL?", "mode": "hybrid_rrf_rerank", "top_k": 3},
        )
        assert ask.status_code == 200
        assert ask.json()["citations"]

        # Study endpoints
        assert client.post(f"/api/study/summarize/{doc_id}").status_code == 200
        assert client.post("/api/study/questions", json={"topic": "SQL window functions", "count": 2}).status_code == 200
        assert client.post("/api/study/exercises", json={"topic": "SQL", "count": 2}).status_code == 200
        assert client.post("/api/study/related-topics", json={"topic": "SQL", "subject": "SQL"}).status_code == 200

        # Resume & mock interview
        r_up = client.post(
            "/api/resumes/upload",
            files={"file": ("cv.txt", b"Ananya\nSkills\nPython, SQL, FastAPI\nProjects\nPrepPilot\n- RAG app")},
        )
        assert r_up.status_code == 200
        iv = client.post(
            "/api/mock-interviews",
            json={"mode": "subject", "subject": "DBMS", "difficulty": "beginner", "num_questions": 1},
        ).json()
        turn_id = iv["turns"][0]["turn_id"]
        sub = client.post(
            f"/api/mock-interviews/{iv['interview_id']}/answer",
            json={"turn_id": turn_id, "user_answer": "ACID stands for Atomicity, Consistency, Isolation, and Durability, for example using WAL logs."},
        )
        assert sub.status_code == 200
        assert sub.json()["interview"]["status"] == "completed"
        assert client.get("/api/mock-interviews/progress").status_code == 200

        # Evaluation run
        ev = client.post(
            "/api/evaluation/run",
            json={"name": "API Eval", "top_k": 3, "modes": ["vector_only", "hybrid_rrf_rerank"]},
        )
        assert ev.status_code == 200
        assert len(client.get("/api/evaluation/runs").json()["runs"]) == 1
