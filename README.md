# PrepPilot — AI-Powered Technical Interview Preparation & RAG Platform

PrepPilot is a modular, end-to-end Retrieval-Augmented Generation (RAG) and mock interview platform designed for campus placements and technical interviews across **DBMS, OS, CN, DSA, Java, Python, SQL**, and extensible subjects.

## Architecture

```mermaid
flowchart LR
    PDF["Study PDFs / Resumes"] --> ING["PyMuPDF Extractor + Cleaner"]
    ING --> CHK["Fixed / Recursive Chunker + Overlap"]
    CHK --> DB[("SQLite Metadata & Memory")]
    CHK --> EMB["Sentence Transformers"]
    CHK --> BM25["BM25Okapi Index"]
    EMB --> FAISS["FAISS IndexFlatIP (Cosine)"]
    Q["Student Query + Chat History"] --> RW["Follow-up Query Rewriter"]
    RW --> RET["Hybrid Retriever"]
    FAISS --> RRF["Reciprocal Rank Fusion (RRF)"]
    BM25 --> RRF
    RRF --> CE["Cross-Encoder Reranker"]
    CE --> RAG["Grounded RAG Prompt + Groq API"]
    RAG --> UI["Streamlit Frontend"]
    UI <--> API["FastAPI Backend"]
    API <--> DB
    API --> MOCK["Resume Analyzer & Mock Interview Rubric"]
    API --> EVAL["Evaluation (P@K, R@K, MRR, RAGAS, Latency)"]
```

## Quick Start (Windows PowerShell)

1. Copy `.env.example` to `.env` and optionally add your Groq API key (`GROQ_API_KEY`).
   *(Without a key, PrepPilot runs transparently in grounded **Offline Extractive Mode** so you can still ingest PDFs, compare retrieval stages, run mock interviews, and benchmark metrics.)*
2. Start the FastAPI backend (Terminal 1):
   ```powershell
   .\run_backend.ps1
   ```
   API docs available at `http://127.0.0.1:8000/docs`.
3. Start the Streamlit frontend (Terminal 2):
   ```powershell
   .\run_frontend.ps1
   ```
   Open `http://127.0.0.1:8501`.
4. Click **Load Sample Docs (7 Subjects)** in the sidebar to generate and index sample PDFs for DBMS, OS, CN, DSA, Java, Python, and SQL.

## Optional RAGAS Extras

```powershell
.\.venv\Scripts\pip.exe install -r requirements-eval.txt
```

## Running Tests & CLI Benchmark

```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe -m scripts.run_evaluation
```

## 100-Point Specification Coverage

| Section | Points | Implementation |
| --- | --- | --- |
| A. Problem Statement & Core Stack | 1–10 | Grounded RAG platform with weak-area detection and organized subjects |
| B. Centralized Knowledge Base | 11–20 | [preppilot/ingestion](preppilot/ingestion), [preppilot/config.py](preppilot/config.py), `[Source N]` + page citations |
| C. Ingestion & Preprocessing | 21–30 | PyMuPDF (`fitz`), cleaning, fixed & recursive chunking with overlap + metadata |
| D. Embeddings & Vector DB | 31–40 | `SentenceTransformer` (`all-MiniLM-L6-v2`) + `FAISS IndexFlatIP` (L2 cosine) |
| E. Advanced Retrieval | 41–50 | `BM25Okapi` + FAISS + RRF (`k=60`) + `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) |
| F. GenAI & RAG Pipeline | 51–60 | Structured grounded prompt, Groq SDK, abstention guard, inline citations |
| G. Conversational Intelligence | 61–70 | SQLite memory, query rewriting, Q-gen (3 levels), exercises, summaries, related topics |
| H. Resume & Mock Interviews | 71–80 | PDF/DOCX/TXT resume parser, tailored Qs, 3-criterion rubric, weak areas, trend chart |
| I. Evaluation & Deployment | 81–90 | Precision@K, Recall@K, MRR, latency, RAGAS (+ proxy), FastAPI, Streamlit, SQLite |
| J. Modularity & Outcome | 91–100 | Clean DI container (`AppContainer`), extensible subjects/models, automated tests |

## Project Layout

- `preppilot/config.py` — Pydantic runtime settings
- `preppilot/db/sqlite_store.py` — SQLite schema & CRUD
- `preppilot/ingestion/` — PyMuPDF/DOCX/TXT extraction, cleaning, fixed & recursive chunkers
- `preppilot/retrieval/` — Sentence Transformers, FAISS, BM25, RRF, Cross-Encoder, Hybrid Retriever
- `preppilot/llm/` — Groq API client and grounded prompt templates
- `preppilot/rag/` — Conversational RAG pipeline & Study Assistant
- `preppilot/interview/` — Resume Analyzer & Mock Interview engine
- `preppilot/evaluation/` — Precision@K, Recall@K, MRR, latency, RAGAS, vector vs hybrid benchmark
- `preppilot/api/` — FastAPI app, Pydantic schemas, DI container
- `frontend/` — Streamlit UI and API client
- `scripts/` — Sample PDF generator & CLI evaluation runner
- `tests/` — Pytest test suite covering every subsystem
