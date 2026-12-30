# PrepPilot — AI-Powered Technical Interview Preparation & RAG Platform

PrepPilot is a modular, end-to-end Retrieval-Augmented Generation (RAG) and mock interview platform designed for campus placements and technical interviews across **DBMS, OS, CN, DSA, Java, Python, SQL, System Design, General**, and extensible subjects.

## Architecture

```mermaid
flowchart LR
    FILES["Study Files / Resumes (PDF, Office, Data, Images, Audio/Video, ZIP)"] --> ING["Multimodal Extractor + Cleaner (Local / Vision OCR / Whisper)"]
    ING --> CHK["Fixed / Recursive Chunker + Overlap"]
    CHK --> DB[("SQLite Metadata, Memory & Search Stats")]
    CHK --> EMB["Sentence Transformers"]
    CHK --> BM25["BM25Okapi Index"]
    EMB --> FAISS["FAISS IndexFlatIP (Cosine)"]
    Q["Student Query + Chat History"] --> RW["Follow-up Rewriter"]
    RW --> RET["Hybrid Retriever"]
    FAISS --> RRF["Reciprocal Rank Fusion (RRF)"]
    BM25 --> RRF
    RRF --> CE["Cross-Encoder Reranker"]
    CE --> EXP["Short-Chunk Expansion"]
    EXP --> RAG["Grounded RAG + Groq API (+ Optional General AI Fallback)"]
    AC["Prefix Trie Autocomplete + LRU Cache"] <--> API
    RAG --> API["FastAPI Backend"]
    API <--> UI["Streamlit Frontend (incl. CCv2 Search Bar)"]
    API <--> DB
    API --> MOCK["Resume Analyzer & Mock Interview Rubric"]
    API --> EVAL["Evaluation (P@K, R@K, MRR, RAGAS, Latency)"]
```

## Quick Start (Windows PowerShell)

1. Copy `.env.example` to `.env` and optionally add your Groq API key (`GROQ_API_KEY`).
   *(You can also configure the API key, chat model, and vision model at runtime inside the sidebar **Settings** expander. Without a key, PrepPilot runs transparently in grounded **Offline Extractive Mode** for text-based documents; Vision OCR, Whisper transcription, and General AI fallback require `GROQ_API_KEY`.)*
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
4. Open the **Settings** expander in the sidebar and click **Load sample documents** to generate and index sample PDFs for the 7 core subjects (`DBMS`, `OS`, `CN`, `DSA`, `Java`, `Python`, and `SQL`).
   *(A sample resume PDF is also generated and can be loaded from the **Resume and mock interview** page.)*

### UI Views

- **Study chat** — Conversational RAG with Prefix Trie autocomplete, retrieval-mode selector, explanation styles, and optional **General AI** fallback toggle
- **Knowledge base** — Multimodal file upload (with optional password for encrypted PDFs), chunking controls, and indexed document management
- **Study lab** — Interview question generator, exercises, document summaries, and related-topic suggestions
- **Resume and mock interview** — Resume parsing/re-analysis, tailored mock interviews, rubric feedback, and progress tracking
- **Retrieval inspector** — Side-by-side comparison of Vector, BM25, RRF, and Cross-Encoder results
- **Evaluation** — Precision@K, Recall@K, MRR, latency, and optional RAGAS / proxy faithfulness & relevancy benchmarks
- **Overview** — System status, subject coverage charts, and latest benchmark snapshot

## Supported Ingestion Formats

- **Local extraction:** PDF (including password-protected), `DOCX`, `PPTX`, `XLSX`, `TXT`, `MD`, `CSV`, `TSV`, `JSON`, `HTML`/`HTM`
- **Groq Vision OCR (`qwen/qwen3.8-27b` default):** Scanned or handwritten PDFs, embedded Office images, and standalone images (`PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`, `TIF`, `TIFF`) with batched page transcription and retry/backoff
- **Groq Whisper (`whisper-large-v3-turbo` default):** Audio/video files up to 25 MB (`MP3`, `WAV`, `M4A`, `OGG`, `FLAC`, `WEBM`, `MP4`)
- **Archives:** `ZIP` bundles unpacked safely (up to 25 files, 50 MB uncompressed)

## Optional RAGAS Extras

Core PrepPilot does not depend on LangChain. To enable optional LLM-judged RAGAS evaluation (pulls `ragas`, `datasets`, `langchain-groq`, and `langchain-community`):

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
| A. Problem Statement & Core Stack | 1–10 | Grounded RAG platform with weak-area detection and 9 default extensible subjects |
| B. Centralized Knowledge Base | 11–20 | [preppilot/ingestion](preppilot/ingestion), [preppilot/config.py](preppilot/config.py), `[Source N]` + page citations |
| C. Ingestion & Preprocessing | 21–30 | Multimodal extraction (PyMuPDF incl. encrypted PDFs, Office, data files, Vision OCR, Whisper audio/video, safe ZIP), cleaning, fixed & recursive chunking with overlap + metadata |
| D. Embeddings & Vector DB | 31–40 | `SentenceTransformer` (`all-MiniLM-L6-v2`) + `FAISS IndexFlatIP` (L2 cosine) |
| E. Advanced Retrieval | 41–50 | `BM25Okapi` + FAISS + RRF (`k=60`) + `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| F. GenAI & RAG Pipeline | 51–60 | Structured grounded prompt, Groq SDK (`openai/gpt-oss-120b` default, retry/backoff), short-chunk expansion, abstention guard, inline citations, optional labeled General AI fallback |
| G. Conversational Intelligence | 61–70 | SQLite memory, query rewriting, Prefix Trie autocomplete + LRU cache (`/api/chat/suggestions`, CCv2 search bar), Q-gen (3 levels), exercises, summaries, related topics |
| H. Resume & Mock Interviews | 71–80 | Resume parser (PDF/DOCX/TXT/MD in backend; PDF/DOCX/TXT in UI uploader) with Vision OCR & re-analysis endpoint, tailored Qs, 3-criterion rubric (`technical_correctness`, `completeness`, `clarity`), weak areas, trend chart |
| I. Evaluation & Deployment | 81–90 | Precision@K, Recall@K, MRR, latency, RAGAS (+ local proxy), FastAPI, Streamlit, SQLite |
| J. Modularity & Outcome | 91–100 | Clean DI container (`AppContainer`), extensible subjects/models (live `/api/config/models` discovery), automated tests |

## Project Layout

- `preppilot/config.py` — Pydantic runtime settings (LLM/Vision/Audio models, chunking, retrieval, 9 default subjects)
- `preppilot/db/sqlite_store.py` — SQLite schema & CRUD (`documents`, `chunks`, `chat_sessions`, `chat_messages`, `resumes`, `mock_interviews`, `mock_turns`, `evaluation_runs`, `search_stats`)
- `preppilot/ingestion/` — Multimodal extraction (`pdf_extractor.py`), fixed & recursive chunkers (`chunker.py`), ingestion pipeline (`pipeline.py`)
- `preppilot/retrieval/` — Sentence Transformers, FAISS, BM25, RRF, Cross-Encoder, Hybrid Retriever
- `preppilot/llm/` — Groq API client (chat, Vision OCR, Whisper audio, retry/backoff, model listing) and grounded/general prompts
- `preppilot/rag/` — Conversational RAG pipeline (`pipeline.py`, incl. short-chunk expansion & optional General AI fallback), Prefix Trie autocomplete (`autocomplete.py`), and Study Assistant (`study_assistant.py`)
- `preppilot/interview/` — Resume Analyzer (with Vision OCR & re-analysis) and Mock Interview engine
- `preppilot/evaluation/` — Precision@K, Recall@K, MRR, latency, RAGAS (+ proxy), vector vs hybrid benchmark
- `preppilot/api/` — FastAPI app (incl. `/api/config/models`, `/api/chat/suggestions`, `/api/resumes/{resume_id}/reanalyze`), Pydantic schemas, DI container (`state.py`)
- `frontend/` — Streamlit UI (`app.py`), Job Discovery workspace (`job_discovery.py`), API client (`api_client.py`), and Custom Component v2 autocomplete search bar (`search_bar.py`)
- `scripts/` — Sample PDF generator (`seed_samples.py`) & CLI evaluation runner (`run_evaluation.py`)
- `tests/` — Pytest suite (`test_api.py`, `test_autocomplete.py`, `test_evaluation.py`, `test_ingestion.py`, `test_job_intelligence.py`, `test_rag_and_study.py`, `test_resume_and_mock.py`, `test_resume_review_and_jobs.py`, `test_retrieval.py`)

## Job Discovery, Resume Matching & Career Intelligence

PrepPilot includes a modular extension (`preppilot/jobs/`) integrated under **Resume and mock interview → Role match & live jobs**:

```mermaid
flowchart LR
    RES["Resume (PDF/DOCX/TXT)"] --> PROF["CandidateProfile (Cached & Editable, PII-minimized)"]
    SRC["Async Adapters (JSearch, Greenhouse, Lever, Ashby, Arbeitnow, Remotive, Optional Groq Web)"] --> NORM["Normalizer + Multi-Signal Deduplicator"]
    NORM --> VER["JobVerifier (ATS APIs + HTML Content/Redirect Checks)"]
    PROF --> ELIG["Deterministic EligibilityEngine"]
    VER --> ELIG
    ELIG --> HYB["HybridJobMatcher (FAISS + BM25 + RRF + Cross-Encoder)"]
    HYB --> SECA["Top 5 Best Resume Matches"]
    VER --> SECB["Top 10 Active Opportunities (VERIFIED_OPEN only)"]
    SECA --> TRK["Saved Jobs, Application Tracker, Skill Gap & Job Interview Prep"]
```

### Supported Job Sources & Environment Variables

Copy `.env.example` to `.env` and configure only what you need (no real API keys are hardcoded; unconfigured sources are cleanly disabled and surfaced in the UI):

| Variable | Purpose | Required? |
| --- | --- | --- |
| `JSEARCH_API_KEY` / `JSEARCH_HOST` | RapidAPI JSearch broad India & global job aggregation | Optional (adapter disables gracefully if blank) |
| `GREENHOUSE_BOARD_SLUGS` | Extra comma-separated `Company:slug` Greenhouse public boards | Optional (20 curated public boards included) |
| `LEVER_BOARD_SLUGS` | Extra comma-separated `Company:slug` Lever public boards | Optional (curated boards included) |
| `ASHBY_BOARD_SLUGS` | Extra comma-separated `Company:slug` Ashby public boards | Optional (curated boards included) |
| `GROQ_API_KEY` | Enables optional Groq `browser_search`, richer skill-gap tips, and tailored interview questions | Optional (deterministic fallbacks always work) |
| `JOB_CACHE_TTL_MINUTES` / `JOB_VERIFICATION_TTL_MINUTES` | Discovery cache and availability recheck TTLs (default `30` / `60` min) | Optional |
| `JOB_WEIGHT_SKILLS`, `JOB_WEIGHT_SEMANTIC`, `JOB_WEIGHT_PROJECTS`, `JOB_WEIGHT_EDUCATION`, `JOB_WEIGHT_LOCATION` | Starting-point match weights (`0.35 / 0.25 / 0.20 / 0.10 / 0.10`) | Optional |

### How Verification & Scoring Work

- **Verification (`VERIFIED_OPEN` / `NEEDS_RECHECK` / `CLOSED`):** Does **not** rely on bare HTTP `200`. Uses source-specific Greenhouse/Lever/Ashby API verification where available, and HTML checks verifying redirect domain/path, explicit closed phrases, title match, and application controls. Only `VERIFIED_OPEN` vacancies enter **Top 10 Active Job Opportunities** (if fewer than 10 qualify, fewer than 10 are shown). Every check records its exact UTC timestamp in `job_verification_history`.
- **Eligibility (`ELIGIBLE` / `POTENTIALLY_ELIGIBLE` / `NOT_ELIGIBLE`):** Evaluated deterministically for degree, specialization, graduation year, experience months, internship suitability, work authorization, and location. Missing information yields `POTENTIALLY_ELIGIBLE` with explicit evidence; LLM output never overrides hard mandatory checks.
- **Resume Match % (Estimated Relevance Score):** Weighted starting point (`35%` required/preferred skill relevance with evidence strength discounting passing mentions, `25%` cached semantic cosine similarity + Cross-Encoder shortlist score, `20%` project/experience relevance, `10%` education/graduation alignment, `10%` location/work mode). Failed mandatory requirements cap scores and remain prominently flagged. This score is an **estimated relevance score**, **not** a calibrated probability of shortlisting, selection, or receiving an offer.

### Database Tables Added (SQLite, Idempotent)

`candidate_profiles`, `jobs`, `job_sources`, `job_verification_history`, `resume_job_matches`, `saved_jobs`, `job_applications`, and `skill_gap_reports` — canonical jobs are stored once and linked by `job_id` across resumes.

### Running Tests & Known Limitations

```powershell
.\.venv\Scripts\pytest.exe -v
```

- External APIs (`JSearch`, `Greenhouse`, `Lever`, `Ashby`, `Arbeitnow`, `Remotive`, and Groq web search) require internet access (and API keys for JSearch / Groq).
- JS-only SPA career pages that return HTTP `200` without static apply controls or ATS APIs are conservatively marked `NEEDS_RECHECK` rather than falsely assumed open.
- Starting-point match weights are configurable and validated against unit benchmarks; they should be recalibrated if you collect larger labelled hiring datasets.
- Demo vacancies are never inserted into live sections.
