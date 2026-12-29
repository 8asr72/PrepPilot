"""Resume parsing, skill/project/experience extraction, and tailored question generation."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any

from preppilot.config import Settings
from preppilot.db.sqlite_store import SQLiteStore
from preppilot.ingestion.pdf_extractor import clean_text, extract_plain_text
from preppilot.llm import prompts
from preppilot.llm.groq_client import GroqLLMClient

logger = logging.getLogger(__name__)

ALLOWED_RESUME_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

KNOWN_TECHNOLOGIES: tuple[str, ...] = (
    "Python", "Java", "C++", "C#", "C", "JavaScript", "TypeScript", "Go", "Rust",
    "SQL", "MySQL", "PostgreSQL", "SQLite", "MongoDB", "Redis", "Oracle",
    "Oracle Cloud Infrastructure", "MySQL Workbench", "Jupyter Notebook",
    "FastAPI", "Flask", "Django", "Spring Boot", "Node.js", "Express", "React", "Next.js", "Angular",
    "Streamlit", "Docker", "Kubernetes", "AWS", "Azure", "GCP", "Linux", "Git", "GitHub", "GitHub Actions",
    "PyTorch", "TensorFlow", "Keras", "Scikit-learn", "Pandas", "NumPy", "Matplotlib", "Seaborn",
    "OpenCV", "XGBoost", "LightGBM", "FAISS", "ChromaDB", "Pinecone", "Qdrant", "LangChain", "LlamaIndex",
    "Sentence Transformers", "HuggingFace", "DistilBERT", "BERT", "spaCy", "NLTK", "TF-IDF",
    "Logistic Regression", "Random Forest", "SVM", "ResNet-50", "EfficientNet-B3", "MobileNetV3-Large",
    "LSTM", "CNN", "RNN", "Transformers", "LLMs", "NLP", "RAG", "Cross-Encoder", "RRF", "BM25",
    "Hybrid Retrieval", "Groq API", "Vision OCR", "Whisper", "Speech-to-Text", "Text-to-Speech",
    "DBMS", "REST API", "GraphQL", "pytest", "VS Code", "Postman", "IoT",
    "Kafka", "RabbitMQ", "HTML", "CSS", "Tailwind", "PyMuPDF",
    "Chrome Extension", "DOM Manipulation",
)

# Alternate spellings normalized into canonical technology labels
TECH_ALIASES: dict[str, str] = {
    "fast api": "FastAPI",
    "large language models": "LLMs",
    "llm": "LLMs",
    "restful api": "REST API",
    "restful apis": "REST API",
    "rest apis": "REST API",
    "sentence transformer": "Sentence Transformers",
    "sentence-transformers": "Sentence Transformers",
    "cnns": "CNN",
    "convolutional neural network": "CNN",
    "convolutional neural networks": "CNN",
    "resnet": "ResNet-50",
    "efficientnet": "EfficientNet-B3",
    "mobilenet": "MobileNetV3-Large",
    "mobilenetv3": "MobileNetV3-Large",
    "retrieval-augmented generation": "RAG",
    "hybrid search": "Hybrid Retrieval",
    "cross-encoder reranking": "Cross-Encoder",
    "reciprocal rank fusion": "RRF",
    "scikit learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "spacy": "spaCy",
    "hugging face": "HuggingFace",
    "git & github": "GitHub",
    "groq": "Groq API",
    "internet of things": "IoT",
    "stt": "Speech-to-Text",
    "tts": "Text-to-Speech",
    "py.test": "pytest",
    "mysql (schema design": "MySQL",
    "normalization, transactions)": "DBMS",
}

CORE_SKILLS: tuple[str, ...] = (
    "Data Structures", "Algorithms", "DSA", "OOP", "OOPS", "Object-Oriented Programming",
    "System Design", "Database Design", "Schema Design", "Normalization", "Transactions",
    "Operating System", "Operating Systems", "Computer Networks", "Time and Space Complexity",
    "Data Analysis", "Data Preprocessing", "Exploratory Data Analysis", "Model Evaluation",
    "Regression", "Classification", "Stacking Ensemble", "Ensemble Learning", "Explainability",
    "Artificial Intelligence", "Generative AI", "Prompt Engineering", "Machine Learning",
    "Deep Learning", "Natural Language Processing", "Computer Vision",
    "Image Classification", "Vector Stores", "Semantic Search", "Information Retrieval",
    "Event-Driven Architecture", "Unit Testing", "CI/CD", "Agile", "Problem Solving",
    "Debugging", "API Development", "Cloud Computing", "Microservices", "Multithreading",
)

# Infer well-established umbrella skills directly evidenced by specific tools/projects.
_IMPLIED_CONCEPTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("PyTorch", "TensorFlow", "Keras", "ResNet-50", "EfficientNet-B3", "MobileNetV3-Large", "CNN", "LSTM", "RNN"), "Deep Learning"),
    (("ResNet-50", "EfficientNet-B3", "MobileNetV3-Large", "OpenCV", "image dataset", "multi-class image"), "Computer Vision"),
    (("DistilBERT", "BERT", "spaCy", "NLTK", "TF-IDF", "NLP", "misinformation"), "Natural Language Processing"),
    (("RAG", "FAISS", "BM25", "Cross-Encoder", "Sentence Transformers", "RRF", "Hybrid Retrieval"), "Information Retrieval"),
    (("pytest",), "Unit Testing"),
    (("FastAPI", "Flask", "Django", "Spring Boot", "REST API"), "API Development"),
    (("Data Structures", "Algorithms"), "DSA"),
)

_NON_NAME_HEADINGS = (
    "career objective",
    "objective",
    "summary",
    "professional summary",
    "profile",
    "about",
    "about me",
    "education",
    "education qualifications",
    "educational qualifications",
    "technical skills",
    "skills",
    "projects",
    "technical projects",
    "experience",
    "work experience",
    "certifications",
    "achievements",
    "resume",
    "curriculum vitae",
)

_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•▪◦●■\uf0b7\uf0a7\uf0d8])\s*")
_EDU_HEADER_RE = re.compile(
    r"(s\.?\s*no|qualification|institute|board\s*/|gpa\s*/\s*percentage|^university$)",
    re.IGNORECASE,
)


def _sanitize_name(name: str) -> str:
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "resume.pdf"


def _detect_section(line: str) -> str | None:
    norm = re.sub(r"[:\s-]+$", "", line.strip()).lower()
    if len(norm) > 48:
        return None
    if re.match(r"^(education|educational qualifications|education qualifications|academic background|academic qualifications)$", norm):
        return "education"
    if re.match(r"^(projects|technical projects|academic projects|personal projects|key projects|major projects|selected projects|software projects)$", norm):
        return "projects"
    if re.match(r"^(experience|work experience|internships|internship experience|employment|professional experience)$", norm):
        return "experience"
    if re.match(r"^(certifications|certificates|licenses|licenses and certifications|courses and certifications)$", norm):
        return "certifications"
    if re.match(r"^(achievements|academic achievements|honors|awards|accomplishments|honors and awards)$", norm):
        return "achievements"
    if re.match(r"^(career objective|objective|summary|professional summary|profile|skills|technical skills|strengths|hobbies|declaration|publications|languages|co-curricular|extra-curricular|interests)$", norm):
        return "other"
    return None


def _match_techs(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    seen: set[str] = set()
    for tech in KNOWN_TECHNOLOGIES:
        if tech == "C":
            matched = bool(
                re.search(
                    r"(?<![A-Za-z0-9+])C(?:\s*[,;/)]|\s+programming|\s+language|\s+and\s+C\+\+|\s*$)",
                    text,
                )
            )
        else:
            pattern = rf"(?<![A-Za-z0-9]){re.escape(tech.lower())}(?![A-Za-z0-9])"
            matched = bool(re.search(pattern, lower))
        if matched and tech not in seen:
            found.append(tech)
            seen.add(tech)
    for alias, canonical in TECH_ALIASES.items():
        pattern = rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])"
        if re.search(pattern, lower) and canonical not in seen:
            found.append(canonical)
            seen.add(canonical)
    return found


def _extract_candidate_name(lines: list[str]) -> str:
    if not lines:
        return ""
    first = lines[0].strip()
    low = re.sub(r"[:\s-]+$", "", first).lower()
    if low in _NON_NAME_HEADINGS or _detect_section(first) is not None:
        return ""
    if 1 <= len(first.split()) <= 5 and "@" not in first and not any(ch.isdigit() for ch in first):
        return first
    return ""


def _parse_bullets(lines: list[str]) -> list[str]:
    items: list[str] = []
    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        if _BULLET_PREFIX_RE.match(ln):
            body = _BULLET_PREFIX_RE.sub("", ln).strip()
            if body:
                items.append(body)
        elif items:
            # Join wrapped continuation lines cleanly
            items[-1] = (items[-1] + " " + ln).strip()
        elif not re.match(r"^(academic|co-curricular|extra-curricular):?$", ln, re.IGNORECASE):
            items.append(ln)
    return items


def _parse_projects(lines: list[str], known_techs: list[str]) -> list[dict[str, Any]]:
    projects: list[dict[str, Any]] = []
    in_bullet = False
    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        if _BULLET_PREFIX_RE.match(ln):
            body = _BULLET_PREFIX_RE.sub("", ln).strip()
            if projects and body:
                projects[-1]["summary"] = (projects[-1]["summary"] + " " + body).strip()
            in_bullet = True
            continue
        # Continuation line of a wrapped bullet (starts lowercase, punctuation, or immediately follows non-terminal bullet)
        if projects and in_bullet and (
            ln[0].islower()
            or not projects[-1]["summary"].endswith((".", "!", "?"))
            or len(ln.split()) > 10
        ):
            projects[-1]["summary"] = (projects[-1]["summary"] + " " + ln).strip()
            continue
        if len(ln) <= 105:
            projects.append({"name": ln, "summary": "", "tech_stack": []})
            in_bullet = False
        elif projects:
            projects[-1]["summary"] = (projects[-1]["summary"] + " " + ln).strip()

    for proj in projects:
        combined = f"{proj['name']} {proj['summary']}"
        proj["tech_stack"] = [t for t in _match_techs(combined) if t in known_techs or True]
    return projects[:8]


def _parse_experience(lines: list[str]) -> list[dict[str, Any]]:
    experience: list[dict[str, Any]] = []
    in_bullet = False
    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        if _BULLET_PREFIX_RE.match(ln):
            body = _BULLET_PREFIX_RE.sub("", ln).strip()
            if experience and body:
                experience[-1]["highlights"].append(body)
            in_bullet = True
            continue
        if experience and in_bullet and (
            ln[0].islower()
            or (
                experience[-1]["highlights"]
                and not experience[-1]["highlights"][-1].endswith((".", "!", "?"))
            )
        ):
            if experience[-1]["highlights"]:
                experience[-1]["highlights"][-1] = (
                    experience[-1]["highlights"][-1] + " " + ln
                ).strip()
            continue
        if len(ln) <= 105:
            if "|" in ln:
                left_part, right_part = [p.strip() for p in ln.split("|", 1)]
                experience.append({"role": left_part, "organization": right_part, "highlights": []})
            else:
                experience.append({"role": ln, "organization": "", "highlights": []})
            in_bullet = False
        elif experience:
            experience[-1]["highlights"].append(ln)
    return experience[:6]


def _parse_education(lines: list[str]) -> str:
    filtered = [ln for ln in lines if not _EDU_HEADER_RE.search(ln)]
    merged: list[str] = []
    for ln in filtered:
        # Join wrapped degree rows when a line does not start with a row index or degree token
        if merged and not re.match(r"^(\d+\s|b\.?\s*tech|b\.?e\b|m\.?\s*tech|m\.?sc|b\.?sc|intermediate|ssc|10th|12th)", ln, re.IGNORECASE):
            merged[-1] = (merged[-1] + " " + ln).strip()
        else:
            merged.append(ln.strip())
    return " | ".join(merged[:3])


def _heuristic_extract_resume(
    text: str, *, extraction_error: str | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deterministic regex/section-based fallback extractor when Groq API is offline or fails."""
    normalized_text = clean_text(text)
    has_image_header = "[Header banner image text]" in normalized_text
    lines = [
        ln.strip()
        for ln in normalized_text.splitlines()
        if ln.strip() and ln.strip() != "[Header banner image text]"
    ]
    candidate_name = _extract_candidate_name(lines)

    found_techs = _match_techs(normalized_text)
    lower = normalized_text.lower()
    found_skills: list[str] = []
    seen_skills: set[str] = set()
    for sk in CORE_SKILLS:
        pattern = rf"(?<![A-Za-z0-9]){re.escape(sk.lower())}(?![A-Za-z0-9])"
        if re.search(pattern, lower):
            canon = "OOP" if sk == "OOPS" else ("Operating Systems" if sk == "Operating System" else sk)
            if canon not in seen_skills:
                found_skills.append(canon)
                seen_skills.add(canon)

    # Add strongly evidenced umbrella concepts (e.g. ResNet/PyTorch -> Deep Learning, Computer Vision)
    tech_set_low = {t.lower() for t in found_techs}
    for triggers, umbrella in _IMPLIED_CONCEPTS:
        if umbrella not in seen_skills and any(
            tr.lower() in tech_set_low or tr.lower() in lower for tr in triggers
        ):
            found_skills.append(umbrella)
            seen_skills.add(umbrella)

    sections: dict[str, list[str]] = {
        "education": [],
        "projects": [],
        "experience": [],
        "certifications": [],
        "achievements": [],
    }
    current: str | None = None
    for ln in lines:
        detected = _detect_section(ln)
        if detected is not None:
            current = None if detected == "other" else detected
            continue
        if current:
            sections[current].append(ln)

    projects = _parse_projects(sections["projects"], found_techs)
    experience = _parse_experience(sections["experience"])
    certifications = _parse_bullets(sections["certifications"])
    achievements = _parse_bullets(sections["achievements"])
    education = _parse_education(sections["education"])

    # Promote internship items written under Certifications into Experience as well
    for cert in certifications:
        if "intern" in cert.lower() and not any(cert[:30].lower() in e["role"].lower() for e in experience):
            experience.append({"role": cert, "organization": "", "highlights": []})

    parsed: dict[str, Any] = {
        "candidate_name": candidate_name,
        "education": education,
        "skills": found_skills or found_techs[:8],
        "technologies": found_techs,
        "projects": projects,
        "experience": experience,
        "certifications": certifications[:8],
        "achievements": achievements[:8],
        "has_image_header": has_image_header,
        "extraction_provider": "offline_heuristic",
    }
    if extraction_error:
        parsed["extraction_error"] = extraction_error

    questions: list[dict[str, Any]] = []
    for proj in projects[:2]:
        name = proj["name"]
        questions.append(
            {
                "question": f"Walk through the architecture of '{name}'. What was your biggest technical challenge or bottleneck, and how did you solve it?",
                "topic": f"Project: {name}",
                "difficulty": "intermediate",
                "rationale": "Tests ownership, design decisions, and trade-off thinking.",
            }
        )
    for exp in experience[:1]:
        questions.append(
            {
                "question": f"Regarding '{exp['role'][:90]}', describe one technical problem you solved and how you validated your solution.",
                "topic": "Experience",
                "difficulty": "advanced",
                "rationale": "Assesses real-world engineering impact and verification discipline.",
            }
        )
    for tech in found_techs[:5]:
        questions.append(
            {
                "question": f"You listed {tech} on your resume. Explain a core internal concept of {tech} and how you applied it in a project.",
                "topic": tech,
                "difficulty": "intermediate",
                "rationale": f"Evaluates depth on claimed technology: {tech}.",
            }
        )
    if not questions:
        questions.append(
            {
                "question": "Walk me through your strongest technical project, its data flow, and one design trade-off you made.",
                "topic": "Projects",
                "difficulty": "beginner",
                "rationale": "Baseline technical resume walkthrough.",
            }
        )

    return parsed, questions[:8]


class ResumeAnalyzer:
    """Ingests resumes, extracts structured profiles, and creates tailored questions."""

    def __init__(
        self,
        settings: Settings,
        store: SQLiteStore,
        llm: GroqLLMClient,
    ) -> None:
        self.settings = settings
        self.store = store
        self.llm = llm

    def _run_extraction(self, raw_text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        extraction_error: str | None = None
        if self.llm.is_configured:
            try:
                data, resp = self.llm.generate_json(
                    prompt=prompts.build_resume_extraction_prompt(raw_text),
                    max_tokens=3500,
                )
                if data:
                    questions = [
                        q
                        for q in data.pop("resume_questions", [])
                        if isinstance(q, dict) and q.get("question")
                    ]
                    data.setdefault("certifications", [])
                    data.setdefault("achievements", [])
                    data["extraction_provider"] = resp.provider
                    return data, questions
                extraction_error = "Groq returned an empty or non-JSON response."
            except Exception as exc:
                extraction_error = str(exc)
                logger.warning("Groq resume extraction failed; using heuristic: %s", exc)
        return _heuristic_extract_resume(raw_text, extraction_error=extraction_error)

    def analyze_bytes(self, *, filename: str, content: bytes) -> dict[str, Any]:
        if not content:
            raise ValueError("Uploaded resume is empty.")
        safe_name = _sanitize_name(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_RESUME_EXTENSIONS:
            raise ValueError(
                f"Unsupported resume format '{ext}'. Supported: {', '.join(sorted(ALLOWED_RESUME_EXTENSIONS))}"
            )

        resume_id = f"res_{uuid.uuid4().hex[:10]}"
        saved_path = self.settings.resumes_dir / f"{resume_id}_{safe_name}"
        saved_path.write_bytes(content)

        try:
            transcriber = (
                (
                    lambda img_bytes, mime, hint: self.llm.transcribe_image(
                        img_bytes, mime_type=mime, context_hint=hint
                    ).text
                )
                if self.llm.is_configured
                else None
            )
            raw_text = extract_plain_text(saved_path, vision_transcriber=transcriber)
            if not raw_text:
                raise ValueError("Could not extract readable text from resume.")

            parsed, questions = self._run_extraction(raw_text)
            return self.store.create_resume(
                resume_id=resume_id,
                filename=safe_name,
                file_path=str(saved_path),
                raw_text=raw_text,
                parsed=parsed,
                generated_questions=questions,
            )
        except Exception:
            if saved_path.exists():
                saved_path.unlink(missing_ok=True)
            raise

    def reanalyze_resume(self, resume_id: str) -> dict[str, Any]:
        """Re-extract and re-analyze an already uploaded resume using the current LLM/parser."""
        existing = self.store.get_resume(resume_id)
        if not existing:
            raise KeyError(f"Resume not found: {resume_id}")

        path = Path(existing["file_path"])
        transcriber = (
            (
                lambda img_bytes, mime, hint: self.llm.transcribe_image(
                    img_bytes, mime_type=mime, context_hint=hint
                ).text
            )
            if self.llm.is_configured
            else None
        )
        raw_text = (
            extract_plain_text(path, vision_transcriber=transcriber)
            if path.exists()
            else clean_text(existing["raw_text"])
        )
        parsed, questions = self._run_extraction(raw_text)
        updated = self.store.update_resume(
            resume_id=resume_id,
            raw_text=raw_text,
            parsed=parsed,
            generated_questions=questions,
        )
        assert updated is not None
        return updated
