"""Resume parsing, skill/project/experience extraction, and tailored question generation."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any

from preppilot.config import Settings
from preppilot.db.sqlite_store import SQLiteStore
from preppilot.ingestion.pdf_extractor import extract_plain_text
from preppilot.llm import prompts
from preppilot.llm.groq_client import GroqLLMClient

logger = logging.getLogger(__name__)

ALLOWED_RESUME_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

KNOWN_TECHNOLOGIES: tuple[str, ...] = (
    "Python", "Java", "C++", "C#", "C", "JavaScript", "TypeScript", "Go", "Rust",
    "SQL", "MySQL", "PostgreSQL", "SQLite", "MongoDB", "Redis", "Oracle",
    "FastAPI", "Flask", "Django", "Spring Boot", "Node.js", "Express", "React", "Next.js", "Angular",
    "Streamlit", "Docker", "Kubernetes", "AWS", "Azure", "GCP", "Linux", "Git", "GitHub Actions",
    "PyTorch", "TensorFlow", "Scikit-learn", "Pandas", "NumPy", "FAISS", "LangChain",
    "Sentence Transformers", "HuggingFace", "NLP", "RAG", "DBMS", "REST API", "GraphQL",
    "Kafka", "RabbitMQ", "HTML", "CSS", "Tailwind", "PyMuPDF", "BM25",
)

CORE_SKILLS: tuple[str, ...] = (
    "Data Structures", "Algorithms", "OOP", "Object-Oriented Programming",
    "System Design", "Database Design", "Operating Systems", "Computer Networks",
    "Machine Learning", "Deep Learning", "Natural Language Processing",
    "Unit Testing", "CI/CD", "Agile", "Problem Solving", "Debugging",
    "API Development", "Cloud Computing", "Microservices", "Multithreading",
)


def _sanitize_name(name: str) -> str:
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or "resume.pdf"


def _heuristic_extract_resume(text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deterministic regex/section-based fallback extractor when Groq API is offline."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    candidate_name = ""
    if lines:
        first = lines[0]
        if len(first.split()) <= 5 and "@" not in first and not any(ch.isdigit() for ch in first):
            candidate_name = first

    lower = text.lower()
    found_techs: list[str] = []
    for tech in KNOWN_TECHNOLOGIES:
        pattern = rf"(?<![A-Za-z0-9]){re.escape(tech.lower())}(?![A-Za-z0-9])"
        if re.search(pattern, lower):
            found_techs.append(tech)

    found_skills: list[str] = []
    for sk in CORE_SKILLS:
        if sk.lower() in lower:
            found_skills.append(sk)

    # Extract simple section blocks
    sections: dict[str, list[str]] = {
        "education": [],
        "projects": [],
        "experience": [],
    }
    current: str | None = None
    for ln in lines:
        ln_low = ln.lower().strip(": -")
        if re.match(r"^(education|academic)", ln_low) and len(ln) < 40:
            current = "education"
            continue
        if re.match(r"^(projects|academic projects|personal projects|key projects)", ln_low) and len(ln) < 45:
            current = "projects"
            continue
        if re.match(r"^(experience|work experience|internships|employment)", ln_low) and len(ln) < 45:
            current = "experience"
            continue
        if re.match(r"^(skills|technical skills|certifications|achievements|publications|summary|objective)", ln_low) and len(ln) < 45:
            current = None
            continue
        if current:
            sections[current].append(ln)

    projects: list[dict[str, Any]] = []
    for ln in sections["projects"]:
        if ln.startswith(("-", "*")):
            if projects:
                projects[-1]["summary"] = (projects[-1]["summary"] + " " + ln.lstrip("-* ")).strip()
            continue
        if len(ln) <= 90:
            stack = [t for t in found_techs if re.search(rf"(?<![A-Za-z0-9]){re.escape(t.lower())}(?![A-Za-z0-9])", ln.lower())]
            projects.append({"name": ln, "summary": "", "tech_stack": stack})
        elif projects:
            projects[-1]["summary"] = (projects[-1]["summary"] + " " + ln).strip()

    experience: list[dict[str, Any]] = []
    for ln in sections["experience"]:
        if ln.startswith(("-", "*")):
            if experience:
                experience[-1]["highlights"].append(ln.lstrip("-* ").strip())
            continue
        if len(ln) <= 100:
            experience.append({"role": ln, "organization": "", "highlights": []})
        elif experience:
            experience[-1]["highlights"].append(ln)

    education = " | ".join(sections["education"][:2])

    parsed = {
        "candidate_name": candidate_name,
        "education": education,
        "skills": found_skills or found_techs[:8],
        "technologies": found_techs,
        "projects": projects[:6],
        "experience": experience[:5],
        "extraction_provider": "offline_heuristic",
    }

    questions: list[dict[str, Any]] = []
    for tech in found_techs[:4]:
        questions.append(
            {
                "question": f"You listed {tech} on your resume. Explain a core internal concept of {tech} and how you applied it in a project.",
                "topic": tech,
                "difficulty": "intermediate",
                "rationale": f"Evaluates depth on claimed technology: {tech}.",
            }
        )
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
                "question": f"In your role '{exp['role']}', describe one measurable technical improvement you delivered and how you validated it.",
                "topic": "Experience",
                "difficulty": "advanced",
                "rationale": "Assesses real-world engineering impact and verification discipline.",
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
            raw_text = extract_plain_text(saved_path)
            if not raw_text:
                raise ValueError("Could not extract readable text from resume.")

            parsed: dict[str, Any] | None = None
            questions: list[dict[str, Any]] = []

            if self.llm.is_configured:
                try:
                    data, resp = self.llm.generate_json(
                        prompt=prompts.build_resume_extraction_prompt(raw_text),
                        max_tokens=1600,
                    )
                    if data:
                        questions = [
                            q for q in data.pop("resume_questions", []) if isinstance(q, dict) and q.get("question")
                        ]
                        data["extraction_provider"] = resp.provider
                        parsed = data
                except Exception as exc:
                    logger.warning("Groq resume extraction failed; using heuristic: %s", exc)

            if parsed is None:
                parsed, questions = _heuristic_extract_resume(raw_text)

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
