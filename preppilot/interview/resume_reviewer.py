"""Targeted resume review, ATS scoring, and improvement suggestions by role & company."""

from __future__ import annotations

import logging
import re
from typing import Any

from preppilot.db.sqlite_store import SQLiteStore
from preppilot.llm import prompts
from preppilot.llm.groq_client import GroqLLMClient

logger = logging.getLogger(__name__)

TARGET_ROLES: tuple[str, ...] = (
    "AI/ML Intern",
    "Generative AI / LLM Engineer",
    "NLP Engineer",
    "Computer Vision Engineer",
    "Machine Learning Engineer",
    "AI Application / Full-Stack AI Engineer",
    "Python Backend Developer",
    "Software Development Engineer (SDE)",
    "Software Developer",
    "Backend Engineer",
    "Full-Stack Developer",
    "Frontend Developer",
    "Data Scientist",
    "Data Analyst",
    "Cloud / DevOps Engineer",
    "QA / SDET",
)

TARGET_COMPANIES: tuple[str, ...] = (
    "General / Any company",
    "Apple",
    "Chubb",
    "Google",
    "Microsoft",
    "Amazon",
    "NVIDIA",
    "Meta",
    "Netflix",
    "Adobe",
    "Salesforce",
    "Oracle",
    "Uber",
    "Stripe",
    "Databricks",
    "Atlassian",
    "Goldman Sachs",
    "JPMorgan Chase",
    "Infosys",
    "TCS",
    "Wipro",
)

# Canonical role skill expectations for transparent offline ATS scoring & matching
ROLE_SKILL_PROFILES: dict[str, dict[str, Any]] = {
    "AI/ML Intern": {
        "core": [
            "Python", "Machine Learning", "Deep Learning", "PyTorch",
            "SQL", "Git", "Model Evaluation", "NLP", "CNN", "Transformers",
        ],
        "skill_groups": [
            ("DL Framework (PyTorch/TensorFlow)", ["PyTorch", "TensorFlow", "Keras"]),
            ("ML / Data Toolkit", ["Scikit-learn", "Logistic Regression", "Pandas", "NumPy", "TF-IDF"]),
        ],
        "bonus": [
            "LLMs", "RAG", "FAISS", "HuggingFace", "DistilBERT", "spaCy",
            "Computer Vision", "ResNet-50", "EfficientNet-B3", "MobileNetV3-Large",
            "FastAPI", "Docker", "Streamlit", "Sentence Transformers", "BM25",
            "Cross-Encoder", "Whisper", "CI/CD", "pytest",
        ],
        "project_keywords": [
            "model", "dataset", "accuracy", "f1", "nlp", "ml", "cnn", "lstm",
            "transformer", "bert", "distilbert", "rag", "llm", "prediction",
            "classification", "regression", "neural", "vision", "training",
            "ensemble", "resnet", "efficientnet", "mobilenet", "pytorch", "embedding",
        ],
        "keywords": [
            "model evaluation", "precision", "recall", "classification",
            "cross-validation", "hyperparameter tuning", "deployment", "python",
        ],
    },
    "NLP Engineer": {
        "core": [
            "Python", "NLP", "Natural Language Processing", "Transformers",
            "DistilBERT", "spaCy", "TF-IDF", "PyTorch", "SQL", "Git",
        ],
        "skill_groups": [
            ("Transformer / NLP Stack", ["DistilBERT", "BERT", "Transformers", "HuggingFace", "spaCy", "NLTK"]),
            ("Embeddings / Retrieval", ["Sentence Transformers", "FAISS", "BM25", "RAG"]),
        ],
        "bonus": [
            "LLMs", "RAG", "Cross-Encoder", "RRF", "FastAPI", "Flask",
            "Logistic Regression", "Docker", "Model Evaluation", "Explainability",
            "Streamlit", "pytest",
        ],
        "project_keywords": [
            "nlp", "text", "transformer", "bert", "distilbert", "spacy", "tf-idf",
            "misinformation", "classification", "embedding", "sentiment", "rag", "llm",
            "token", "preprocessing", "explainability", "speech",
        ],
        "keywords": [
            "preprocessing", "embeddings", "classification", "tokenization",
            "explainability", "transformers", "fine-tuning", "evaluation",
        ],
    },
    "Computer Vision Engineer": {
        "core": [
            "Python", "Computer Vision", "Deep Learning", "PyTorch", "CNN",
            "ResNet-50", "EfficientNet-B3", "MobileNetV3-Large", "Model Evaluation", "Git",
        ],
        "skill_groups": [
            ("CV / DL Framework", ["PyTorch", "TensorFlow", "Keras", "OpenCV"]),
            ("CNN Architectures", ["ResNet-50", "EfficientNet-B3", "MobileNetV3-Large", "CNN"]),
        ],
        "bonus": [
            "Stacking Ensemble", "Ensemble Learning", "Vision OCR", "Docker",
            "FastAPI", "IoT", "NumPy", "Pandas", "Scikit-learn", "SQL",
        ],
        "project_keywords": [
            "image", "vision", "dataset", "cnn", "resnet", "efficientnet",
            "mobilenet", "multi-class", "ensemble", "detection", "ocr", "pytorch",
            "monitoring", "camera", "segmentation",
        ],
        "keywords": [
            "image classification", "data augmentation", "transfer learning",
            "ensemble", "inference", "latency", "accuracy", "evaluation",
        ],
    },
    "AI Application / Full-Stack AI Engineer": {
        "core": [
            "Python", "LLMs", "RAG", "FastAPI", "REST API", "SQL",
            "Git", "Docker", "Streamlit", "FAISS",
        ],
        "skill_groups": [
            ("Backend API", ["FastAPI", "Flask", "Django", "Node.js"]),
            ("AI Capabilities", ["RAG", "LLMs", "Groq API", "Whisper", "Vision OCR", "Transformers"]),
        ],
        "bonus": [
            "Hybrid Retrieval", "BM25", "Cross-Encoder", "RRF", "SQLite", "MySQL",
            "pytest", "CI/CD", "Chrome Extension", "DOM Manipulation",
            "Speech-to-Text", "Text-to-Speech", "JavaScript", "React",
        ],
        "project_keywords": [
            "rag", "llm", "api", "fastapi", "flask", "streamlit", "extension",
            "voice", "speech", "dashboard", "assistant", "end-to-end", "ocr",
            "whisper", "retrieval", "citation",
        ],
        "keywords": [
            "end-to-end", "rest api", "rag", "evaluation", "deployment",
            "latency", "security", "integration",
        ],
    },
    "Python Backend Developer": {
        "core": [
            "Python", "FastAPI", "Flask", "REST API", "SQL", "MySQL",
            "DBMS", "Git", "Docker", "pytest",
        ],
        "skill_groups": [
            ("Python Web Framework", ["FastAPI", "Flask", "Django"]),
            ("Relational DB", ["MySQL", "PostgreSQL", "SQLite", "SQL"]),
        ],
        "bonus": [
            "CI/CD", "GitHub", "Unit Testing", "OOP", "DSA", "Normalization",
            "Schema Design", "Transactions", "Redis", "PostgreSQL", "Linux",
            "Operating Systems", "Computer Networks",
        ],
        "project_keywords": [
            "api", "backend", "fastapi", "flask", "sqlite", "mysql", "database",
            "endpoint", "validation", "security", "storage", "rest", "pytest",
        ],
        "keywords": [
            "rest api", "schema design", "normalization", "transactions",
            "unit testing", "ci/cd", "docker", "validation",
        ],
    },
    "Machine Learning Engineer": {
        "core": [
            "Python", "Machine Learning", "Deep Learning", "PyTorch", "TensorFlow",
            "Scikit-learn", "SQL", "Docker", "Git", "REST API", "FastAPI", "DSA",
            "Model Evaluation", "Linux",
        ],
        "bonus": [
            "Kubernetes", "AWS", "GCP", "Azure", "MLOps", "CI/CD", "FAISS",
            "Transformers", "LLMs", "RAG", "Redis", "PostgreSQL", "Kafka",
        ],
        "project_keywords": [
            "pipeline", "deploy", "inference", "latency", "api", "model",
            "docker", "training", "evaluation", "serving", "scalable", "rag",
        ],
        "keywords": [
            "mlops", "model serving", "latency", "monitoring", "ci/cd",
            "reproducibility", "feature store", "a/b testing",
        ],
    },
    "Generative AI / LLM Engineer": {
        "core": [
            "Python", "LLMs", "RAG", "Prompt Engineering", "NLP", "Transformers",
            "FAISS", "HuggingFace", "FastAPI", "REST API", "Git", "SQL",
        ],
        "bonus": [
            "LangChain", "Sentence Transformers", "BM25", "PyTorch", "Docker",
            "Vector Database", "Evaluation", "Streaming", "Streamlit", "AWS",
        ],
        "project_keywords": [
            "llm", "rag", "agent", "prompt", "embedding", "vector", "faiss",
            "retrieval", "transformer", "chatbot", "generation", "hallucination",
        ],
        "keywords": [
            "chunking", "reranking", "grounding", "evaluation", "guardrails",
            "fine-tuning", "quantization", "token latency",
        ],
    },
    "Software Development Engineer (SDE)": {
        "core": [
            "Data Structures", "Algorithms", "DSA", "OOP", "Python", "Java",
            "C++", "SQL", "DBMS", "Operating Systems", "Computer Networks",
            "Git", "System Design", "Problem Solving",
        ],
        "bonus": [
            "REST API", "FastAPI", "Spring Boot", "Docker", "Linux",
            "PostgreSQL", "Redis", "Unit Testing", "CI/CD", "AWS",
            "Multithreading", "Microservices", "Time and Space Complexity",
        ],
        "project_keywords": [
            "api", "backend", "database", "architecture", "system", "scale",
            "latency", "service", "performance", "testing", "cache", "cli",
            "extension", "platform", "distributed",
        ],
        "keywords": [
            "complexity", "scalability", "unit tests", "rest api",
            "design patterns", "code review", "ci/cd", "observability",
        ],
    },
    "Software Developer": {
        "core": [
            "Python", "Java", "JavaScript", "SQL", "DSA", "OOP", "DBMS",
            "Git", "REST API", "Debugging", "Problem Solving", "Operating Systems",
        ],
        "bonus": [
            "FastAPI", "Flask", "Django", "Spring Boot", "React", "Node.js",
            "Docker", "PostgreSQL", "SQLite", "HTML", "CSS", "Unit Testing",
            "CI/CD", "Linux",
        ],
        "project_keywords": [
            "application", "app", "web", "api", "dashboard", "extension",
            "database", "crud", "automation", "tool", "flask", "fastapi", "react",
        ],
        "keywords": [
            "software lifecycle", "testing", "debugging", "agile",
            "documentation", "version control", "modular design",
        ],
    },
    "Backend Engineer": {
        "core": [
            "Python", "Java", "Go", "SQL", "PostgreSQL", "REST API", "FastAPI",
            "DBMS", "Docker", "Git", "System Design", "DSA", "Linux",
        ],
        "bonus": [
            "Redis", "Kafka", "RabbitMQ", "Microservices", "GraphQL",
            "Kubernetes", "AWS", "CI/CD", "Unit Testing", "Spring Boot",
            "Node.js", "Django", "Flask",
        ],
        "project_keywords": [
            "api", "server", "backend", "database", "sql", "auth", "queue",
            "microservice", "cache", "fastapi", "flask", "django", "spring",
        ],
        "keywords": [
            "indexing", "transactions", "rate limiting", "authentication",
            "concurrency", "pagination", "error handling", "observability",
        ],
    },
    "Full-Stack Developer": {
        "core": [
            "JavaScript", "TypeScript", "React", "HTML", "CSS", "Python",
            "Node.js", "SQL", "REST API", "Git", "PostgreSQL",
        ],
        "bonus": [
            "Next.js", "Tailwind", "FastAPI", "Flask", "Django", "Express",
            "Docker", "MongoDB", "Streamlit", "Chrome Extension",
            "DOM Manipulation", "Unit Testing",
        ],
        "project_keywords": [
            "web", "frontend", "backend", "ui", "dashboard", "extension",
            "react", "html", "css", "dom", "api", "full-stack", "fullstack",
        ],
        "keywords": [
            "responsive design", "accessibility", "state management",
            "rest api", "deployment", "end-to-end testing",
        ],
    },
    "Frontend Developer": {
        "core": [
            "JavaScript", "TypeScript", "React", "HTML", "CSS", "Git",
            "DOM Manipulation", "REST API", "Tailwind",
        ],
        "bonus": [
            "Next.js", "Angular", "Chrome Extension", "Accessibility",
            "Unit Testing", "Node.js", "Streamlit",
        ],
        "project_keywords": [
            "ui", "frontend", "react", "css", "html", "dom", "extension",
            "accessibility", "responsive", "component", "browser",
        ],
        "keywords": [
            "wcag", "core web vitals", "state management", "typescript",
            "cross-browser", "component testing",
        ],
    },
    "Data Scientist": {
        "core": [
            "Python", "SQL", "Pandas", "NumPy", "Scikit-learn",
            "Machine Learning", "Data Analysis", "Data Preprocessing",
            "Exploratory Data Analysis", "Model Evaluation", "Regression",
            "Classification",
        ],
        "bonus": [
            "PyTorch", "TensorFlow", "NLP", "Deep Learning", "Jupyter Notebook",
            "Streamlit", "PostgreSQL", "AWS", "TF-IDF", "Logistic Regression",
        ],
        "project_keywords": [
            "dataset", "analysis", "prediction", "classification", "regression",
            "model", "accuracy", "eda", "visualization", "forecast", "metrics",
        ],
        "keywords": [
            "hypothesis testing", "a/b testing", "feature engineering",
            "statistical significance", "business impact", "data storytelling",
        ],
    },
    "Data Analyst": {
        "core": [
            "SQL", "Python", "Pandas", "NumPy", "Data Analysis",
            "Data Preprocessing", "Exploratory Data Analysis", "MySQL",
        ],
        "bonus": [
            "PostgreSQL", "Streamlit", "Jupyter Notebook", "Regression",
            "Classification", "AWS", "Git",
        ],
        "project_keywords": [
            "dashboard", "analysis", "report", "sql", "csv", "visualization",
            "metrics", "dataset", "kpi", "eda",
        ],
        "keywords": [
            "sql window functions", "tableau/power bi", "cohort analysis",
            "data cleaning", "kpi tracking", "stakeholder insights",
        ],
    },
    "Cloud / DevOps Engineer": {
        "core": [
            "Linux", "Docker", "Kubernetes", "AWS", "Azure", "GCP", "CI/CD",
            "Git", "GitHub Actions", "Python", "Cloud Computing",
        ],
        "bonus": [
            "Oracle Cloud Infrastructure", "REST API", "FastAPI", "PostgreSQL",
            "Redis", "Kafka", "Computer Networks", "Operating Systems",
        ],
        "project_keywords": [
            "deploy", "cloud", "docker", "ci/cd", "pipeline", "container",
            "infrastructure", "automation", "monitoring", "linux",
        ],
        "keywords": [
            "terraform", "iac", "observability", "slo/sla", "security",
            "autoscaling", "zero-downtime deployment",
        ],
    },
    "QA / SDET": {
        "core": [
            "Python", "Java", "Unit Testing", "Debugging", "Git", "SQL",
            "REST API", "CI/CD", "OOP", "DSA",
        ],
        "bonus": [
            "Docker", "Linux", "JavaScript", "HTML", "CSS",
            "DOM Manipulation", "Chrome Extension", "GitHub Actions",
        ],
        "project_keywords": [
            "test", "testing", "automation", "verification", "qa", "debug",
            "validation", "ci/cd", "browser", "api",
        ],
        "keywords": [
            "pytest", "selenium/playwright", "regression testing",
            "test coverage", "edge cases", "integration tests",
        ],
    },
}

COMPANY_FOCUS_PROFILES: dict[str, list[str]] = {
    "Apple": [
        "Clean engineering craft, privacy-first design, and strong CS fundamentals",
        "End-to-end ownership of user-facing polish, performance, and latency",
        "Clear explanation of trade-offs in ML/software systems running on tight resource budgets",
    ],
    "Chubb": [
        "Production reliability, clean maintainable code, and SQL/data integrity",
        "Risk/insurance-ready mindset: validation, accuracy, auditability, and edge-case handling",
        "Cloud readiness, API security, and cross-functional communication",
    ],
    "Google": [
        "Strong DSA/problem-solving fundamentals with explicit time/space complexity",
        "Scalable system design and measurable quantitative impact",
        "Testing discipline and handling ambiguity across large codebases",
    ],
    "Microsoft": [
        "Solid CS fundamentals (DSA, OS, DBMS, OOP) plus practical cloud/AI integration",
        "Collaboration, accessibility, and developer/user empathy",
        "Clear architecture decisions and maintainable modular code",
    ],
    "Amazon": [
        "Measurable customer impact and ownership framed in concise STAR-style bullets",
        "Operational excellence: scalability, failure modes, testing, and metrics",
        "Strong DSA, OOP, and distributed backend/API fundamentals",
    ],
    "NVIDIA": [
        "Strong math/systems/ML fundamentals, performance profiling, and latency awareness",
        "Deep understanding of model architectures, inference efficiency, and C++/Python",
        "Concrete benchmarks showing throughput, memory, or accuracy improvements",
    ],
    "Meta": [
        "High-velocity shipping with measurable product or accuracy metrics",
        "Strong algorithmic problem solving and scalable data/ML pipelines",
    ],
    "Goldman Sachs": [
        "Strong DSA, Java/Python/SQL precision, and attention to correctness and edge cases",
        "Data reliability, system robustness, and quantified results",
    ],
    "JPMorgan Chase": [
        "Enterprise software reliability, SQL/database rigor, and testing practices",
        "Clear communication of architecture, security, and team impact",
    ],
    "General / Any company": [
        "Lead each bullet with an action verb, tech used, and quantified outcome",
        "Tailor the top skills and top 2 projects to mirror the target job description",
        "Keep layout single-column, text-selectable, and free of header images or complex tables",
    ],
}

_ACTION_VERBS = (
    "built", "developed", "engineered", "implemented", "designed", "created",
    "optimized", "trained", "deployed", "integrated", "automated", "reduced",
    "improved", "achieved", "led", "architected", "migrated", "evaluated",
    "analysed", "analyzed", "launched", "authored", "refactored", "shipped",
)
_METRIC_RE = re.compile(
    r"(\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?x\b|\b\d+\+\s*[a-z]+|\b\d+\s*(?:ms|s|sec|users|requests|rows|pages|docs|models|classes|features|mb|gb|kb|fps|qps|k|m)\b|\bf1\b|\baccuracy\s*[:=]?\s*\d|\bgpa\b)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{8,}\d)")


def _clamp_int(val: Any, lo: int = 0, hi: int = 100) -> int:
    try:
        return int(round(max(lo, min(hi, float(val)))))
    except (TypeError, ValueError):
        return 50


def _clamp_rating(val: Any) -> float:
    try:
        return round(max(0.0, min(10.0, float(val))), 1)
    except (TypeError, ValueError):
        return 5.0


def _suitability_label(ats_score: float) -> str:
    if ats_score >= 82:
        return "Strong match"
    if ats_score >= 67:
        return "Good match"
    if ats_score >= 50:
        return "Moderate match"
    return "Needs work"


def _resolve_role_profile(target_role: str) -> dict[str, Any]:
    if target_role in ROLE_SKILL_PROFILES:
        return ROLE_SKILL_PROFILES[target_role]
    low = target_role.lower()
    if any(k in low for k in ("llm", "gen ai", "genai", "generative", "rag", "agent")):
        return ROLE_SKILL_PROFILES["Generative AI / LLM Engineer"]
    if any(k in low for k in ("computer vision", "cv engineer", "cv intern", "image processing")):
        return ROLE_SKILL_PROFILES["Computer Vision Engineer"]
    if any(k in low for k in ("nlp", "natural language", "text mining")):
        return ROLE_SKILL_PROFILES["NLP Engineer"]
    if any(k in low for k in ("ai application", "full-stack ai", "fullstack ai", "applied ai")):
        return ROLE_SKILL_PROFILES["AI Application / Full-Stack AI Engineer"]
    if "python" in low and ("back" in low or "api" in low or "dev" in low):
        return ROLE_SKILL_PROFILES["Python Backend Developer"]
    if any(k in low for k in ("ml intern", "ai intern", "ai/ml", "machine learning intern")):
        return ROLE_SKILL_PROFILES["AI/ML Intern"]
    if any(k in low for k in ("ml", "machine learning", "ai engineer", "deep learning")):
        return ROLE_SKILL_PROFILES["Machine Learning Engineer"]
    if "data scien" in low:
        return ROLE_SKILL_PROFILES["Data Scientist"]
    if "data analy" in low or "business analy" in low:
        return ROLE_SKILL_PROFILES["Data Analyst"]
    if any(k in low for k in ("front", "ui engineer", "react")):
        return ROLE_SKILL_PROFILES["Frontend Developer"]
    if any(k in low for k in ("full stack", "full-stack", "fullstack")):
        return ROLE_SKILL_PROFILES["Full-Stack Developer"]
    if any(k in low for k in ("back", "api engineer")):
        return ROLE_SKILL_PROFILES["Backend Engineer"]
    if any(k in low for k in ("devops", "cloud", "sre", "platform")):
        return ROLE_SKILL_PROFILES["Cloud / DevOps Engineer"]
    if any(k in low for k in ("qa", "sdet", "test")):
        return ROLE_SKILL_PROFILES["QA / SDET"]
    if "sde" in low:
        return ROLE_SKILL_PROFILES["Software Development Engineer (SDE)"]
    return ROLE_SKILL_PROFILES["Software Developer"]


def _extract_jd_terms(job_description: str, limit: int = 16) -> list[str]:
    if not job_description.strip():
        return []
    from preppilot.interview.resume_analyzer import CORE_SKILLS, KNOWN_TECHNOLOGIES

    low = job_description.lower()
    found: list[str] = []
    seen: set[str] = set()
    for term in (*KNOWN_TECHNOLOGIES, *CORE_SKILLS):
        pat = rf"(?<![A-Za-z0-9]){re.escape(term.lower())}(?![A-Za-z0-9])"
        if re.search(pat, low) and term.lower() not in seen:
            seen.add(term.lower())
            found.append(term)
    return found[:limit]


def _analyze_structure(raw_text: str, parsed: dict[str, Any]) -> dict[str, Any]:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    word_count = len(raw_text.split())
    lower = raw_text.lower()

    strengths: list[str] = []
    issues: list[str] = []
    improvements: list[str] = []
    score = 100

    # Identity & contact info
    if parsed.get("has_image_header"):
        score -= 8
        issues.append("Top contact header appears to be an image banner — legacy ATS parsers cannot read text baked into images (rebuild name, phone, email, and links as plain text).")
        improvements.append("Replace the dark banner image header with plain selectable text (Name, Phone, Email, LinkedIn, GitHub).")
    if parsed.get("candidate_name"):
        strengths.append("Candidate name detected cleanly as selectable text.")
    elif not parsed.get("has_image_header"):
        score -= 10
        issues.append("Candidate name not detected in top text (may be missing or inside a header image/graphic).")
        improvements.append("Place your full name, email, phone, GitHub, and LinkedIn as plain text at the top (avoid image headers).")

    has_email = bool(_EMAIL_RE.search(raw_text))
    has_phone = bool(_PHONE_RE.search(raw_text))
    has_links = "github" in lower or "linkedin" in lower or "portfolio" in lower
    if has_email:
        strengths.append("Email address is present in plain text.")
    else:
        score -= 6
        issues.append("No email address found in extracted text.")
    if has_phone:
        strengths.append("Phone number is present in plain text.")
    else:
        score -= 4
        issues.append("No phone number detected in extracted text.")
    if has_links:
        strengths.append("Includes portfolio/GitHub/LinkedIn reference.")
    else:
        score -= 5
        issues.append("Missing GitHub, LinkedIn, or portfolio link.")
        improvements.append("Add clickable GitHub/LinkedIn links so recruiters can inspect live code and projects.")

    # Core sections
    has_edu = bool(parsed.get("education"))
    has_skills = bool(parsed.get("skills") or parsed.get("technologies"))
    has_proj = bool(parsed.get("projects"))
    has_exp = bool(parsed.get("experience"))
    present_count = sum([has_edu, has_skills, has_proj, has_exp])
    if present_count >= 4:
        strengths.append("All four core sections (Education, Skills, Projects, Experience) are present.")
    else:
        missing_secs = [
            name
            for name, ok in [
                ("Education", has_edu),
                ("Technical Skills", has_skills),
                ("Projects", has_proj),
                ("Experience / Internships", has_exp),
            ]
            if not ok
        ]
        score -= 5 * len(missing_secs)
        issues.append(f"Missing or weakly parsed sections: {', '.join(missing_secs)}.")

    # Bullets, action verbs, and metrics
    metric_hits = len(_METRIC_RE.findall(raw_text))
    if metric_hits >= 3:
        strengths.append(f"Contains quantitative details ({metric_hits} numeric/metric cues).")
    elif metric_hits >= 1:
        score -= 7
        issues.append("Limited quantified impact (only 1-2 numeric/metric mentions found).")
        improvements.append("Quantify outcomes in project/internship bullets (accuracy %, latency ms, dataset size, users, or time saved).")
    else:
        score -= 14
        issues.append("No quantified impact metrics found across bullets.")
        improvements.append("Add concrete numbers to at least 2-3 bullets per project (e.g., 'improved accuracy from X% to Y%', 'cut latency by Z ms').")

    action_hits = sum(
        1
        for ln in lines
        if any(
            re.match(rf"^(?:[-*•▪◦●■\uf0b7]\s*)?{verb}\b", ln, re.IGNORECASE)
            for verb in _ACTION_VERBS
        )
    )
    if action_hits >= 3:
        strengths.append(f"Strong action-verb opening on {action_hits} lines/bullets.")
    else:
        score -= 6
        issues.append("Few bullets start with strong technical action verbs.")
        improvements.append("Begin bullets with verbs like Engineered, Implemented, Optimized, Deployed, or Evaluated.")

    # ATS formatting pitfalls
    if re.search(r"s\.?\s*no\s+qualification", lower):
        score -= 6
        issues.append("Multi-column education table header ('S. No Qualification...') detected; some legacy ATS parsers scramble table cells.")
        improvements.append("Replace the education table with clean single-line text entries (Degree | Institution | Year | CGPA).")

    if "\uf0b7" in raw_text or "\uf0a7" in raw_text:
        score -= 3
        issues.append("Private-use PDF bullet glyphs detected (e.g., Wingdings bullets).")
        improvements.append("Use standard ASCII hyphens (-) or standard Unicode bullets (•) in your resume template.")

    if word_count < 160:
        score -= 10
        issues.append(f"Resume looks very sparse ({word_count} words).")
        improvements.append("Target 300-650 concise words for a strong 1-page student/early-career resume.")
    elif word_count > 950:
        score -= 6
        issues.append(f"Resume is lengthy ({word_count} words); recruiters skim in ~6-10 seconds.")
        improvements.append("Trim filler and keep early-career resumes tight (1 page, max 2 for extensive experience).")
    else:
        strengths.append(f"Good length ({word_count} words) for recruiter readability.")

    score = max(15, min(100, score))
    verdict = (
        "Clean, ATS-friendly layout with minor polish opportunities."
        if score >= 80
        else "Readable structure, but fixing the flagged ATS/impact issues will lift your pass rate."
        if score >= 60
        else "Significant structure or ATS-readability fixes recommended before applying."
    )
    if not improvements:
        improvements.append("Export as a text-selectable single-column PDF and verify copy-paste reading order.")
    return {
        "score": score,
        "verdict": verdict,
        "strengths": strengths,
        "issues": issues,
        "improvements": improvements,
    }


def _heuristic_review(
    *,
    raw_text: str,
    parsed: dict[str, Any],
    target_role: str,
    target_company: str,
    job_description: str = "",
) -> dict[str, Any]:
    profile = _resolve_role_profile(target_role)
    resume_low = raw_text.lower()
    resume_items = list(dict.fromkeys([*(parsed.get("technologies") or []), *(parsed.get("skills") or [])]))
    resume_items_low = {s.lower() for s in resume_items}

    jd_terms = _extract_jd_terms(job_description)
    core_targets = jd_terms or profile["core"]
    bonus_targets = profile["bonus"]

    def _present(term: str) -> bool:
        tl = term.lower()
        if tl in resume_items_low:
            return True
        if term == "C":
            return bool(
                re.search(
                    r"(?<![A-Za-z0-9+])C(?:\s*[,;/)]|\s+programming|\s+language|\s+and\s+C\+\+|\s*$)",
                    raw_text,
                )
            )
        pat = rf"(?<![A-Za-z0-9]){re.escape(tl)}(?![A-Za-z0-9])"
        return bool(re.search(pat, resume_low))

    matched_core = [t for t in core_targets if _present(t)]
    missing_core = [t for t in core_targets if not _present(t)]
    matched_bonus = [t for t in bonus_targets if _present(t) and t not in matched_core]

    # Credit skill equivalence groups (e.g., PyTorch satisfies PyTorch/TensorFlow requirement)
    skill_groups = profile.get("skill_groups", []) if not jd_terms else []
    group_hits = 0
    for group_label, alts in skill_groups:
        if any(_present(a) for a in alts):
            group_hits += 1
        else:
            missing_core.append(group_label)

    denom = max(1, len(core_targets) + len(skill_groups))
    core_ratio = (len(matched_core) + group_hits) / denom
    bonus_boost = min(20.0, len(matched_bonus) * 2.5)
    skills_score = _clamp_int(core_ratio * 82.0 + bonus_boost)

    relevant_pool_low = {t.lower() for t in (*core_targets, *bonus_targets)}
    to_deemphasize = [
        item
        for item in resume_items
        if item.lower() not in relevant_pool_low
        and item.lower() not in {"git", "python", "java", "sql", "c", "c++", "linux", "problem solving", "oop", "dsa"}
    ][:5]

    skills_improvements: list[str] = []
    if missing_core:
        skills_improvements.append(
            f"Build hands-on proof (and only list if truthful) for high-priority {target_role} skills: {', '.join(missing_core[:6])}."
        )
    if matched_core:
        skills_improvements.append(
            f"Move your strongest matching skills ({', '.join(matched_core[:6])}) to the top line of Technical Skills."
        )
    if to_deemphasize:
        skills_improvements.append(
            f"Consider moving lower-priority items ({', '.join(to_deemphasize[:4])}) below role-core skills."
        )

    # Projects relevance
    proj_kw = [k.lower() for k in profile["project_keywords"]]
    projects = parsed.get("projects") or []
    project_feedback: list[dict[str, str]] = []
    proj_scores: list[int] = []
    for pr in projects:
        name = str(pr.get("name") or "Project")
        summary = str(pr.get("summary") or "")
        stack = " ".join(str(x) for x in pr.get("tech_stack") or [])
        blob = f"{name} {summary} {stack}".lower()
        hits = [kw for kw in proj_kw if kw in blob]
        has_metric = bool(_METRIC_RE.search(blob))
        p_score = min(100, 35 + len(hits) * 14 + (15 if has_metric else 0))
        proj_scores.append(p_score)
        if p_score >= 68:
            rel = "relevant"
            fb = f"Directly aligns with {target_role} (matches: {', '.join(hits[:4])})."
        elif p_score >= 48:
            rel = "partial"
            fb = f"Partially relevant to {target_role}; highlight technical depth or transferrable engineering skills."
        else:
            rel = "weak"
            fb = f"Weak direct overlap with {target_role} keywords; reframe around engineering rigor or swap in a more targeted project."
        suggestion = (
            "Add concrete metrics (latency, accuracy, users, dataset size) and link the live demo/GitHub repo."
            if not has_metric
            else "Emphasize architectural trade-offs, testing, and how you validated results."
        )
        project_feedback.append(
            {
                "name": name,
                "relevance": rel,
                "feedback": fb,
                "suggested_improvement": suggestion,
            }
        )

    if proj_scores:
        projects_score = _clamp_int(sum(proj_scores) / len(proj_scores))
    else:
        projects_score = 30

    projects_improvements: list[str] = []
    if not projects:
        projects_improvements.append(
            f"Add 2-3 technical projects tailored to {target_role} with stack, architecture, and measured outcomes."
        )
    else:
        weak_or_partial = [p["name"] for p in project_feedback if p["relevance"] != "relevant"]
        if weak_or_partial:
            projects_improvements.append(
                f"Strengthen alignment or add a dedicated {target_role} project alongside: {', '.join(weak_or_partial[:2])}."
            )
        projects_improvements.append(
            "Use the XYZ bullet format: 'Accomplished [X] as measured by [Y], by doing [Z]'."
        )

    # Structure
    structure = _analyze_structure(raw_text, parsed)

    # Keyword alignment
    kw_targets = jd_terms if jd_terms else profile["keywords"]
    matched_kw = [k for k in kw_targets if k.lower() in resume_low]
    missing_kw = [k for k in kw_targets if k.lower() not in resume_low]
    kw_score = _clamp_int((len(matched_kw) / max(1, len(kw_targets))) * 100.0)
    kw_improvements = []
    if missing_kw:
        kw_improvements.append(
            f"Naturally weave relevant terms into project bullets (only where accurate): {', '.join(missing_kw[:6])}."
        )
    if not job_description.strip():
        kw_improvements.append(
            "Paste the exact target Job Description above to unlock posting-specific keyword gap matching."
        )

    company_focus = COMPANY_FOCUS_PROFILES.get(
        target_company, COMPANY_FOCUS_PROFILES["General / Any company"]
    )
    ats_score = _clamp_int(
        0.32 * skills_score
        + 0.23 * projects_score
        + 0.25 * structure["score"]
        + 0.20 * kw_score
    )
    rating = round(ats_score / 10.0, 1)
    label = _suitability_label(ats_score)

    priority_actions: list[dict[str, str]] = []
    if missing_core:
        priority_actions.append(
            {
                "priority": "High",
                "area": "Technical skills",
                "action": f"Bridge missing core skills for {target_role}: {', '.join(missing_core[:5])}.",
            }
        )
    if structure["issues"]:
        priority_actions.append(
            {
                "priority": "High",
                "area": "Structure & ATS",
                "action": structure["issues"][0],
            }
        )
    if projects_improvements:
        priority_actions.append(
            {
                "priority": "Medium",
                "area": "Projects",
                "action": projects_improvements[0],
            }
        )
    if missing_kw:
        priority_actions.append(
            {
                "priority": "Medium",
                "area": "Keywords",
                "action": f"Incorporate accurate terms such as {', '.join(missing_kw[:4])} into experience/project bullets.",
            }
        )

    bullet_rewrites: list[dict[str, str]] = []
    if projects:
        first_proj = projects[0]
        p_name = first_proj.get("name", "Your project")
        p_sum_raw = (first_proj.get("summary") or f"Built {p_name}").strip()
        p_sum = p_sum_raw[:140].rsplit(" ", 1)[0] + ("..." if len(p_sum_raw) > 140 else "") if len(p_sum_raw) > 140 else p_sum_raw
        bullet_rewrites.append(
            {
                "before": p_sum,
                "after": f"Engineered {p_name} using [core stack], achieving [add metric: e.g., X% accuracy / Y ms latency] across [dataset/user count].",
                "why": "Adds ownership verb, explicit stack, and measurable impact that recruiters and ATS scanners reward.",
            }
        )

    return {
        "ats_score": ats_score,
        "suitability_rating": rating,
        "suitability_label": label,
        "executive_summary": (
            f"Offline ATS evaluation (*configure `GROQ_API_KEY` for deeper LLM review*). "
            f"Your resume scores **{ats_score}/100 ({rating}/10 — {label})** for **{target_role}** "
            f"at **{target_company}**, matching {len(matched_core)}/{len(core_targets)} core skills "
            f"and {len(matched_kw)}/{len(kw_targets)} target keywords."
        ),
        "sections": {
            "technical_skills": {
                "score": skills_score,
                "verdict": f"Matched {len(matched_core)} of {len(core_targets)} core skills for {target_role}.",
                "matched": matched_core,
                "missing": missing_core,
                "to_deemphasize": to_deemphasize,
                "improvements": skills_improvements,
            },
            "projects": {
                "score": projects_score,
                "verdict": f"Evaluated {len(projects)} project(s) against {target_role} expectations.",
                "project_feedback": project_feedback,
                "improvements": projects_improvements,
            },
            "structure": structure,
            "keyword_alignment": {
                "score": kw_score,
                "verdict": (
                    f"Matched {len(matched_kw)}/{len(kw_targets)} "
                    + ("job description terms." if jd_terms else f"typical {target_role} keywords.")
                ),
                "matched_keywords": matched_kw,
                "missing_keywords": missing_kw,
                "improvements": kw_improvements,
            },
        },
        "company_role_fit": {
            "score": _clamp_int(0.6 * skills_score + 0.4 * projects_score),
            "summary": f"Key expectations for {target_role} at {target_company}:",
            "focus_areas": company_focus,
        },
        "priority_actions": priority_actions,
        "bullet_rewrites": bullet_rewrites,
        "review_provider": "offline_ats",
    }


def _normalize_llm_review(raw: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    """Validate and backfill LLM review JSON against the guaranteed UI schema."""
    ats = _clamp_int(raw.get("ats_score", fallback["ats_score"]))
    rating = _clamp_rating(raw.get("suitability_rating", ats / 10.0))
    label = str(raw.get("suitability_label") or _suitability_label(ats))

    raw_secs = raw.get("sections") if isinstance(raw.get("sections"), dict) else {}
    fb_secs = fallback["sections"]

    def _merge_sec(key: str) -> dict[str, Any]:
        src = raw_secs.get(key) if isinstance(raw_secs.get(key), dict) else {}
        fb = fb_secs[key]
        merged = dict(fb)
        merged.update({k: v for k, v in src.items() if v is not None})
        merged["score"] = _clamp_int(merged.get("score", fb["score"]))
        return merged

    fit_raw = raw.get("company_role_fit") if isinstance(raw.get("company_role_fit"), dict) else {}
    fit_fb = fallback["company_role_fit"]
    fit = {
        "score": _clamp_int(fit_raw.get("score", fit_fb["score"])),
        "summary": str(fit_raw.get("summary") or fit_fb["summary"]),
        "focus_areas": list(fit_raw.get("focus_areas") or fit_fb["focus_areas"]),
    }

    return {
        "ats_score": ats,
        "suitability_rating": rating,
        "suitability_label": label,
        "executive_summary": str(raw.get("executive_summary") or fallback["executive_summary"]),
        "sections": {
            "technical_skills": _merge_sec("technical_skills"),
            "projects": _merge_sec("projects"),
            "structure": _merge_sec("structure"),
            "keyword_alignment": _merge_sec("keyword_alignment"),
        },
        "company_role_fit": fit,
        "priority_actions": list(raw.get("priority_actions") or fallback["priority_actions"]),
        "bullet_rewrites": list(raw.get("bullet_rewrites") or fallback["bullet_rewrites"]),
    }


class ResumeReviewer:
    """Evaluates a resume against a target job role, company, and optional JD."""

    def __init__(self, store: SQLiteStore, llm: GroqLLMClient) -> None:
        self.store = store
        self.llm = llm

    def review_resume(
        self,
        *,
        resume_id: str,
        target_role: str,
        target_company: str = "General / Any company",
        job_description: str = "",
    ) -> dict[str, Any]:
        resume = self.store.get_resume(resume_id)
        if not resume:
            raise KeyError(f"Resume not found: {resume_id}")

        role = target_role.strip() or "Software Developer"
        company = target_company.strip() or "General / Any company"
        jd = (job_description or "").strip()

        baseline = _heuristic_review(
            raw_text=resume["raw_text"],
            parsed=resume["parsed"],
            target_role=role,
            target_company=company,
            job_description=jd,
        )

        final_review = baseline
        if self.llm.is_configured:
            try:
                parsed_json, resp = self.llm.generate_json(
                    prompt=prompts.build_resume_review_prompt(
                        resume_text=resume["raw_text"],
                        parsed=resume["parsed"],
                        target_role=role,
                        target_company=company,
                        job_description=jd,
                    ),
                    max_tokens=4096,
                )
                if parsed_json:
                    final_review = _normalize_llm_review(parsed_json, baseline)
                    final_review["review_provider"] = resp.provider
                    final_review["review_model"] = resp.model
                else:
                    final_review["review_error"] = (
                        f"Model '{resp.model}' returned empty or non-JSON output ({len(resp.text)} chars); "
                        "showing local ATS analysis."
                    )
            except Exception as exc:
                logger.warning("Groq resume review failed; using offline ATS scorer: %s", exc)
                final_review["review_error"] = str(exc)

        return self.store.create_resume_review(
            resume_id=resume_id,
            target_role=role,
            target_company=company,
            job_description=jd,
            ats_score=final_review["ats_score"],
            suitability_rating=final_review["suitability_rating"],
            suitability_label=final_review["suitability_label"],
            review=final_review,
        )
