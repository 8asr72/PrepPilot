"""Phase 1: Structured, normalized, PII-minimal candidate profile builder & cache."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from preppilot.interview.resume_analyzer import (
    _match_techs,
)
from preppilot.jobs.models import CandidateProfile

# Canonical categorization of recognized technologies (no invented skills!)
_LANGUAGES = frozenset({
    "Python", "Java", "C++", "C#", "C", "JavaScript", "TypeScript", "Go", "Rust", "SQL", "HTML", "CSS",
})
_FRAMEWORKS_LIBS = frozenset({
    "FastAPI", "Flask", "Django", "Spring Boot", "Node.js", "Express", "React", "Next.js",
    "Angular", "Streamlit", "Tailwind", "PyTorch", "TensorFlow", "Keras", "Scikit-learn",
    "Pandas", "NumPy", "Matplotlib", "Seaborn", "OpenCV", "XGBoost", "LightGBM",
    "LangChain", "LlamaIndex", "Sentence Transformers", "HuggingFace", "DistilBERT", "BERT",
    "spaCy", "NLTK", "TF-IDF", "PyMuPDF", "pytest", "ResNet-50", "EfficientNet-B3",
    "MobileNetV3-Large", "LSTM", "CNN", "RNN", "Transformers",
})
_DATABASES = frozenset({
    "SQL", "MySQL", "PostgreSQL", "SQLite", "MongoDB", "Redis", "Oracle",
    "FAISS", "ChromaDB", "Pinecone", "Qdrant",
})
_TOOLS_PLATFORMS = frozenset({
    "Docker", "Kubernetes", "AWS", "Azure", "GCP", "Oracle Cloud Infrastructure",
    "Linux", "Git", "GitHub", "GitHub Actions", "MySQL Workbench", "Jupyter Notebook",
    "VS Code", "Postman", "Kafka", "RabbitMQ", "Groq API", "REST API", "GraphQL",
    "Chrome Extension", "IoT",
})

# Sensitive PII patterns removed from matching profile text (kept only in original resume record).
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{8,}\d)")
_DEGREE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\b(b\.?\s*tech|bachelor of technology)\b", "B.Tech"),
    (r"\b(b\.?\s*e\b|bachelor of engineering)\b", "B.E."),
    (r"\b(m\.?\s*tech|master of technology)\b", "M.Tech"),
    (r"\b(m\.?\s*s\b|m\.?\s*sc|master of science)\b", "M.Sc/MS"),
    (r"\b(b\.?\s*sc|bachelor of science)\b", "B.Sc"),
    (r"\b(bca|bachelor of computer applications)\b", "BCA"),
    (r"\b(mca|master of computer applications)\b", "MCA"),
    (r"\b(ph\.?\s*d|doctorate)\b", "Ph.D"),
)
_SPEC_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\b(ai\s*/?\s*ml|artificial intelligence\s*(?:and|&)\s*machine learning|aiml)\b", "AI & Machine Learning"),
    (r"\b(data science|ds)\b", "Data Science"),
    (r"\b(computer science(?:\s*(?:and|&)\s*engineering)?|cse|cs)\b", "Computer Science"),
    (r"\b(information technology|it)\b", "Information Technology"),
    (r"\b(electronics(?:\s*(?:and|&)\s*communication)?|ece)\b", "Electronics & Communication"),
    (r"\b(electrical(?:\s*(?:and|&)\s*electronics)?|eee)\b", "Electrical Engineering"),
    (r"\b(mechanical|me)\b", "Mechanical Engineering"),
)
_GRAD_RANGE_RE = re.compile(r"\b(20\d{2})\s*[-–/]\s*(\d{2}|20\d{2})\b")
_GRAD_SINGLE_RE = re.compile(
    r"(?:class of|graduat(?:ing|ion|e)|batch(?:\s+of)?|expected)\s*[:\-]?\s*(20[2-3]\d)\b",
    re.IGNORECASE,
)
_MONTHS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(months?|mos?)\b", re.IGNORECASE)
_YEARS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:\+)?\s*(years?|yrs?)\b", re.IGNORECASE)
_INTERN_CUE_RE = re.compile(r"\b(intern|internship|trainee|co-op|apprentice)\b", re.IGNORECASE)
_COLLEGE_RE = re.compile(
    r"\b([A-Z][A-Za-z&.,\s]{2,45}(?:University|Institute of Technology|College|IIT|NIT|IIIT|BITS|VNRVJIET|JNTUH))\b"
)


def strip_pii_for_matching(text: str) -> str:
    """Remove unnecessary personal contact details before embeddings/matching."""
    cleaned = _EMAIL_RE.sub(" ", text or "")
    cleaned = _PHONE_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def profile_source_hash(raw_text: str, parsed: dict[str, Any]) -> str:
    """Stable hash used to invalidate cached candidate profiles only when resume changes."""
    payload = f"{raw_text[:20000]}::{parsed.get('extraction_provider', '')}::{len(parsed.get('skills', []))}"
    return hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()[:24]


def _extract_education_struct(education_raw: str, full_text: str) -> dict[str, Any]:
    blob = f"{education_raw}\n{full_text[:2500]}"
    degree: str | None = None
    for pat, label in _DEGREE_PATTERNS:
        if re.search(pat, blob, re.IGNORECASE):
            degree = label
            break

    specialization: str | None = None
    # Search education section first to avoid matching unrelated abbreviations like "it" or "me"
    edu_scope = education_raw or full_text[:1200]
    for pat, label in _SPEC_PATTERNS:
        if label in ("Information Technology", "Mechanical Engineering", "Computer Science"):
            # Guard short tokens (it/me/cs) to education scope
            if re.search(pat, edu_scope, re.IGNORECASE):
                specialization = label
                break
        elif re.search(pat, blob, re.IGNORECASE):
            specialization = label
            break

    college: str | None = None
    m_col = _COLLEGE_RE.search(education_raw or full_text[:1500])
    if m_col:
        college = m_col.group(1).strip(" ,|-")

    graduation_year: int | None = None
    m_single = _GRAD_SINGLE_RE.search(blob)
    if m_single:
        graduation_year = int(m_single.group(1))
    else:
        for m in _GRAD_RANGE_RE.finditer(edu_scope):
            start_yr = int(m.group(1))
            end_tok = m.group(2)
            end_yr = int(end_tok) if len(end_tok) == 4 else (start_yr // 100) * 100 + int(end_tok)
            if 2015 <= end_yr <= 2035 and end_yr >= start_yr:
                graduation_year = end_yr
                break
    if graduation_year is None and edu_scope:
        # Fallback: standalone 4-digit graduation year inside the education string (e.g. "B.Tech CSE, 2026 | CGPA: 8.7")
        m_yr = re.findall(r"\b(20[1-3]\d)\b", edu_scope)
        if m_yr:
            graduation_year = max(int(y) for y in m_yr)

    return {
        "degree": degree,
        "specialization": specialization,
        "college": college,
        "graduation_year": graduation_year,
        "raw": education_raw.strip() if education_raw else None,
    }


def _extract_duration_months(entry: dict[str, Any]) -> int:
    text = f"{entry.get('role', '')} {entry.get('organization', '')} {' '.join(entry.get('highlights') or [])}"
    total = 0.0
    for m in _YEARS_RE.finditer(text):
        val = float(m.group(1))
        if val <= 30:
            total += val * 12.0
    for m in _MONTHS_RE.finditer(text):
        val = float(m.group(1))
        if val <= 120:
            total += val
    return int(round(total))


def _dedupe_preserve(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = str(item or "").strip()
        if not s:
            continue
        low = s.lower()
        if low not in seen:
            seen.add(low)
            out.append(s)
    return out


def _infer_skill_evidence(
    all_skills: list[str],
    *,
    internships: list[dict[str, Any]],
    full_time: list[dict[str, Any]],
    projects: list[dict[str, Any]],
    listed_techs: list[str],
    listed_skills: list[str],
    raw_text: str,
) -> dict[str, str]:
    """Classify each skill's practical evidence level without over-crediting passing mentions."""
    exp_blob = " ".join(
        f"{e.get('role', '')} {e.get('organization', '')} {' '.join(e.get('highlights') or [])}"
        for e in (*full_time, *internships)
    ).lower()
    proj_blob = " ".join(
        f"{p.get('name', '')} {p.get('summary', '')} {' '.join(p.get('tech_stack') or [])}"
        for p in projects
    ).lower()
    listed_set = {s.lower() for s in (*listed_techs, *listed_skills)}
    raw_low = raw_text.lower()

    def _has(skill: str, blob: str) -> bool:
        if skill == "C":
            return bool(re.search(r"(?<![A-Za-z0-9+])c(?:\s*[,;/)]|\s+programming|\s+language)", blob))
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(skill.lower())}(?![A-Za-z0-9])", blob))

    evidence: dict[str, str] = {}
    for sk in all_skills:
        if exp_blob and _has(sk, exp_blob):
            evidence[sk] = "experience"
        elif proj_blob and _has(sk, proj_blob):
            evidence[sk] = "project"
        elif sk.lower() in listed_set:
            evidence[sk] = "listed"
        elif _has(sk, raw_low):
            evidence[sk] = "mentioned"
        else:
            evidence[sk] = "listed"
    return evidence


def build_candidate_profile(resume: dict[str, Any]) -> CandidateProfile:
    """Build a normalized CandidateProfile from an existing PrepPilot resume record."""
    resume_id = resume["resume_id"]
    raw_text = resume.get("raw_text") or ""
    parsed = resume.get("parsed") or {}

    edu_raw = parsed.get("education")
    edu_str = edu_raw if isinstance(edu_raw, str) else str(edu_raw.get("raw") or "") if isinstance(edu_raw, dict) else ""
    education = _extract_education_struct(edu_str, raw_text)

    # Separate internships from full-time experience (and keep academic projects strictly separate!)
    internships: list[dict[str, Any]] = []
    full_time: list[dict[str, Any]] = []
    total_exp_months = 0
    for exp in parsed.get("experience") or []:
        if not isinstance(exp, dict):
            continue
        role_txt = str(exp.get("role") or "")
        org_txt = str(exp.get("organization") or "")
        highlights = [str(h) for h in (exp.get("highlights") or []) if str(h).strip()]
        duration = _extract_duration_months(exp)
        entry = {
            "role": role_txt.strip(),
            "organization": org_txt.strip(),
            "highlights": highlights,
            "duration_months": duration if duration > 0 else None,
        }
        if _INTERN_CUE_RE.search(f"{role_txt} {org_txt}"):
            internships.append(entry)
        else:
            full_time.append(entry)
            total_exp_months += duration

    # Academic/personal projects stay strictly in `projects` (not counted as full-time months)
    projects: list[dict[str, Any]] = []
    for p in parsed.get("projects") or []:
        if not isinstance(p, dict):
            continue
        p_name = str(p.get("name") or "").strip()
        p_summary = str(p.get("summary") or "").strip()
        p_stack = _dedupe_preserve(list(p.get("tech_stack") or _match_techs(f"{p_name} {p_summary}")))
        if p_name:
            projects.append({"name": p_name, "summary": p_summary, "tech_stack": p_stack})

    techs = _dedupe_preserve(list(parsed.get("technologies") or []))
    core_skills = _dedupe_preserve(list(parsed.get("skills") or []))
    all_skills = _dedupe_preserve([*techs, *core_skills])

    languages = [t for t in techs if t in _LANGUAGES]
    frameworks = [t for t in techs if t in _FRAMEWORKS_LIBS]
    databases = [t for t in techs if t in _DATABASES]
    tools = [t for t in techs if t in _TOOLS_PLATFORMS]

    skill_evidence = _infer_skill_evidence(
        all_skills,
        internships=internships,
        full_time=full_time,
        projects=projects,
        listed_techs=techs,
        listed_skills=core_skills,
        raw_text=raw_text,
    )

    missing_fields: list[str] = []
    if not parsed.get("candidate_name"):
        missing_fields.append("candidate_name")
    if not education.get("degree"):
        missing_fields.append("education.degree")
    if not education.get("specialization"):
        missing_fields.append("education.specialization")
    if not education.get("graduation_year"):
        missing_fields.append("education.graduation_year")
    if not projects:
        missing_fields.append("projects")
    if not internships and not full_time:
        missing_fields.append("experience")

    return CandidateProfile(
        resume_id=resume_id,
        candidate_name=str(parsed.get("candidate_name") or "").strip(),
        education=education,
        experience_months=total_exp_months,
        programming_languages=languages,
        frameworks_libraries=frameworks,
        databases=databases,
        tools_platforms=tools,
        technical_skills=techs,
        skills=all_skills,
        skill_evidence=skill_evidence,
        projects=projects,
        internships=internships,
        full_time_experience=full_time,
        certifications=_dedupe_preserve(list(parsed.get("certifications") or [])),
        achievements=_dedupe_preserve(list(parsed.get("achievements") or [])),
        preferred_roles=[],
        preferred_locations=[],
        work_mode=[],
        work_authorization="",
        missing_fields=missing_fields,
        is_user_edited=False,
        extraction_provider=str(parsed.get("extraction_provider") or "offline_heuristic"),
    )


def merge_user_profile_edits(
    base: CandidateProfile, updates: dict[str, Any]
) -> CandidateProfile:
    """Apply user-reviewed corrections cleanly without losing unedited resume evidence."""
    data = base.to_dict()
    if "candidate_name" in updates and updates["candidate_name"] is not None:
        data["candidate_name"] = str(updates["candidate_name"]).strip()
    if isinstance(updates.get("education"), dict):
        merged_edu = dict(data["education"])
        for k in ("degree", "specialization", "college", "graduation_year", "raw"):
            if k in updates["education"]:
                val = updates["education"][k]
                if k == "graduation_year" and val not in (None, ""):
                    try:
                        merged_edu[k] = int(val)
                    except (TypeError, ValueError):
                        merged_edu[k] = None
                else:
                    merged_edu[k] = val if val != "" else None
        data["education"] = merged_edu
    if "experience_months" in updates and updates["experience_months"] is not None:
        data["experience_months"] = max(0, int(updates["experience_months"]))

    list_fields = (
        "programming_languages",
        "frameworks_libraries",
        "databases",
        "tools_platforms",
        "technical_skills",
        "skills",
        "certifications",
        "achievements",
        "preferred_roles",
        "preferred_locations",
        "work_mode",
    )
    for field_name in list_fields:
        if field_name in updates and isinstance(updates[field_name], list):
            data[field_name] = _dedupe_preserve([str(x) for x in updates[field_name]])

    if "work_authorization" in updates and updates["work_authorization"] is not None:
        data["work_authorization"] = str(updates["work_authorization"]).strip()

    # Keep `skills` comprehensive if user edited technical subcategories
    combined = _dedupe_preserve([
        *data["skills"],
        *data["technical_skills"],
        *data["programming_languages"],
        *data["frameworks_libraries"],
        *data["databases"],
        *data["tools_platforms"],
    ])
    data["skills"] = combined
    for sk in combined:
        data["skill_evidence"].setdefault(sk, "listed")

    # Recompute missing fields
    missing: list[str] = []
    if not data["candidate_name"]:
        missing.append("candidate_name")
    if not data["education"].get("degree"):
        missing.append("education.degree")
    if not data["education"].get("specialization"):
        missing.append("education.specialization")
    if not data["education"].get("graduation_year"):
        missing.append("education.graduation_year")
    if not data["projects"]:
        missing.append("projects")
    if not data["internships"] and not data["full_time_experience"]:
        missing.append("experience")
    data["missing_fields"] = missing
    data["is_user_edited"] = True
    return CandidateProfile.from_dict(base.resume_id, data, is_user_edited=True)


def profile_text_for_embedding(profile: CandidateProfile, raw_text: str) -> str:
    """Compact PII-free text representation of the candidate for semantic matching."""
    edu = profile.education
    edu_line = " ".join(
        str(x) for x in (edu.get("degree"), edu.get("specialization"), edu.get("graduation_year")) if x
    )
    proj_lines = " ".join(
        f"{p.get('name', '')}: {p.get('summary', '')}" for p in profile.projects[:6]
    )
    exp_lines = " ".join(
        f"{e.get('role', '')} {e.get('organization', '')} {' '.join(e.get('highlights') or [])}"
        for e in (*profile.full_time_experience[:4], *profile.internships[:4])
    )
    parts = [
        f"Education: {edu_line}" if edu_line else "",
        f"Experience months: {profile.experience_months}",
        f"Skills: {', '.join(profile.skills[:40])}",
        f"Projects: {proj_lines}" if proj_lines else "",
        f"Experience: {exp_lines}" if exp_lines else "",
        f"Preferred roles: {', '.join(profile.preferred_roles)}" if profile.preferred_roles else "",
    ]
    compact = "\n".join(p for p in parts if p).strip()
    if len(compact) < 80:
        compact = strip_pii_for_matching(raw_text)[:3000]
    return compact[:4000]
