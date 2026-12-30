"""Typed domain models for PrepPilot's Job Discovery & Resume Matching module."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class JobStatus(str, Enum):
    """Availability status backed by verifiable evidence."""

    VERIFIED_OPEN = "VERIFIED_OPEN"
    NEEDS_RECHECK = "NEEDS_RECHECK"
    CLOSED = "CLOSED"


class EligibilityStatus(str, Enum):
    """Deterministic candidate eligibility assessment."""

    ELIGIBLE = "ELIGIBLE"
    POTENTIALLY_ELIGIBLE = "POTENTIALLY_ELIGIBLE"
    NOT_ELIGIBLE = "NOT_ELIGIBLE"


class ApplicationStatus(str, Enum):
    """Tracked application lifecycle states."""

    SAVED = "SAVED"
    APPLIED = "APPLIED"
    ASSESSMENT = "ASSESSMENT"
    INTERVIEW = "INTERVIEW"
    OFFER = "OFFER"
    REJECTED = "REJECTED"
    WITHDRAWN = "WITHDRAWN"


SCORE_DISCLAIMER = (
    "Resume Match % is an estimated relevance score based on skill, semantic, project, "
    "education, and location alignment. It is NOT calibrated as a probability of "
    "shortlisting, selection, or receiving an offer."
)


@dataclass(slots=True)
class MatchWeights:
    """Configurable starting-point weights for hybrid resume-to-job relevance scoring."""

    skills: float = 0.35
    semantic: float = 0.25
    projects_experience: float = 0.20
    education_graduation: float = 0.10
    location_work_mode: float = 0.10

    def normalized(self) -> MatchWeights:
        total = (
            self.skills
            + self.semantic
            + self.projects_experience
            + self.education_graduation
            + self.location_work_mode
        )
        if total <= 0:
            return MatchWeights()
        return MatchWeights(
            skills=self.skills / total,
            semantic=self.semantic / total,
            projects_experience=self.projects_experience / total,
            education_graduation=self.education_graduation / total,
            location_work_mode=self.location_work_mode / total,
        )

    def to_dict(self) -> dict[str, float]:
        n = self.normalized()
        return {
            "skills": round(n.skills, 4),
            "semantic": round(n.semantic, 4),
            "projects_experience": round(n.projects_experience, 4),
            "education_graduation": round(n.education_graduation, 4),
            "location_work_mode": round(n.location_work_mode, 4),
        }


@dataclass(slots=True)
class CandidateProfile:
    """Structured, normalized, editable candidate profile derived from a resume."""

    resume_id: str
    candidate_name: str = ""
    education: dict[str, Any] = field(default_factory=dict)
    experience_months: int = 0
    programming_languages: list[str] = field(default_factory=list)
    frameworks_libraries: list[str] = field(default_factory=list)
    databases: list[str] = field(default_factory=list)
    tools_platforms: list[str] = field(default_factory=list)
    technical_skills: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    skill_evidence: dict[str, str] = field(default_factory=dict)  # skill -> "experience" | "project" | "listed" | "mentioned"
    projects: list[dict[str, Any]] = field(default_factory=list)
    internships: list[dict[str, Any]] = field(default_factory=list)
    full_time_experience: list[dict[str, Any]] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    achievements: list[str] = field(default_factory=list)
    preferred_roles: list[str] = field(default_factory=list)
    preferred_locations: list[str] = field(default_factory=list)
    work_mode: list[str] = field(default_factory=list)
    work_authorization: str = ""
    missing_fields: list[str] = field(default_factory=list)
    is_user_edited: bool = False
    extraction_provider: str = "offline_heuristic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, resume_id: str, data: dict[str, Any], *, is_user_edited: bool = False) -> CandidateProfile:
        edu = data.get("education")
        if not isinstance(edu, dict):
            edu = {"degree": None, "specialization": None, "college": None, "graduation_year": None, "raw": str(edu or "")}
        return cls(
            resume_id=resume_id,
            candidate_name=str(data.get("candidate_name") or "").strip(),
            education=dict(edu),
            experience_months=max(0, int(data.get("experience_months") or 0)),
            programming_languages=list(data.get("programming_languages") or []),
            frameworks_libraries=list(data.get("frameworks_libraries") or []),
            databases=list(data.get("databases") or []),
            tools_platforms=list(data.get("tools_platforms") or []),
            technical_skills=list(data.get("technical_skills") or []),
            skills=list(data.get("skills") or []),
            skill_evidence=dict(data.get("skill_evidence") or {}),
            projects=list(data.get("projects") or []),
            internships=list(data.get("internships") or []),
            full_time_experience=list(data.get("full_time_experience") or []),
            certifications=list(data.get("certifications") or []),
            achievements=list(data.get("achievements") or []),
            preferred_roles=list(data.get("preferred_roles") or []),
            preferred_locations=list(data.get("preferred_locations") or []),
            work_mode=list(data.get("work_mode") or []),
            work_authorization=str(data.get("work_authorization") or "").strip(),
            missing_fields=list(data.get("missing_fields") or []),
            is_user_edited=bool(data.get("is_user_edited", is_user_edited)),
            extraction_provider=str(data.get("extraction_provider") or "offline_heuristic"),
        )


@dataclass(slots=True)
class NormalizedJob:
    """Canonical job schema shared across all source adapters and persistence."""

    job_id: str
    canonical_key: str
    employer: str
    exact_title: str
    description: str
    application_url: str
    canonical_url: str
    primary_source: str
    source_type: str  # "official_ats" | "aggregator" | "web_search"
    external_id: str = ""
    required_skills: list[str] = field(default_factory=list)
    preferred_skills: list[str] = field(default_factory=list)
    experience_min_months: int | None = None
    experience_max_months: int | None = None
    experience_text: str | None = None
    education_req: str | None = None
    grad_years: list[int] = field(default_factory=list)
    work_authorization_req: str | None = None
    location: str = "Not disclosed"
    city: str | None = None
    country: str | None = None
    work_mode: str = "Not disclosed"  # "Remote" | "Hybrid" | "On-site" | "Not disclosed"
    employment_type: str = "Not disclosed"  # "Internship" | "Full-time" | "Graduate" | "Entry-level" | "Not disclosed"
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_text: str | None = None
    posted_at: str | None = None
    deadline: str | None = None
    verification_status: str = JobStatus.NEEDS_RECHECK.value
    last_verified_at: str | None = None
    verification_evidence: dict[str, Any] = field(default_factory=dict)
    alt_sources: list[dict[str, Any]] = field(default_factory=list)
    raw_payload: dict[str, Any] = field(default_factory=dict)
    is_demo: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EligibilityResult:
    """Structured eligibility decision with evidence per criterion."""

    status: EligibilityStatus
    reasons: list[str] = field(default_factory=list)
    failed_mandatory: list[str] = field(default_factory=list)
    uncertain_checks: list[str] = field(default_factory=list)
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "reasons": list(self.reasons),
            "failed_mandatory": list(self.failed_mandatory),
            "uncertain_checks": list(self.uncertain_checks),
            "checks": dict(self.checks),
        }
