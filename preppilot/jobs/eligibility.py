"""Phase 5: Deterministic candidate eligibility engine with explicit evidence."""

from __future__ import annotations

import re
from typing import Any

from preppilot.jobs.models import CandidateProfile, EligibilityResult, EligibilityStatus

_DEGREE_RANK: dict[str, int] = {
    "diploma": 1,
    "bca": 2,
    "b.sc": 2,
    "b.e.": 3,
    "b.tech": 3,
    "mca": 4,
    "m.sc/ms": 4,
    "m.tech": 4,
    "ph.d": 5,
}
_INDIA_MARKERS = (
    "india", "bengaluru", "bangalore", "hyderabad", "pune", "mumbai", "chennai",
    "delhi", "ncr", "gurgaon", "gurugram", "noida", "kolkata", "ahmedabad", "kochi",
)
_CS_SPECS = (
    "computer science", "ai & machine learning", "data science", "information technology",
    "electronics & communication", "electrical engineering",
)


def _infer_candidate_degree_rank(degree: str | None) -> int | None:
    if not degree:
        return None
    low = degree.strip().lower()
    for key, rank in _DEGREE_RANK.items():
        if key in low:
            return rank
    if "bachelor" in low or "b." in low:
        return 3
    if "master" in low or "m." in low:
        return 4
    return None


def _infer_required_degree_rank(edu_req: str | None) -> tuple[int | None, str]:
    if not edu_req:
        return None, ""
    low = edu_req.lower()
    if re.search(r"\bph\.?\s*d\b|doctorate", low):
        return 5, "Ph.D"
    if re.search(r"\b(m\.?\s*tech|m\.?\s*sc|master'?s?|mca)\b", low) and not re.search(r"\b(b\.?\s*tech|b\.?\s*e\b|bachelor'?s?|b\.?\s*sc)\b", low):
        return 4, "Master's degree"
    if re.search(r"\b(b\.?\s*tech|b\.?\s*e\b|b\.?\s*sc|bachelor'?s?|bca|undergraduate)\b", low):
        return 2, "Bachelor's degree"
    return None, edu_req[:60]


def _mentions_cs_branch(text: str) -> bool:
    return bool(re.search(r"\b(computer science|cs\b|cse|software engineering|information technology|it\b|data science|ai|machine learning|related field|equivalent)\b", text.lower()))


def evaluate_eligibility(
    profile: CandidateProfile,
    job: dict[str, Any],
    *,
    preferred_location: str = "",
) -> EligibilityResult:
    """Assess candidate eligibility deterministically; LLM never overrides hard rules."""
    reasons: list[str] = []
    failed: list[str] = []
    uncertain: list[str] = []
    checks: dict[str, dict[str, Any]] = {}

    edu = profile.education or {}
    cand_degree = edu.get("degree")
    cand_spec = edu.get("specialization")
    cand_grad_yr = edu.get("graduation_year")
    cand_exp_mo = int(profile.experience_months or 0)
    cand_intern_count = len(profile.internships or [])

    emp_type = str(job.get("employment_type") or "Not disclosed")
    title = str(job.get("exact_title") or "")
    desc = str(job.get("description") or "")

    # 1. Experience requirement (hard check!)
    min_exp_mo = job.get("experience_min_months")
    exp_text = job.get("experience_text")
    if min_exp_mo is not None:
        if min_exp_mo >= 24 and cand_exp_mo + 6 < min_exp_mo:
            # e.g., 3 years (36m) required vs 0 months fresher -> NOT_ELIGIBLE
            msg = f"Requires {exp_text or f'{min_exp_mo // 12}+ years experience'}; profile shows {cand_exp_mo} full-time months."
            failed.append(msg)
            checks["experience"] = {"status": "fail", "detail": msg}
        elif min_exp_mo > cand_exp_mo and min_exp_mo > 12:
            msg = f"Requests {exp_text or f'{min_exp_mo} months'}; profile shows {cand_exp_mo} full-time months (stretch)."
            uncertain.append(msg)
            checks["experience"] = {"status": "uncertain", "detail": msg}
        else:
            msg = f"Experience requirement met ({exp_text or f'{min_exp_mo}+ months'})."
            checks["experience"] = {"status": "pass", "detail": msg}
    else:
        # Seniority cues in title when JD lacks explicit years
        if (
            re.search(
                r"\b(senior|sr\.?|staff|principal|distinguished|director|vp|vice president|"
                r"head of|lead\b|manager|architect|sde[\s-]?(?:ii|iii|2|3|4)|"
                r"swe[\s-]?(?:ii|iii|2|3|4)|engineer[\s-]?(?:iii|iv|3|4)|l[567])\b",
                title,
                re.IGNORECASE,
            )
            and cand_exp_mo < 36
        ):
            msg = f"Senior title '{title}' likely exceeds {cand_exp_mo} full-time months."
            failed.append(msg)
            checks["experience"] = {"status": "fail", "detail": msg}
        else:
            msg = "Experience requirement not specified in job posting."
            uncertain.append(msg)
            checks["experience"] = {"status": "uncertain", "detail": msg}

    # 2. Graduation year check
    grad_years = [int(y) for y in (job.get("grad_years") or []) if str(y).isdigit()]
    if grad_years:
        if cand_grad_yr is None:
            msg = f"Job targets graduation year(s) {grad_years}, but graduation year is missing from your profile."
            uncertain.append(msg)
            checks["graduation_year"] = {"status": "uncertain", "detail": msg}
        elif int(cand_grad_yr) in grad_years:
            msg = f"Graduation year {cand_grad_yr} matches target batch {grad_years}."
            checks["graduation_year"] = {"status": "pass", "detail": msg}
        else:
            msg = f"Job restricts graduation year to {grad_years}, while your profile shows {cand_grad_yr}."
            failed.append(msg)
            checks["graduation_year"] = {"status": "fail", "detail": msg}
    else:
        checks["graduation_year"] = {"status": "not_specified", "detail": "No graduation year restriction listed."}

    # 3. Degree requirement
    edu_req = job.get("education_req")
    req_rank, req_label = _infer_required_degree_rank(edu_req)
    cand_rank = _infer_candidate_degree_rank(cand_degree)
    if req_rank is not None:
        if cand_rank is None:
            msg = f"Job mentions {req_label}; your degree is missing from profile."
            uncertain.append(msg)
            checks["degree"] = {"status": "uncertain", "detail": msg}
        elif cand_rank >= req_rank:
            msg = f"Degree '{cand_degree}' meets requirement ({req_label})."
            checks["degree"] = {"status": "pass", "detail": msg}
        else:
            msg = f"Job requires {req_label}, whereas your profile shows '{cand_degree}'."
            failed.append(msg)
            checks["degree"] = {"status": "fail", "detail": msg}
    else:
        checks["degree"] = {"status": "not_specified", "detail": "No mandatory degree restriction detected."}

    # 4. Branch / specialization check (only fail if clearly non-overlapping explicit requirement)
    if edu_req and _mentions_cs_branch(edu_req):
        if not cand_spec:
            msg = "Job prefers CS/related branch; specialization is missing from your profile."
            uncertain.append(msg)
            checks["specialization"] = {"status": "uncertain", "detail": msg}
        elif any(s in cand_spec.lower() for s in _CS_SPECS):
            checks["specialization"] = {"status": "pass", "detail": f"Specialization '{cand_spec}' aligns with CS/related requirement."}
        else:
            msg = f"Job references CS/related field; your profile lists '{cand_spec}'."
            uncertain.append(msg)
            checks["specialization"] = {"status": "uncertain", "detail": msg}

    # 5. Internship eligibility
    if emp_type == "Internship":
        if cand_exp_mo >= 36:
            msg = "Internship is typically aimed at students/early-career candidates; profile shows 3+ yrs full-time experience."
            uncertain.append(msg)
            checks["internship"] = {"status": "uncertain", "detail": msg}
        elif cand_grad_yr is not None and cand_grad_yr >= 2025:
            checks["internship"] = {"status": "pass", "detail": f"Student/recent graduate profile ({cand_grad_yr}) fits internship eligibility."}
        elif cand_intern_count > 0 or cand_exp_mo == 0:
            msg = "Graduation year not confirmed; verify active enrollment requirement on employer posting."
            uncertain.append(msg)
            checks["internship"] = {"status": "uncertain", "detail": msg}

    # 6. Work authorization restriction
    wa_req = job.get("work_authorization_req")
    if wa_req:
        if not profile.work_authorization:
            msg = f"Employer specifies work authorization ('{wa_req}'); please confirm your status in profile."
            uncertain.append(msg)
            checks["work_authorization"] = {"status": "uncertain", "detail": msg}
        elif "citizen" in wa_req.lower() and "citizen" not in profile.work_authorization.lower():
            msg = f"Job states '{wa_req}', which may not match your profile work authorization."
            failed.append(msg)
            checks["work_authorization"] = {"status": "fail", "detail": msg}
        else:
            checks["work_authorization"] = {"status": "pass", "detail": "Work authorization note reviewed."}

    # 7. Location & work-mode compatibility
    job_loc = str(job.get("location") or "").lower()
    job_country = str(job.get("country") or "").lower()
    job_mode = str(job.get("work_mode") or "").lower()
    pref_loc = (preferred_location or (profile.preferred_locations[0] if profile.preferred_locations else "")).strip().lower()
    if pref_loc and pref_loc not in ("any", "global", "worldwide", "all", "international"):
        if job_mode == "remote" and ("india" in job_loc or "worldwide" in job_loc or "global" in job_loc or "anywhere" in job_loc or job_loc in ("remote", "not disclosed")):
            checks["location"] = {"status": "pass", "detail": "Remote role compatible with location preference."}
        elif pref_loc == "india" and (job_country == "india" or any(m in job_loc for m in _INDIA_MARKERS)):
            checks["location"] = {"status": "pass", "detail": f"Location matches India ({job.get('location')})."}
        elif pref_loc in job_loc or pref_loc == job_country:
            checks["location"] = {"status": "pass", "detail": f"Location matches '{pref_loc}'."}
        elif job_loc in ("", "not disclosed", "see posting"):
            msg = "Job location not fully specified; verify eligibility on posting."
            uncertain.append(msg)
            checks["location"] = {"status": "uncertain", "detail": msg}
        else:
            msg = f"Location '{job.get('location')}' differs from preferred '{pref_loc}'."
            uncertain.append(msg)
            checks["location"] = {"status": "uncertain", "detail": msg}
    else:
        checks["location"] = {"status": "pass", "detail": f"Open to location '{job.get('location') or 'Not disclosed'}'."}

    if failed:
        status = EligibilityStatus.NOT_ELIGIBLE
        reasons = [*failed, *uncertain[:2]]
    elif uncertain:
        status = EligibilityStatus.POTENTIALLY_ELIGIBLE
        reasons = uncertain[:4]
    else:
        status = EligibilityStatus.ELIGIBLE
        reasons = [v["detail"] for v in checks.values() if v.get("status") == "pass"][:4] or [
            "All detected mandatory requirements align with your profile."
        ]

    return EligibilityResult(
        status=status,
        reasons=reasons,
        failed_mandatory=failed,
        uncertain_checks=uncertain,
        checks=checks,
    )
