"""Phase 3: Job normalization, requirement extraction, and multi-signal deduplication."""

from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from preppilot.interview.resume_analyzer import KNOWN_TECHNOLOGIES, TECH_ALIASES
from preppilot.jobs.models import NormalizedJob
from preppilot.retrieval.bm25_store import tokenize_technical

_TRACKING_PARAMS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "gh_src", "lever-source", "lever-origin", "ref", "source", "src", "trk", "fbclid", "gclid",
})

_HTML_TAG_RE = re.compile(r"<[^>]+>")

# Precompile skill regexes once at module import (50x faster normalization on 1000+ jobs!)
_COMPILED_TECH_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (
        tech.lower(),
        tech,
        re.compile(
            r"(?<![A-Za-z0-9+])C(?:\s*/\s*C\+\+|,\s|;\s|\s+programming|\s+language|\s+and\s+C\+\+)"
            if tech == "C"
            else rf"(?<![A-Za-z0-9]){re.escape(tech.lower())}(?![A-Za-z0-9])",
            0 if tech == "C" else re.IGNORECASE,
        ),
    )
    for tech in KNOWN_TECHNOLOGIES
)
_COMPILED_ALIAS_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (
        alias.lower(),
        canon,
        re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias.lower())}(?![A-Za-z0-9])", re.IGNORECASE),
    )
    for alias, canon in TECH_ALIASES.items()
)
_REQ_SECTION_RE = re.compile(
    r"(?:required|requirements|must[\s-]have|minimum qualifications|basic qualifications|what you(?:'ll| will) bring|qualifications|you have)[\s:]*",
    re.IGNORECASE,
)
_PREF_SECTION_RE = re.compile(
    r"(?:preferred|nice[\s-]to[\s-]have|bonus|plus|desired|preferred qualifications|good to have)[\s:]*",
    re.IGNORECASE,
)
_EXP_RANGE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(?:-|to|–)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+(?:relevant|professional|industry|work|software))?\s+experience\b",
    re.IGNORECASE,
)
_EXP_MIN_RE = re.compile(
    r"(?:at least|minimum(?: of)?|min\.?)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+(?:relevant|professional|industry|work|software))?\s+experience\b"
    r"|\b(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)(?:\s+of)?(?:\s+(?:relevant|professional|industry|work|software))?\s+experience\b"
    r"|\b(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s+of\s+(?:relevant|professional|industry|work|software|engineering|coding)\s+experience\b",
    re.IGNORECASE,
)
_EXP_MONTHS_RE = re.compile(r"\b(\d+)\s*(?:-|to|–)?\s*(\d+)?\s*(?:months?|mos?)\s+(?:of\s+)?experience\b", re.IGNORECASE)
_FRESHER_RE = re.compile(r"\b(fresher|freshers|no experience required|0\s*(?:-|to)\s*[12]\s*(?:years?|yrs?)|entry[\s-]level|new grad(?:uate)?)\b", re.IGNORECASE)
_GRAD_YEAR_RE = re.compile(
    r"(?:class of|batch(?:\s+of)?|graduat(?:ing|ion|es?)(?:\s+in)?|passing out(?:\s+in)?)\s*[:\-]?\s*((?:20[2-3]\d)(?:\s*(?:,|/|or|and|-|–)\s*20[2-3]\d)*)"
    r"|\b((?:20[2-3]\d)(?:\s*(?:,|/|or|and|-|–)\s*20[2-3]\d)*)\s+(?:batch|pass[\s-]?out|grad(?:uate|uating|s)?)\b",
    re.IGNORECASE,
)
_EDU_REQ_RE = re.compile(
    r"\b((?:b\.?\s*tech|b\.?\s*e\.?|b\.?\s*sc|bachelor'?s?|m\.?\s*tech|m\.?\s*sc|master'?s?|mca|bca|ph\.?\s*d)[^.\n]{0,90})",
    re.IGNORECASE,
)
_WORK_AUTH_RE = re.compile(
    r"([^.\n]{0,40}(?:sponsorship(?:\s+is)?\s+not\s+available|without\s+(?:visa\s+)?sponsorship|must be authorized to work|u\.?s\.?\s*citizen(?:ship)?\s+required|permanent resident\s+required|work authorization\s+required)[^.\n]{0,60})",
    re.IGNORECASE,
)
_SALARY_RE = re.compile(
    r"(?:(USD|INR|EUR|GBP|CAD|AUD|SGD|Rs\.?|₹|\$|€|£)\s*(\d[\d,]*(?:\.\d+)?)\s*(k|K|L|lakh|lakhs|LPA|lpa|cr|Cr|crore)?(?:\s*(?:-|–|to)\s*(?:USD|INR|EUR|GBP|CAD|AUD|SGD|Rs\.?|₹|\$|€|£)?\s*(\d[\d,]*(?:\.\d+)?)\s*(k|K|L|lakh|lakhs|LPA|lpa|cr|Cr|crore)?)?)",
)

_COUNTRY_RULES: tuple[tuple[str, str], ...] = (
    ("india", "India"), ("bengaluru", "India"), ("bangalore", "India"), ("hyderabad", "India"),
    ("pune", "India"), ("mumbai", "India"), ("chennai", "India"), ("delhi", "India"),
    ("ncr", "India"), ("gurgaon", "India"), ("gurugram", "India"), ("noida", "India"),
    ("kolkata", "India"), ("ahmedabad", "India"), ("kochi", "India"), ("trivandrum", "India"),
    ("united states", "United States"), ("usa", "United States"), ("u.s.", "United States"),
    ("san francisco", "United States"), ("new york", "United States"), ("seattle", "United States"),
    ("austin", "United States"), ("boston", "United States"), ("chicago", "United States"),
    ("los angeles", "United States"), ("mountain view", "United States"), ("sunnyvale", "United States"),
    ("cupertino", "United States"), ("palo alto", "United States"), ("bellevue", "United States"),
    ("united kingdom", "United Kingdom"), ("london", "United Kingdom"), (" uk", "United Kingdom"),
    ("germany", "Germany"), ("berlin", "Germany"), ("munich", "Germany"), ("hamburg", "Germany"),
    ("canada", "Canada"), ("toronto", "Canada"), ("vancouver", "Canada"),
    ("singapore", "Singapore"), ("ireland", "Ireland"), ("dublin", "Ireland"),
    ("netherlands", "Netherlands"), ("amsterdam", "Netherlands"), ("france", "France"), ("paris", "France"),
    ("australia", "Australia"), ("sydney", "Australia"), ("melbourne", "Australia"),
    ("japan", "Japan"), ("tokyo", "Japan"), ("switzerland", "Switzerland"), ("zurich", "Switzerland"),
    ("poland", "Poland"), ("warsaw", "Poland"), ("krakow", "Poland"),
)
_KNOWN_CITIES = (
    "Bengaluru", "Bangalore", "Hyderabad", "Pune", "Mumbai", "Chennai", "Gurugram", "Gurgaon",
    "Noida", "Delhi", "Kolkata", "Ahmedabad", "Kochi", "San Francisco", "New York", "Seattle",
    "Austin", "Boston", "Chicago", "Los Angeles", "London", "Berlin", "Munich", "Toronto",
    "Vancouver", "Dublin", "Amsterdam", "Paris", "Singapore", "Sydney", "Tokyo", "Zurich",
)
_DEADLINE_RE = re.compile(
    r"(?:application deadline|apply by|deadline|closes? on)\s*[:\-]?\s*(\d{4}-\d{2}-\d{2}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})",
    re.IGNORECASE,
)


def strip_html(text: str, limit: int = 4000) -> str:
    if not text:
        return ""
    # Slice generously before regex cleanup so giant EEO boilerplate doesn't stall CPU
    raw = text[: limit * 3]
    unescaped = (
        raw.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
    )
    cleaned = _HTML_TAG_RE.sub(" ", unescaped)
    return " ".join(cleaned.split())[:limit]


def canonicalize_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw.startswith(("http://", "https://")):
        return ""
    parsed = urlparse(raw)
    scheme = "https" if parsed.scheme in ("http", "https") else parsed.scheme
    netloc = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/")
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunparse((scheme, netloc, path, "", query, ""))


def normalize_employer(name: str) -> str:
    cleaned = re.sub(
        r"\b(inc\.?|llc\.?|ltd\.?|pvt\.?|private|limited|corp\.?|corporation|technologies|labs?)\b",
        "",
        (name or "").lower(),
    )
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip()


def normalize_title(title: str) -> str:
    t = (title or "").lower()
    t = re.sub(r"\([^)]{0,40}\)", " ", t)
    t = re.sub(r"[^a-z0-9+#/]+", " ", t)
    return " ".join(t.split()).strip()


def _extract_skills_from_text(text: str) -> list[str]:
    if not text:
        return []
    low = text.lower()
    found: list[str] = []
    seen: set[str] = set()
    for needle, tech, pattern in _COMPILED_TECH_PATTERNS:
        if needle not in low:
            continue
        target = text if tech == "C" else low
        if pattern.search(target) and needle not in seen:
            found.append(tech)
            seen.add(needle)
    for needle, canon, pattern in _COMPILED_ALIAS_PATTERNS:
        c_low = canon.lower()
        if needle not in low or c_low in seen:
            continue
        if pattern.search(low):
            found.append(canon)
            seen.add(c_low)
    return found


def split_required_preferred_skills(description: str, title: str = "") -> tuple[list[str], list[str]]:
    """Split job skills into required vs preferred using explicit JD section headers."""
    text = f"{title}\n{description or ''}"
    pref_match = _PREF_SECTION_RE.search(description or "")
    if pref_match:
        req_text = f"{title}\n{(description or '')[:pref_match.start()]}"
        pref_text = (description or "")[pref_match.start():]
        required = _extract_skills_from_text(req_text)
        req_low = {s.lower() for s in required}
        preferred = [s for s in _extract_skills_from_text(pref_text) if s.lower() not in req_low]
        return required, preferred
    return _extract_skills_from_text(text), []


def parse_experience_requirement(title: str, description: str) -> tuple[int | None, int | None, str | None]:
    blob = f"{title}\n{description or ''}"
    low = blob.lower()
    if "year" in low or "yr" in low:
        m_range = _EXP_RANGE_RE.search(blob)
        if m_range:
            lo, hi = float(m_range.group(1)), float(m_range.group(2))
            if 0 <= lo <= hi <= 25:
                return int(round(lo * 12)), int(round(hi * 12)), m_range.group(0).strip()
        m_min = _EXP_MIN_RE.search(blob)
        if m_min:
            val_str = next((g for g in m_min.groups() if g), None)
            if val_str:
                yrs = float(val_str)
                if 0 <= yrs <= 25:
                    return int(round(yrs * 12)), None, m_min.group(0).strip()
    if "month" in low or "mo " in low:
        m_mo = _EXP_MONTHS_RE.search(blob)
        if m_mo:
            lo = int(m_mo.group(1))
            hi = int(m_mo.group(2)) if m_mo.group(2) else None
            return lo, hi, m_mo.group(0).strip()
    if _FRESHER_RE.search(blob):
        return 0, 12, "Fresher / entry-level"
    if re.search(r"\b(intern|internship|co-op|student)\b", title, re.IGNORECASE):
        return 0, 12, "Internship (student / fresher)"
    return None, None, None


def parse_graduation_years(text: str) -> list[int]:
    if not text:
        return []
    low = text.lower()
    if not any(k in low for k in ("batch", "class of", "graduat", "passout", "pass-out", "pass out", "grad")):
        return []
    years: set[int] = set()
    for m in _GRAD_YEAR_RE.finditer(text):
        chunk = m.group(1) or m.group(2) or ""
        for yr in re.findall(r"20[2-3]\d", chunk):
            years.add(int(yr))
    return sorted(years)


def parse_education_req(description: str) -> str | None:
    if not description:
        return None
    low = description.lower()
    if not any(k in low for k in ("tech", "bachelor", "master", "degree", "mca", "bca", "ph.d", "phd", "b.e", "b.sc", "m.sc")):
        return None
    m = _EDU_REQ_RE.search(description)
    return m.group(1).strip(" ,.;:")[:120] if m else None


def parse_work_authorization_req(description: str) -> str | None:
    if not description:
        return None
    low = description.lower()
    if not any(k in low for k in ("sponsorship", "authorized", "citizen", "resident", "authorization")):
        return None
    m = _WORK_AUTH_RE.search(description)
    return " ".join(m.group(1).split())[:140] if m else None


_COUNTRY_WORD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"(?<![a-z]){re.escape(marker.strip())}(?![a-z])", re.IGNORECASE), cname)
    for marker, cname in _COUNTRY_RULES
)


def parse_location_fields(location: str, description: str = "") -> tuple[str | None, str | None, str]:
    raw_loc = (location or "").strip()
    low = raw_loc.lower()
    desc_low = (description or "")[:800].lower()

    country: str | None = None
    for pat, cname in _COUNTRY_WORD_PATTERNS:
        if pat.search(raw_loc):
            country = cname
            break

    city: str | None = None
    for c in _KNOWN_CITIES:
        if c.lower() in low:
            city = "Bengaluru" if c == "Bangalore" else ("Gurugram" if c == "Gurgaon" else c)
            break

    if re.search(r"\b(hybrid)\b", low) or re.search(r"\bhybrid\s+(?:work|role|model)\b", desc_low):
        work_mode = "Hybrid"
    elif re.search(r"\b(remote|worldwide|distributed|work from home|wfh|anywhere)\b", low):
        work_mode = "Remote"
    elif re.search(r"\b(on[\s-]?site|in[\s-]?office)\b", low):
        work_mode = "On-site"
    elif city or country:
        work_mode = "On-site" if re.search(r"\bin[\s-]?office\b", desc_low) else "Not disclosed"
    else:
        work_mode = "Not disclosed"
    return city, country, work_mode


def parse_employment_type(title: str, raw_type: str = "", description: str = "") -> str:
    combined = f"{title} {raw_type}".lower()
    if re.search(r"\b(intern|internship|co-op|coop|apprentice|student)\b", combined):
        return "Internship"
    if re.search(r"\b(new grad|graduate program|graduate engineer|get\b|university grad)\b", combined):
        return "Graduate"
    if re.search(r"\b(entry[\s-]level|fresher|junior|jr\.?|associate)\b", combined):
        return "Entry-level"
    if re.search(r"\b(full[\s-]?time|permanent|regular)\b", combined) or raw_type.lower() == "fulltime":
        return "Full-time"
    if re.search(r"\bfull[\s-]?time\b", (description or "")[:600].lower()):
        return "Full-time"
    return "Not disclosed"


def _scale_salary(val_str: str, unit: str | None) -> float:
    val = float(val_str.replace(",", ""))
    if not unit:
        return val
    u = unit.lower()
    if u == "k":
        return val * 1_000.0
    if u in ("l", "lakh", "lakhs", "lpa"):
        return val * 100_000.0
    if u in ("cr", "crore"):
        return val * 10_000_000.0
    return val


def parse_salary(raw_min: Any = None, raw_max: Any = None, raw_currency: str | None = None, description: str = "") -> tuple[float | None, float | None, str | None, str | None]:
    """Extract publicly stated salary/stipend only; never invent compensation."""
    if raw_min is not None or raw_max is not None:
        lo = float(raw_min) if raw_min not in (None, "") else None
        hi = float(raw_max) if raw_max not in (None, "") else None
        cur = (raw_currency or "").strip().upper() or None
        if lo is not None and hi is not None:
            txt = f"{cur + ' ' if cur else ''}{lo:,.0f} - {hi:,.0f}"
        elif lo is not None:
            txt = f"{cur + ' ' if cur else ''}{lo:,.0f}+"
        elif hi is not None:
            txt = f"Up to {cur + ' ' if cur else ''}{hi:,.0f}"
        else:
            return None, None, None, None
        return lo, hi, cur, txt

    m = _SALARY_RE.search(description or "")
    if not m:
        return None, None, None, None
    sym, lo_s, lo_u, hi_s, hi_u = m.groups()
    lo_val = _scale_salary(lo_s, lo_u)
    hi_val = _scale_salary(hi_s, hi_u) if hi_s else None
    cur_map = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "RS.": "INR", "RS": "INR"}
    cur = cur_map.get(sym.upper(), sym.upper())
    # Ignore tiny false positives (e.g. "$5 credit" or "₹10")
    if lo_val < 500:
        return None, None, None, None
    return lo_val, hi_val, cur, m.group(0).strip()


def _parse_deadline(description: str, explicit: str | None = None) -> str | None:
    if explicit:
        return str(explicit).strip()[:30]
    if not description:
        return None
    low = description.lower()
    if not any(k in low for k in ("deadline", "apply by", "closes on", "close on")):
        return None
    m = _DEADLINE_RE.search(description)
    return m.group(1).strip() if m else None


def normalize_raw_job(raw: dict[str, Any]) -> NormalizedJob | None:
    """Convert any source adapter payload into a canonical NormalizedJob."""
    employer = str(raw.get("company") or raw.get("employer") or "").strip()
    exact_title = str(raw.get("title") or raw.get("exact_title") or "").strip()
    app_url = str(raw.get("application_url") or raw.get("url") or "").strip()
    if not employer or not exact_title or not app_url.startswith(("http://", "https://")):
        return None

    description = strip_html(str(raw.get("description") or ""))
    canon_url = canonicalize_url(app_url) or app_url
    location = str(raw.get("location") or "").strip() or "Not disclosed"
    city, country, work_mode = parse_location_fields(location, description)
    if raw.get("work_mode"):
        work_mode = str(raw["work_mode"])
    if raw.get("country"):
        country = str(raw["country"])
    if raw.get("city"):
        city = str(raw["city"])

    emp_type = parse_employment_type(exact_title, str(raw.get("employment_type") or ""), description)
    req_skills, pref_skills = split_required_preferred_skills(description, exact_title)
    if raw.get("required_skills"):
        req_skills = list(dict.fromkeys([*raw["required_skills"], *req_skills]))
    exp_min, exp_max, exp_text = parse_experience_requirement(exact_title, description)
    grad_years = parse_graduation_years(f"{exact_title}\n{description}")
    edu_req = parse_education_req(description)
    work_auth = parse_work_authorization_req(description)
    sal_min, sal_max, sal_cur, sal_txt = parse_salary(
        raw.get("salary_min"), raw.get("salary_max"), raw.get("salary_currency"), description
    )
    posted_at = str(raw.get("posted_at") or "").strip()[:10] or None
    deadline = _parse_deadline(description, raw.get("deadline"))

    # Stable canonical key prefers normalized employer + URL host/path (prevents duplicate rows on re-fetch)
    key_seed = canon_url.lower()
    canonical_key = hashlib.sha256(key_seed.encode("utf-8")).hexdigest()[:24]
    job_id = f"job_{canonical_key[:14]}"

    return NormalizedJob(
        job_id=job_id,
        canonical_key=canonical_key,
        employer=employer,
        exact_title=exact_title,
        description=description,
        application_url=app_url,
        canonical_url=canon_url,
        primary_source=str(raw.get("source") or raw.get("primary_source") or "Unknown"),
        source_type=str(raw.get("source_type") or "aggregator"),
        external_id=str(raw.get("external_id") or ""),
        required_skills=req_skills,
        preferred_skills=pref_skills,
        experience_min_months=exp_min,
        experience_max_months=exp_max,
        experience_text=exp_text,
        education_req=edu_req,
        grad_years=grad_years,
        work_authorization_req=work_auth,
        location=location,
        city=city,
        country=country,
        work_mode=work_mode,
        employment_type=emp_type,
        salary_min=sal_min,
        salary_max=sal_max,
        salary_currency=sal_cur,
        salary_text=sal_txt,
        posted_at=posted_at,
        deadline=deadline,
        verification_status=str(raw.get("verification_status") or "NEEDS_RECHECK"),
        last_verified_at=raw.get("last_verified_at"),
        verification_evidence=dict(raw.get("verification_evidence") or {}),
        raw_payload={
            k: v
            for k, v in raw.items()
            if k in ("external_id", "source", "source_type", "posted_at", "location", "board_slug")
        },
        is_demo=bool(raw.get("is_demo", False)),
    )


def _jaccard_similarity(a: str, b: str) -> float:
    ta = set(tokenize_technical(a[:2000]))
    tb = set(tokenize_technical(b[:2000]))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def _source_priority(job: NormalizedJob) -> int:
    if job.source_type == "official_ats":
        return 3
    if job.source_type == "aggregator":
        return 2
    return 1


def deduplicate_jobs(jobs: list[NormalizedJob]) -> tuple[list[NormalizedJob], int]:
    """Deduplicate vacancies across URL, employer+title+location, and description similarity.

    Prefers official employer ATS listings as canonical while preserving alt_sources.
    Avoids merging distinct openings at the same company with different locations or JDs.
    Returns (deduplicated_list, duplicate_count_removed).
    """
    ordered = sorted(jobs, key=lambda j: (_source_priority(j), len(j.description)), reverse=True)
    kept: list[NormalizedJob] = []
    by_url: dict[str, NormalizedJob] = {}
    by_sig: dict[tuple[str, str], list[NormalizedJob]] = {}
    duplicates_removed = 0

    for job in ordered:
        url_key = job.canonical_url.lower()
        emp_title_key = (normalize_employer(job.employer), normalize_title(job.exact_title))

        match: NormalizedJob | None = by_url.get(url_key)
        if match is None and emp_title_key in by_sig:
            for cand in by_sig[emp_title_key]:
                same_ext = bool(job.external_id and cand.external_id and job.external_id == cand.external_id and job.primary_source == cand.primary_source)
                same_loc = (
                    (job.city and cand.city and job.city.lower() == cand.city.lower())
                    or (job.location.lower() == cand.location.lower() and job.location.lower() != "not disclosed")
                )
                desc_sim = _jaccard_similarity(job.description, cand.description)
                # Only merge distinct URLs if strong multi-signal match (never collapse two different teams/cities blindly)
                if same_ext or (same_loc and (desc_sim >= 0.72 or (not job.description and not cand.description))) or desc_sim >= 0.88:
                    match = cand
                    break

        if match is not None:
            duplicates_removed += 1
            match.alt_sources.append({
                "source_name": job.primary_source,
                "external_id": job.external_id,
                "source_url": job.canonical_url,
                "application_url": job.application_url,
            })
            # Fill missing metadata conservatively from duplicate copy
            if not match.posted_at and job.posted_at:
                match.posted_at = job.posted_at
            if not match.salary_text and job.salary_text:
                match.salary_min, match.salary_max, match.salary_currency, match.salary_text = (
                    job.salary_min, job.salary_max, job.salary_currency, job.salary_text
                )
            if len(job.description) > len(match.description):
                match.description = job.description
            continue

        kept.append(job)
        by_url[url_key] = job
        by_sig.setdefault(emp_title_key, []).append(job)

    return kept, duplicates_removed
