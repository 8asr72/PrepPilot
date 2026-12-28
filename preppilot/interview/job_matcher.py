"""Resume-to-role suitability ranking and zero-hallucination live job link discovery."""

from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus, urlparse

import httpx

from preppilot.db.sqlite_store import SQLiteStore
from preppilot.interview.resume_reviewer import ROLE_SKILL_PROFILES, _clamp_int
from preppilot.llm import prompts
from preppilot.llm.groq_client import GroqLLMClient

logger = logging.getLogger(__name__)

# Curated public ATS boards (no API key required). Individual 404/timeouts skip cleanly.
GREENHOUSE_BOARDS: tuple[tuple[str, str], ...] = (
    ("Anthropic", "anthropic"),
    ("Databricks", "databricks"),
    ("Stripe", "stripe"),
    ("Cloudflare", "cloudflare"),
    ("Coinbase", "coinbase"),
    ("GitLab", "gitlab"),
    ("Airbnb", "airbnb"),
    ("Dropbox", "dropbox"),
    ("DoorDash", "doordash"),
    ("Figma", "figma"),
    ("Duolingo", "duolingo"),
    ("MongoDB", "mongodb"),
    ("Elastic", "elastic"),
    ("Reddit", "reddit"),
    ("Discord", "discord"),
    ("Scale AI", "scaleai"),
    ("Twilio", "twilio"),
    ("Robinhood", "robinhood"),
)

ASHBY_BOARDS: tuple[tuple[str, str], ...] = (
    ("OpenAI", "openai"),
    ("Perplexity", "perplexity"),
    ("Cohere", "cohere"),
    ("Notion", "notion"),
    ("Ramp", "ramp"),
    ("Linear", "linear"),
    ("LangChain", "langchain"),
)

LEVER_BOARDS: tuple[tuple[str, str], ...] = (
    ("Palantir", "palantir"),
    ("Spotify", "spotify"),
)

# Official career portal search URLs (real search pages, never fabricated posting IDs).
COMPANY_CAREER_PORTALS: tuple[tuple[str, str], ...] = (
    ("Apple", "https://jobs.apple.com/en-in/search?search={q}"),
    ("Chubb", "https://careers.chubb.com/global/en/search-results?keywords={q}"),
    ("Google", "https://www.google.com/about/careers/applications/jobs/results/?q={q}"),
    ("Microsoft", "https://jobs.careers.microsoft.com/global/en/search?q={q}"),
    ("Amazon", "https://www.amazon.jobs/en/search?base_query={q}"),
    ("NVIDIA", "https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite?q={q}"),
    ("Adobe", "https://careers.adobe.com/us/en/search-results?keywords={q}"),
    ("Oracle", "https://eeho.fa.us2.oraclecloud.com/hcmUI/CandidateExperience/en/sites/CX_1/requisitions?keyword={q}"),
    ("Goldman Sachs", "https://www.goldmansachs.com/careers/students/programs-and-internships"),
    ("JPMorgan Chase", "https://jpmc.fa.oraclecloud.com/hcmUI/CandidateExperience/en/sites/CX_1001/requisitions?keyword={q}"),
)

_JOB_URL_MARKERS = (
    "jobs.",
    "careers.",
    "apply.",
    "greenhouse.io",
    "lever.co",
    "ashbyhq.com",
    "myworkdayjobs.com",
    "oraclecloud.com/hcmui/candidateexperience",
    "amazon.jobs",
    "smartrecruiters.com",
    "icims.com",
    "linkedin.com/jobs",
    "indeed.com/viewjob",
    "internshala.com",
    "naukri.com/job-listings",
    "wellfound.com/jobs",
    "apple.com/careers",
    "apple.com/en-",
    "chubb.com",
    "arbeitnow.com/jobs",
    "remotive.com/remote-jobs",
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_INTERN_RE = re.compile(r"\b(intern|internship|co-op|coop|trainee|apprentice)\b", re.IGNORECASE)
_ENTRY_RE = re.compile(r"\b(new grad|graduate|junior|jr\.?|entry|associate|fresher|university|early career|engineer i\b|sde i\b|sde-1|sde 1)\b", re.IGNORECASE)
_SENIOR_RE = re.compile(r"\b(staff|principal|director|vp|vice president|head of|lead\b|manager|architect|senior|sr\.?|distinguished)\b", re.IGNORECASE)
_TECH_TITLE_RE = re.compile(
    r"\b(engineer|developer|sde|intern|scientist|analyst|machine learning|ml|ai|llm|data|software|backend|frontend|full[\s-]?stack|python|java|cloud|devops|qa|sdet|research|nlp)\b",
    re.IGNORECASE,
)

# Role-specific title tokens used for matching postings to top recommended roles.
ROLE_SEARCH_KEYWORDS: dict[str, list[str]] = {
    "AI/ML Intern": ["ai", "ml", "machine learning", "deep learning", "nlp", "intern", "data science intern"],
    "Machine Learning Engineer": ["machine learning", "ml engineer", "ai engineer", "deep learning", "applied scientist"],
    "Generative AI / LLM Engineer": ["llm", "generative ai", "genai", "ai engineer", "rag", "nlp", "agent"],
    "Software Development Engineer (SDE)": ["software development engineer", "sde", "software engineer", "swe"],
    "Software Developer": ["software developer", "software engineer", "application developer", "developer"],
    "Backend Engineer": ["backend", "back-end", "api engineer", "server", "platform engineer", "python", "java"],
    "Full-Stack Developer": ["full stack", "full-stack", "fullstack", "web developer"],
    "Frontend Developer": ["frontend", "front-end", "ui engineer", "react"],
    "Data Scientist": ["data scientist", "data science", "applied scientist", "ml"],
    "Data Analyst": ["data analyst", "analytics", "business intelligence", "bi analyst"],
    "Cloud / DevOps Engineer": ["devops", "cloud", "sre", "site reliability", "infrastructure", "platform"],
    "QA / SDET": ["qa", "sdet", "test engineer", "quality", "automation engineer"],
}

_CACHE_LOCK = threading.RLock()
_FEED_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_CACHE_TTL_SECONDS = 1800  # 30 minutes for ATS boards
_REMOTIVE_TTL_SECONDS = 3600  # 60 minutes (respects Remotive's polite rate limits)


def _strip_html(text: str, limit: int = 1200) -> str:
    if not text:
        return ""
    cleaned = _HTML_TAG_RE.sub(" ", text)
    return " ".join(cleaned.split())[:limit]


def _format_ts(val: Any) -> str:
    if not val:
        return ""
    if isinstance(val, (int, float)):
        ts = val / 1000.0 if val > 10_000_000_000 else float(val)
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        except (ValueError, OSError):
            return ""
    if isinstance(val, str):
        return val[:10]
    return ""


def _cache_get(key: str, ttl: int) -> list[dict[str, Any]] | None:
    with _CACHE_LOCK:
        entry = _FEED_CACHE.get(key)
        if entry is None:
            return None
        ts, items = entry
        if (time.monotonic() - ts) > ttl:
            _FEED_CACHE.pop(key, None)
            return None
        return list(items)


def _cache_set(key: str, items: list[dict[str, Any]]) -> None:
    with _CACHE_LOCK:
        _FEED_CACHE[key] = (time.monotonic(), list(items))


def _infer_candidate_level(raw_text: str, preferred_level: str) -> str:
    if preferred_level and preferred_level != "any":
        return preferred_level
    low = raw_text.lower()
    if any(k in low for k in ("student", "final-year", "final year", "undergraduate", "b.tech", "b.e ", "2026", "2027", "2028", "intern")):
        return "intern"
    if any(k in low for k in ("senior", "staff", "5+ years", "6+ years", "7+ years", "lead engineer")):
        return "mid"
    return "entry"


def _heuristic_recommend_roles(
    *,
    raw_text: str,
    parsed: dict[str, Any],
    preferred_level: str = "any",
) -> dict[str, Any]:
    level = _infer_candidate_level(raw_text, preferred_level)
    low = raw_text.lower()
    resume_items = list(
        dict.fromkeys([*(parsed.get("technologies") or []), *(parsed.get("skills") or [])])
    )
    resume_items_low = {s.lower() for s in resume_items}

    def _present(term: str) -> bool:
        tl = term.lower()
        if tl in resume_items_low:
            return True
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(tl)}(?![A-Za-z0-9])", low))

    ranked: list[dict[str, Any]] = []
    for role, prof in ROLE_SKILL_PROFILES.items():
        # Adjust level label gracefully for student/intern profiles
        if level == "intern" and role == "Machine Learning Engineer":
            continue  # AI/ML Intern already captures student ML fit cleanly
        core = prof["core"]
        bonus = prof["bonus"]
        proj_kw = prof["project_keywords"]

        matched_core = [t for t in core if _present(t)]
        missing_core = [t for t in core if not _present(t)]
        matched_bonus = [t for t in bonus if _present(t) and t not in matched_core]

        proj_blob = " ".join(
            f"{p.get('name', '')} {p.get('summary', '')}"
            for p in (parsed.get("projects") or [])
        ).lower()
        proj_hits = sum(1 for kw in proj_kw if kw in proj_blob)

        core_score = (len(matched_core) / max(1, len(core))) * 68.0
        bonus_score = min(17.0, len(matched_bonus) * 3.5)
        proj_score = min(15.0, proj_hits * 3.5)
        total = _clamp_int(core_score + bonus_score + proj_score)

        # Slightly boost intern role match for students
        if level == "intern" and "intern" in role.lower() and total >= 30:
            total = min(98, total + 8)

        matched_display = list(dict.fromkeys([*matched_core, *matched_bonus]))[:8]
        role_level = "intern" if "intern" in role.lower() else ("entry" if level in ("intern", "entry") else "mid")
        ranked.append(
            {
                "role": role,
                "match_score": total,
                "level": role_level,
                "why_it_fits": (
                    f"Matches {len(matched_core)}/{len(core)} core skills"
                    + (f" ({', '.join(matched_core[:4])})" if matched_core else "")
                    + (f" and {proj_hits} project signal(s)." if proj_hits else ".")
                ),
                "matched_skills": matched_display,
                "missing_skills": missing_core[:5],
                "search_keywords": ROLE_SEARCH_KEYWORDS.get(role, [role.lower()]),
            }
        )

    ranked.sort(key=lambda r: r["match_score"], reverse=True)
    top = ranked[:5]
    top_names = ", ".join(r["role"] for r in top[:3])
    return {
        "profile_summary": (
            f"Based on your detected skills ({', '.join(resume_items[:6]) or 'general CS'}) "
            f"and projects, your strongest target tracks are **{top_names}**."
        ),
        "recommended_roles": top,
        "target_company_types": [
            "Product tech companies & AI labs",
            "FinTech & insurance technology (e.g., Chubb, Goldman Sachs, Stripe)",
            "Enterprise software & cloud firms",
        ],
        "recommendation_provider": "offline_matcher",
    }


def _fetch_greenhouse(company: str, slug: str, timeout: float = 5.0) -> list[dict[str, Any]]:
    cache_key = f"gh:{slug}"
    cached = _cache_get(cache_key, _CACHE_TTL_SECONDS)
    if cached is not None:
        return cached
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"
    items: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                return []
            data = resp.json()
        for j in data.get("jobs", []):
            title = (j.get("title") or "").strip()
            abs_url = (j.get("absolute_url") or "").strip()
            if not title or not abs_url.startswith("http") or not _TECH_TITLE_RE.search(title):
                continue
            loc = ((j.get("location") or {}).get("name") or "").strip() or "See posting"
            items.append(
                {
                    "title": title,
                    "company": company,
                    "location": loc,
                    "url": abs_url,
                    "source": "Greenhouse ATS",
                    "source_type": "live_ats",
                    "posted_at": _format_ts(j.get("updated_at") or j.get("first_published")),
                    "description": _strip_html(j.get("content", "")),
                }
            )
    except Exception as exc:
        logger.debug("Greenhouse fetch skipped for %s: %s", slug, exc)
        return []
    _cache_set(cache_key, items)
    return items


def _fetch_ashby(company: str, slug: str, timeout: float = 5.0) -> list[dict[str, Any]]:
    cache_key = f"ashby:{slug}"
    cached = _cache_get(cache_key, _CACHE_TTL_SECONDS)
    if cached is not None:
        return cached
    url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    items: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                return []
            data = resp.json()
        for j in data.get("jobs", []):
            title = (j.get("title") or "").strip()
            job_url = (j.get("jobUrl") or j.get("applyUrl") or "").strip()
            if not title or not job_url.startswith("http") or not _TECH_TITLE_RE.search(title):
                continue
            loc = (j.get("location") or "").strip() or ("Remote" if j.get("isRemote") else "See posting")
            items.append(
                {
                    "title": title,
                    "company": company,
                    "location": loc,
                    "url": job_url,
                    "source": "Ashby ATS",
                    "source_type": "live_ats",
                    "posted_at": _format_ts(j.get("publishedAt")),
                    "description": _strip_html(j.get("descriptionPlain") or j.get("descriptionHtml") or ""),
                }
            )
    except Exception as exc:
        logger.debug("Ashby fetch skipped for %s: %s", slug, exc)
        return []
    _cache_set(cache_key, items)
    return items


def _fetch_lever(company: str, slug: str, timeout: float = 5.0) -> list[dict[str, Any]]:
    cache_key = f"lever:{slug}"
    cached = _cache_get(cache_key, _CACHE_TTL_SECONDS)
    if cached is not None:
        return cached
    url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
    items: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code != 200:
                return []
            data = resp.json()
        if not isinstance(data, list):
            return []
        for j in data:
            title = (j.get("text") or "").strip()
            hosted = (j.get("hostedUrl") or j.get("applyUrl") or "").strip()
            if not title or not hosted.startswith("http") or not _TECH_TITLE_RE.search(title):
                continue
            loc = ((j.get("categories") or {}).get("location") or "").strip() or "See posting"
            items.append(
                {
                    "title": title,
                    "company": company,
                    "location": loc,
                    "url": hosted,
                    "source": "Lever ATS",
                    "source_type": "live_ats",
                    "posted_at": _format_ts(j.get("createdAt")),
                    "description": _strip_html(j.get("descriptionPlain") or j.get("description") or ""),
                }
            )
    except Exception as exc:
        logger.debug("Lever fetch skipped for %s: %s", slug, exc)
        return []
    _cache_set(cache_key, items)
    return items


def _fetch_arbeitnow(timeout: float = 6.0) -> list[dict[str, Any]]:
    cache_key = "agg:arbeitnow"
    cached = _cache_get(cache_key, _CACHE_TTL_SECONDS)
    if cached is not None:
        return cached
    items: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get("https://www.arbeitnow.com/api/job-board-api")
            if resp.status_code != 200:
                return []
            data = resp.json()
        for j in data.get("data", []):
            title = (j.get("title") or "").strip()
            url = (j.get("url") or "").strip()
            if not title or not url.startswith("http") or not _TECH_TITLE_RE.search(title):
                continue
            tags = " ".join(j.get("tags") or [])
            loc = "Remote" if j.get("remote") else ((j.get("location") or "").strip() or "See posting")
            items.append(
                {
                    "title": title,
                    "company": (j.get("company_name") or "Unknown").strip(),
                    "location": loc,
                    "url": url,
                    "source": "Arbeitnow",
                    "source_type": "live_ats",
                    "posted_at": _format_ts(j.get("created_at")),
                    "description": _strip_html(f"{tags} {j.get('description', '')}"),
                }
            )
    except Exception as exc:
        logger.debug("Arbeitnow fetch skipped: %s", exc)
        return []
    _cache_set(cache_key, items)
    return items


def _fetch_remotive(timeout: float = 6.0) -> list[dict[str, Any]]:
    cache_key = "agg:remotive"
    cached = _cache_get(cache_key, _REMOTIVE_TTL_SECONDS)
    if cached is not None:
        return cached
    items: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get("https://remotive.com/api/remote-jobs?limit=80")
            if resp.status_code != 200:
                return []
            data = resp.json()
        for j in data.get("jobs", []):
            title = (j.get("title") or "").strip()
            url = (j.get("url") or "").strip()
            if not title or not url.startswith("http") or not _TECH_TITLE_RE.search(title):
                continue
            items.append(
                {
                    "title": title,
                    "company": (j.get("company_name") or "Unknown").strip(),
                    "location": (j.get("candidate_required_location") or "Remote").strip(),
                    "url": url,
                    "source": "Remotive",
                    "source_type": "live_ats",
                    "posted_at": _format_ts(j.get("publication_date")),
                    "description": _strip_html(j.get("description", "")),
                }
            )
    except Exception as exc:
        logger.debug("Remotive fetch skipped: %s", exc)
        return []
    _cache_set(cache_key, items)
    return items


def _infer_company_from_url_or_title(title: str, url: str) -> tuple[str, str]:
    host = (urlparse(url).netloc or "").lower().removeprefix("www.")
    # Clean common job-board suffixes from title
    clean_title = re.sub(r"\s*[\|\-–—]\s*(LinkedIn|Indeed|Glassdoor|Internshala|Naukri|Jobs|Careers).*$", "", title, flags=re.IGNORECASE).strip()
    parts = re.split(r"\s+[-–—|]\s+|\s+at\s+", clean_title, maxsplit=1)
    if len(parts) == 2 and 1 < len(parts[1]) < 40:
        return parts[1].strip(), parts[0].strip()
    company = host.split(".")[0].capitalize() if host else "Employer"
    if company in ("Jobs", "Careers", "Apply", "Boards", "Api"):
        sub = host.split(".")
        company = sub[1].capitalize() if len(sub) > 1 else company
    return company, clean_title or title


def _is_job_listing_url(url: str) -> bool:
    low = url.lower()
    return any(marker in low for marker in _JOB_URL_MARKERS)


def _score_posting(
    job: dict[str, Any],
    *,
    recommended_roles: list[dict[str, Any]],
    resume_skills: list[str],
    preferred_level: str,
    preferred_location: str,
) -> dict[str, Any]:
    title_low = job["title"].lower()
    blob_low = f"{job['title']} {job.get('description', '')}".lower()
    loc_low = (job.get("location") or "").lower()

    # 1. Best matching recommended role
    best_role = recommended_roles[0]["role"] if recommended_roles else "Software Developer"
    best_role_score = 0.0
    for rec in recommended_roles:
        kws = rec.get("search_keywords") or [rec["role"].lower()]
        title_hits = sum(1 for kw in kws if kw.lower() in title_low)
        desc_hits = sum(1 for kw in kws if kw.lower() in blob_low)
        r_score = min(100.0, title_hits * 32.0 + desc_hits * 10.0) * (max(40, rec["match_score"]) / 100.0)
        if r_score > best_role_score:
            best_role_score = r_score
            best_role = rec["role"]

    # 2. Skill overlap
    matched_skills = [
        sk
        for sk in resume_skills
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(sk.lower())}(?![A-Za-z0-9])", blob_low)
    ]
    skill_score = min(35.0, len(matched_skills) * 7.0)

    # 3. Level alignment
    level_score = 12.0
    if preferred_level == "intern":
        if _INTERN_RE.search(title_low):
            level_score = 22.0
        elif _ENTRY_RE.search(title_low):
            level_score = 14.0
        elif _SENIOR_RE.search(title_low):
            level_score = 2.0
    elif preferred_level == "entry":
        if _ENTRY_RE.search(title_low) or not _SENIOR_RE.search(title_low):
            level_score = 18.0
        elif _SENIOR_RE.search(title_low):
            level_score = 4.0
    elif preferred_level == "mid":
        if not _INTERN_RE.search(title_low):
            level_score = 16.0

    # 4. Location boost
    loc_score = 0.0
    pref_loc = preferred_location.strip().lower()
    if pref_loc:
        if pref_loc in loc_low or "remote" in loc_low or "worldwide" in loc_low or "anywhere" in loc_low:
            loc_score = 10.0
        elif pref_loc == "india" and any(c in loc_low for c in ("bengaluru", "bangalore", "hyderabad", "pune", "mumbai", "chennai", "delhi", "noida", "gurgaon", "gurugram")):
            loc_score = 10.0

    final_score = _clamp_int(min(100.0, best_role_score * 0.55 + skill_score + level_score + loc_score))
    return {
        "title": job["title"],
        "company": job["company"],
        "location": job["location"],
        "url": job["url"],
        "source": job["source"],
        "source_type": job["source_type"],
        "posted_at": job.get("posted_at", ""),
        "matched_role": best_role,
        "matched_skills": matched_skills[:6],
        "match_score": final_score,
    }


def _build_portal_search_links(
    *,
    recommended_roles: list[dict[str, Any]],
    preferred_location: str = "",
    target_companies: list[str] | None = None,
) -> list[dict[str, str]]:
    """Build guaranteed-valid live job search URLs on major boards and company career sites."""
    loc = preferred_location.strip()
    loc_q = quote_plus(loc) if loc else ""
    links: list[dict[str, str]] = []

    for rec in recommended_roles[:3]:
        role = rec["role"]
        rq = quote_plus(role)
        links.append(
            {
                "label": f"{role} on LinkedIn Jobs",
                "platform": "LinkedIn",
                "role": role,
                "url": f"https://www.linkedin.com/jobs/search/?keywords={rq}" + (f"&location={loc_q}" if loc_q else ""),
            }
        )
        links.append(
            {
                "label": f"{role} on Google Jobs",
                "platform": "Google Jobs",
                "role": role,
                "url": f"https://www.google.com/search?q={quote_plus(role + ' jobs ' + loc)}&ibp=htl;jobs",
            }
        )
        if "intern" in role.lower():
            slug_kw = re.sub(r"[^a-z0-9]+", "-", role.lower()).strip("-")
            links.append(
                {
                    "label": f"{role} on Internshala",
                    "platform": "Internshala",
                    "role": role,
                    "url": f"https://internshala.com/internships/{slug_kw}-internship/",
                }
            )
        if not loc or "india" in loc.lower() or any(c in loc.lower() for c in ("bengaluru", "hyderabad", "pune", "mumbai", "chennai", "delhi")):
            links.append(
                {
                    "label": f"{role} on Naukri",
                    "platform": "Naukri",
                    "role": role,
                    "url": f"https://www.naukri.com/{re.sub(r'[^a-z0-9]+', '-', role.lower()).strip('-')}-jobs"
                    + (f"-in-{re.sub(r'[^a-z0-9]+', '-', loc.lower()).strip('-')}" if loc else ""),
                }
            )
        links.append(
            {
                "label": f"{role} on Indeed",
                "platform": "Indeed",
                "role": role,
                "url": f"https://www.indeed.com/jobs?q={rq}" + (f"&l={loc_q}" if loc_q else ""),
            }
        )

    # Company career portals (prioritize requested companies first, always include Apple & Chubb!)
    primary_role = recommended_roles[0]["role"] if recommended_roles else "Software Engineer"
    pq = quote_plus(primary_role)
    requested_low = {c.strip().lower() for c in (target_companies or []) if c.strip()}
    ordered_portals = sorted(
        COMPANY_CAREER_PORTALS,
        key=lambda pair: (0 if pair[0].lower() in requested_low else 1),
    )
    for comp, tpl in ordered_portals:
        url = tpl.format(q=pq) if "{q}" in tpl else tpl
        links.append(
            {
                "label": f"{primary_role} at {comp}",
                "platform": f"{comp} Careers",
                "role": primary_role,
                "url": url,
            }
        )

    return links


class JobMatcher:
    """Recommends fitting job roles for a resume and fetches live verified job postings."""

    def __init__(self, store: SQLiteStore, llm: GroqLLMClient) -> None:
        self.store = store
        self.llm = llm

    def recommend_roles(
        self,
        *,
        resume: dict[str, Any],
        preferred_level: str = "any",
        preferred_location: str = "",
    ) -> dict[str, Any]:
        baseline = _heuristic_recommend_roles(
            raw_text=resume["raw_text"],
            parsed=resume["parsed"],
            preferred_level=preferred_level,
        )
        if self.llm.is_configured:
            try:
                data, resp = self.llm.generate_json(
                    prompt=prompts.build_role_recommendation_prompt(
                        resume_text=resume["raw_text"],
                        parsed=resume["parsed"],
                        preferred_level=preferred_level,
                        preferred_location=preferred_location,
                    ),
                    max_tokens=1600,
                )
                if data and isinstance(data.get("recommended_roles"), list) and data["recommended_roles"]:
                    roles_clean: list[dict[str, Any]] = []
                    for r in data["recommended_roles"][:5]:
                        if not isinstance(r, dict) or not r.get("role"):
                            continue
                        role_name = str(r["role"]).strip()
                        roles_clean.append(
                            {
                                "role": role_name,
                                "match_score": _clamp_int(r.get("match_score", 70)),
                                "level": str(r.get("level") or "entry"),
                                "why_it_fits": str(r.get("why_it_fits") or ""),
                                "matched_skills": [str(x) for x in r.get("matched_skills") or []][:8],
                                "missing_skills": [str(x) for x in r.get("missing_skills") or []][:5],
                                "search_keywords": [
                                    str(x)
                                    for x in (
                                        r.get("search_keywords")
                                        or ROLE_SEARCH_KEYWORDS.get(role_name, [role_name.lower()])
                                    )
                                ][:5],
                            }
                        )
                    if roles_clean:
                        roles_clean.sort(key=lambda x: x["match_score"], reverse=True)
                        return {
                            "profile_summary": str(data.get("profile_summary") or baseline["profile_summary"]),
                            "recommended_roles": roles_clean,
                            "target_company_types": [
                                str(x)
                                for x in (data.get("target_company_types") or baseline["target_company_types"])
                            ],
                            "recommendation_provider": resp.provider,
                        }
            except Exception as exc:
                logger.warning("Groq role recommendation failed; using local matcher: %s", exc)
        return baseline

    def _fetch_live_ats_jobs(self) -> tuple[list[dict[str, Any]], list[str]]:
        all_jobs: list[dict[str, Any]] = []
        active_sources: list[str] = []

        tasks: list[tuple[str, Any]] = []
        for comp, slug in GREENHOUSE_BOARDS:
            tasks.append((f"Greenhouse:{comp}", lambda c=comp, s=slug: _fetch_greenhouse(c, s)))
        for comp, slug in ASHBY_BOARDS:
            tasks.append((f"Ashby:{comp}", lambda c=comp, s=slug: _fetch_ashby(c, s)))
        for comp, slug in LEVER_BOARDS:
            tasks.append((f"Lever:{comp}", lambda c=comp, s=slug: _fetch_lever(c, s)))
        tasks.append(("Arbeitnow", _fetch_arbeitnow))
        tasks.append(("Remotive", _fetch_remotive))

        with ThreadPoolExecutor(max_workers=10) as pool:
            future_map = {pool.submit(fn): name for name, fn in tasks}
            for fut in as_completed(future_map):
                name = future_map[fut]
                try:
                    batch = fut.result()
                    if batch:
                        all_jobs.extend(batch)
                        active_sources.append(name)
                except Exception:
                    continue
        return all_jobs, active_sources

    def _fetch_web_search_jobs(
        self,
        *,
        recommended_roles: list[dict[str, Any]],
        preferred_location: str,
        target_companies: list[str] | None,
    ) -> list[dict[str, Any]]:
        if not self.llm.is_configured or not recommended_roles:
            return []
        top_roles = ", ".join(r["role"] for r in recommended_roles[:3])
        companies = ", ".join(target_companies) if target_companies else "Apple, Chubb, Google, Microsoft, Amazon, NVIDIA"
        loc = preferred_location.strip() or "India or Remote or Global"
        prompt = (
            f"Search the web for currently ACTIVE, open job postings matching these roles: {top_roles}. "
            f"Prioritize companies such as: {companies} (and other well-known tech companies). "
            f"Preferred location: {loc}. Look directly on official careers sites, Greenhouse, Lever, Ashby, Workday, or LinkedIn Jobs. "
            "List the matching active openings you actually found in search results."
        )
        try:
            search_resp = self.llm.web_search(prompt=prompt)
        except Exception as exc:
            logger.warning("Groq browser_search job lookup skipped: %s", exc)
            return []

        results: list[dict[str, Any]] = []
        for item in search_resp.get("verified_results") or []:
            url = item.get("url", "")
            title = item.get("title", "")
            if not url or not _is_job_listing_url(url):
                continue
            company, role_title = _infer_company_from_url_or_title(title, url)
            results.append(
                {
                    "title": role_title[:140],
                    "company": company[:60],
                    "location": preferred_location.strip() or "Check posting",
                    "url": url,
                    "source": "Live Web Search (Groq)",
                    "source_type": "live_web",
                    "posted_at": "",
                    "description": item.get("snippet", ""),
                }
            )
        return results

    def match_roles_and_jobs(
        self,
        *,
        resume_id: str,
        preferred_level: str = "any",
        preferred_location: str = "",
        target_companies: list[str] | None = None,
        include_web_search: bool = True,
        limit: int = 20,
    ) -> dict[str, Any]:
        resume = self.store.get_resume(resume_id)
        if not resume:
            raise KeyError(f"Resume not found: {resume_id}")

        parsed = resume["parsed"]
        role_data = self.recommend_roles(
            resume=resume,
            preferred_level=preferred_level,
            preferred_location=preferred_location,
        )
        rec_roles = role_data["recommended_roles"]
        inferred_level = _infer_candidate_level(resume["raw_text"], preferred_level)
        resume_skills = list(
            dict.fromkeys([*(parsed.get("technologies") or []), *(parsed.get("skills") or [])])
        )

        # Fetch live jobs from public ATS/aggregator APIs + optional Groq browser_search
        raw_jobs: list[dict[str, Any]] = []
        active_sources: list[str] = []

        ats_jobs, ats_sources = self._fetch_live_ats_jobs()
        raw_jobs.extend(ats_jobs)
        active_sources.extend(ats_sources)

        web_jobs: list[dict[str, Any]] = []
        if include_web_search and self.llm.is_configured:
            web_jobs = self._fetch_web_search_jobs(
                recommended_roles=rec_roles,
                preferred_location=preferred_location,
                target_companies=target_companies,
            )
            if web_jobs:
                raw_jobs.extend(web_jobs)
                active_sources.append("Groq browser_search")

        # Filter to optional target companies when explicitly specified (keep all if none match)
        target_set = {c.strip().lower() for c in (target_companies or []) if c.strip()}
        if target_set:
            filtered = [
                j
                for j in raw_jobs
                if any(tc in j["company"].lower() or tc in j["url"].lower() for tc in target_set)
            ]
            # Keep web results + matching ATS jobs, otherwise fall back gracefully to full pool
            scoring_pool = filtered if len(filtered) >= 3 else raw_jobs
        else:
            scoring_pool = raw_jobs

        # Deduplicate & score every live posting against the resume
        scored: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        seen_keys: set[tuple[str, str]] = set()
        for job in scoring_pool:
            url_key = job["url"].split("?")[0].rstrip("/").lower()
            pair_key = (job["company"].lower(), job["title"].lower())
            if url_key in seen_urls or pair_key in seen_keys:
                continue
            scored_item = _score_posting(
                job,
                recommended_roles=rec_roles,
                resume_skills=resume_skills,
                preferred_level=inferred_level,
                preferred_location=preferred_location,
            )
            if scored_item["match_score"] < 18 and not (
                target_set and any(tc in job["company"].lower() for tc in target_set)
            ):
                continue
            seen_urls.add(url_key)
            seen_keys.add(pair_key)
            scored.append(scored_item)

        # Sort highest match first (preferring live postings matching target companies when requested)
        scored.sort(
            key=lambda x: (
                1 if (target_set and any(tc in x["company"].lower() for tc in target_set)) else 0,
                x["match_score"],
            ),
            reverse=True,
        )

        portal_links = _build_portal_search_links(
            recommended_roles=rec_roles,
            preferred_location=preferred_location,
            target_companies=target_companies,
        )

        return {
            "resume_id": resume_id,
            "filename": resume["filename"],
            "inferred_level": inferred_level,
            "profile_summary": role_data["profile_summary"],
            "recommended_roles": rec_roles,
            "target_company_types": role_data.get("target_company_types", []),
            "recommendation_provider": role_data["recommendation_provider"],
            "live_jobs": scored[: max(1, min(40, limit))],
            "live_jobs_total_scanned": len(raw_jobs),
            "active_sources": active_sources,
            "portal_search_links": portal_links,
            "web_search_enabled": bool(include_web_search and self.llm.is_configured),
        }
