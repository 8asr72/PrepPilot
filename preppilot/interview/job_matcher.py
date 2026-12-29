"""Production-grade resume-to-role matching (Top 10 profiles) and active job discovery."""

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

# Curated public ATS boards (no API key required; `?content=true` used on Greenhouse).
GREENHOUSE_BOARDS: tuple[tuple[str, str], ...] = (
    ("Razorpay", "razorpaysoftwareprivatelimited"),
    ("Rubrik", "rubrik"),
    ("Databricks", "databricks"),
    ("MongoDB", "mongodb"),
    ("Confluent", "confluent"),
    ("Stripe", "stripe"),
    ("Coinbase", "coinbase"),
    ("GitLab", "gitlab"),
    ("Cloudflare", "cloudflare"),
    ("Elastic", "elastic"),
    ("Twilio", "twilio"),
    ("Zscaler", "zscaler"),
    ("Harness", "harness"),
    ("Airbnb", "airbnb"),
    ("DoorDash", "doordash"),
    ("Dropbox", "dropbox"),
    ("Figma", "figma"),
    ("Anthropic", "anthropic"),
    ("Scale AI", "scaleai"),
    ("Duolingo", "duolingo"),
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

# Official career portal search URLs (real active search pages, never invented posting IDs).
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
    "glassdoor.co.in/job-listing",
    "glassdoor.com/job-listing",
    "glassdoor.co.in/job/",
    "glassdoor.com/job/",
    "linkedin.com/jobs/view",
    "indeed.com/viewjob",
    "in.indeed.com/viewjob",
    "internshala.com/internship/detail",
    "internshala.com/job/detail",
    "naukri.com/job-listings",
    "unstop.com/internships/",
    "unstop.com/jobs/",
    "wellfound.com/jobs/",
    "instahyre.com/job-",
    "cutshort.io/job/",
    "hirist.tech/j/",
    "foundit.in/job/",
    "greenhouse.io",
    "lever.co",
    "ashbyhq.com",
    "myworkdayjobs.com",
    "oraclecloud.com/hcmui/candidateexperience",
    "amazon.jobs",
    "smartrecruiters.com",
    "icims.com",
    "jobs.apple.com",
    "apple.com/careers",
    "careers.chubb.com",
    "careers.microsoft.com",
    "careers.google.com",
    "google.com/about/careers",
    "careers.adobe.com",
    "arbeitnow.com/jobs",
    "remotive.com/remote-jobs",
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")

_NON_TECH_TITLE_RE = re.compile(
    r"\b("
    r"accounting|accountant|audit|auditor|treasury|tax|payroll|billing|collections|"
    r"clearing|underwriting|actuary|actuarial|risk\b|compliance|privacy|legal|counsel|"
    r"attorney|paralegal|finance|financial|controller|procurement|sourcing|purchasing|"
    r"hr\b|human resources|recruiter|recruiting|talent acquisition|people partner|"
    r"sales|account executive|business development|bdr|sdr|marketing|communications|"
    r"brand\b|content writer|copywriter|social media|public relations|"
    r"customer support|customer success|support specialist|technical writer|"
    r"office manager|executive assistant|administrative|facilities|real estate|"
    r"logistics|supply chain|investor relations|public policy|policy\b|"
    r"trust\s*&\s*safety|fraud|operations intern|institutional operations|"
    r"clinical|nurse|medical|pharmacist|counselor|therapist|designer|product manager|"
    r"program manager|project manager|scrum master|deal desk"
    r")\b",
    re.IGNORECASE,
)

_TECH_TITLE_RE = re.compile(
    r"\b("
    r"software engineer|software developer|software development|sde|swe|"
    r"machine learning|deep learning|ml engineer|ai engineer|ai/ml|ml/ai|ai\b|ml\b|"
    r"genai|generative ai|llm|nlp|natural language|computer vision|cv engineer|"
    r"applied scientist|research scientist|research engineer|"
    r"data scientist|data science|data analyst|data engineer|analytics engineer|mlops|"
    r"backend|back-end|frontend|front-end|full[\s-]?stack|fullstack|"
    r"web developer|application developer|app developer|mobile developer|android|ios|"
    r"python developer|python engineer|python\b|java developer|java engineer|c\+\+ engineer|"
    r"platform engineer|cloud engineer|devops|site reliability|sre|"
    r"qa engineer|sdet|test engineer|automation engineer|quality engineer|"
    r"engineering intern|developer intern|ml intern|ai intern|data intern|"
    r"software intern|technology intern|forward deployed engineer|associate engineer|"
    r"graduate engineer|engineer trainee|programmer|analyst.*software"
    r")\b",
    re.IGNORECASE,
)

_INTERN_TITLE_RE = re.compile(
    r"\b(intern|internship|co-op|coop|trainee|apprentice|student|summer\s+20\d{2}|winter\s+20\d{2})\b",
    re.IGNORECASE,
)
_ENTRY_TITLE_RE = re.compile(
    r"\b(new grad|graduate|junior|jr\.?|entry|associate|fresher|university|early career|"
    r"engineer\s*(?:i|1)\b|sde[\s-]?(?:i|1)\b|swe[\s-]?(?:i|1)\b|get\b|l3|0-\d\s*yrs?)\b",
    re.IGNORECASE,
)
_SENIOR_OR_MID_RE = re.compile(
    r"\b(senior|sr\.?|staff|principal|distinguished|director|vp|vice president|"
    r"head of|lead\b|manager|architect|mid[\s/-]?senior|mid[\s/-]?level|"
    r"intermediate|experienced|sde[\s-]?(?:ii|iii|2|3|4)|swe[\s-]?(?:ii|iii|2|3|4)|"
    r"engineer[\s-]?(?:ii|iii|iv|2|3|4)|developer[\s-]?(?:ii|iii|2|3)|"
    r"analyst[\s-]?(?:ii|iii|2|3)|l[4567]|level\s*[4567])\b",
    re.IGNORECASE,
)

ROLE_SEARCH_KEYWORDS: dict[str, list[str]] = {
    "AI/ML Intern": [
        "ai/ml", "ml/ai", "machine learning intern", "ai intern", "ml intern",
        "applied scientist intern", "data science intern", "machine learning",
        "artificial intelligence", "deep learning",
    ],
    "Generative AI / LLM Engineer": [
        "generative ai", "genai", "llm", "rag", "agent", "foundation model",
        "ai engineer", "prompt", "nlp",
    ],
    "NLP Engineer": [
        "nlp", "natural language", "text", "transformer", "bert", "distilbert",
        "spacy", "language model",
    ],
    "Computer Vision Engineer": [
        "computer vision", "cv engineer", "cv intern", "image processing",
        "object detection", "ocr", "vision", "resnet", "cnn",
    ],
    "Machine Learning Engineer": [
        "machine learning", "ml engineer", "ai engineer", "deep learning",
        "applied scientist", "mlops",
    ],
    "AI Application / Full-Stack AI Engineer": [
        "ai application", "applied ai", "ai developer", "full stack ai",
        "llm", "rag", "fastapi", "streamlit",
    ],
    "Python Backend Developer": [
        "python developer", "python engineer", "python backend", "fastapi",
        "flask", "django", "backend", "api developer",
    ],
    "Software Development Engineer (SDE)": [
        "software development engineer", "sde", "swe", "software engineer",
    ],
    "Software Developer": [
        "software developer", "application developer", "software engineer",
        "developer", "programmer",
    ],
    "Backend Engineer": [
        "backend", "back-end", "api engineer", "server", "distributed systems",
        "database systems", "platform engineer",
    ],
    "Full-Stack Developer": [
        "full stack", "full-stack", "fullstack", "web developer",
    ],
    "Frontend Developer": [
        "frontend", "front-end", "ui engineer", "react",
    ],
    "Data Scientist": [
        "data scientist", "data science", "applied scientist",
    ],
    "Data Analyst": [
        "data analyst", "analytics engineer", "business intelligence", "bi analyst",
    ],
    "Cloud / DevOps Engineer": [
        "devops", "cloud engineer", "sre", "site reliability", "infrastructure",
    ],
    "QA / SDET": [
        "qa", "sdet", "test engineer", "quality engineer", "automation engineer",
    ],
}

_INDIA_MARKERS = (
    "india", "bengaluru", "bangalore", "hyderabad", "pune", "mumbai", "chennai",
    "delhi", "ncr", "gurgaon", "gurugram", "noida", "kolkata", "ahmedabad",
    "kochi", "coimbatore", "jaipur", "indore", "nagpur", "trivandrum", "apac",
)
_GLOBAL_REMOTE_ONLY_RE = re.compile(
    r"^(remote|worldwide|global|anywhere|distributed|remote\s*[-–/]\s*(worldwide|global|anywhere|apac|india))$",
    re.IGNORECASE,
)
_FOREIGN_REGION_MARKERS = (
    "usa", "united states", "u.s.", "us only", "north america", "canada", "mexico",
    "brazil", "latam", "argentina", "colombia", "chile",
    "europe", "emea", "germany", "berlin", "munich", "hamburg", "frankfurt",
    "switzerland", "zurich", "zürich", "geneva", "uk", "united kingdom", "london",
    "ireland", "dublin", "france", "paris", "netherlands", "amsterdam", "spain",
    "madrid", "barcelona", "poland", "warsaw", "krakow", "serbia", "belgrade",
    "portugal", "lisbon", "italy", "sweden", "stockholm", "romania", "austria",
    "israel", "tel aviv", "australia", "sydney", "melbourne", "japan", "tokyo",
    "korea", "seoul", "singapore", "san francisco", "new york", "seattle", "austin",
    "chicago", "boston", "los angeles", "mountain view", "cupertino", "menlo park",
    "palo alto", "sunnyvale", "bellevue", "toronto", "vancouver", "sao paulo",
)

_CACHE_LOCK = threading.RLock()
_FEED_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_CACHE_TTL_SECONDS = 1800  # 30 minutes
_REMOTIVE_TTL_SECONDS = 3600  # 60 minutes


def _strip_html(text: str, limit: int = 2600) -> str:
    if not text:
        return ""
    unescaped = (
        text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
    )
    cleaned = _HTML_TAG_RE.sub(" ", unescaped)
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


def _posting_age_days(posted_at: str, *, now: datetime | None = None) -> int | None:
    if not posted_at:
        return None
    try:
        dt = datetime.strptime(posted_at[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        ref = now or datetime.now(timezone.utc)
        return max(0, (ref - dt).days)
    except ValueError:
        return None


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


def _is_relevant_tech_title(title: str) -> bool:
    if not title or _NON_TECH_TITLE_RE.search(title):
        return False
    return bool(_TECH_TITLE_RE.search(title))


def _matches_experience_level(title: str, preferred_level: str) -> bool:
    if preferred_level == "intern":
        if _SENIOR_OR_MID_RE.search(title):
            return False
        return bool(_INTERN_TITLE_RE.search(title) or _ENTRY_TITLE_RE.search(title))
    if preferred_level == "entry":
        if _SENIOR_OR_MID_RE.search(title):
            return False
        return True
    if preferred_level == "mid":
        if _INTERN_TITLE_RE.search(title):
            return False
        if re.search(
            r"\b(staff|principal|distinguished|director|vp|vice president|head of)\b",
            title,
            re.IGNORECASE,
        ):
            return False
        return True
    return True


def _matches_location(location: str, preferred_location: str) -> bool:
    pref = preferred_location.strip().lower()
    if not pref or pref in ("any", "global", "worldwide", "all", "anywhere"):
        return True

    loc_clean = (location or "").strip()
    loc_low = loc_clean.lower()

    if pref == "remote":
        return any(w in loc_low for w in ("remote", "worldwide", "anywhere", "distributed"))

    if pref == "india":
        if any(m in loc_low for m in _INDIA_MARKERS):
            return True
        if _GLOBAL_REMOTE_ONLY_RE.match(loc_clean):
            return True
        if any(fm in loc_low for fm in _FOREIGN_REGION_MARKERS):
            return False
        return False

    if pref in loc_low:
        return True
    if _GLOBAL_REMOTE_ONLY_RE.match(loc_clean):
        return True
    return False


def _skill_present_in_text(skill: str, text_raw: str, text_low: str) -> bool:
    """Match technical skills cleanly without single-letter false positives like 'C' in 'Search'."""
    s = skill.strip()
    if not s:
        return False
    if s == "C":
        return bool(
            re.search(
                r"(?<![A-Za-z0-9+])C(?:\s*/\s*C\+\+|,\s|;\s|\s+programming|\s+language|\s+and\s+C\+\+)",
                text_raw,
            )
        )
    if len(s) == 1:
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", text_raw))
    return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(s.lower())}(?![A-Za-z0-9])", text_low))


def _infer_candidate_level(raw_text: str, preferred_level: str) -> str:
    if preferred_level and preferred_level != "any":
        return preferred_level
    low = raw_text.lower()
    if any(
        k in low
        for k in ("student", "final-year", "final year", "undergraduate", "b.tech", "b.e ", "2026", "2027", "2028", "intern")
    ):
        return "intern"
    if any(k in low for k in ("senior", "staff", "5+ years", "6+ years", "7+ years", "lead engineer")):
        return "mid"
    return "entry"


def _source_label_from_url(url: str) -> str:
    host = (urlparse(url).netloc or "").lower()
    if "glassdoor." in host:
        return "Glassdoor"
    if "linkedin." in host:
        return "LinkedIn"
    if "naukri." in host:
        return "Naukri"
    if "internshala." in host:
        return "Internshala"
    if "indeed." in host:
        return "Indeed"
    if "unstop." in host:
        return "Unstop"
    if "wellfound." in host:
        return "Wellfound"
    if "instahyre." in host:
        return "Instahyre"
    if "hirist." in host:
        return "Hirist"
    if "foundit." in host:
        return "Foundit"
    if "apple.com" in host:
        return "Apple Careers"
    if "chubb.com" in host:
        return "Chubb Careers"
    if "amazon.jobs" in host:
        return "Amazon Jobs"
    if "microsoft.com" in host:
        return "Microsoft Careers"
    if "google.com" in host:
        return "Google Careers"
    if "myworkdayjobs.com" in host:
        return "Workday"
    if "greenhouse.io" in host:
        return "Greenhouse"
    if "ashbyhq.com" in host:
        return "Ashby"
    if "lever.co" in host:
        return "Lever"
    return "Web Search"


def _role_portal_links(role: str, *, preferred_level: str, preferred_location: str) -> dict[str, str]:
    loc = preferred_location.strip()
    loc_q = quote_plus(loc) if loc else ""
    rq = quote_plus(role)
    role_slug = re.sub(r"[^a-z0-9]+", "-", role.lower()).strip("-")
    li_extra = "&f_E=1" if (preferred_level == "intern" or "intern" in role.lower()) else ("&f_E=2" if preferred_level == "entry" else "")
    gd_domain = "https://www.glassdoor.co.in" if (not loc or any(m in loc.lower() for m in _INDIA_MARKERS)) else "https://www.glassdoor.com"

    links: dict[str, str] = {
        "Glassdoor": f"{gd_domain}/Job/jobs.htm?sc.keyword={rq}",
        "LinkedIn": f"https://www.linkedin.com/jobs/search/?keywords={rq}" + (f"&location={loc_q}" if loc_q else "") + li_extra,
        "Google Jobs": f"https://www.google.com/search?q={quote_plus(role + ' jobs ' + loc)}&ibp=htl;jobs",
    }
    if not loc or any(m in loc.lower() for m in _INDIA_MARKERS):
        loc_slug = re.sub(r"[^a-z0-9]+", "-", loc.lower()).strip("-")
        links["Naukri"] = f"https://www.naukri.com/{role_slug}-jobs" + (f"-in-{loc_slug}" if loc_slug else "")
    if "intern" in role.lower() or preferred_level == "intern":
        links["Internshala"] = f"https://internshala.com/internships/{role_slug}-internship/"
    return links


def _heuristic_recommend_roles(
    *,
    raw_text: str,
    parsed: dict[str, Any],
    preferred_level: str = "any",
    preferred_location: str = "",
) -> dict[str, Any]:
    level = _infer_candidate_level(raw_text, preferred_level)
    low = raw_text.lower()
    resume_items = list(
        dict.fromkeys([*(parsed.get("technologies") or []), *(parsed.get("skills") or [])])
    )
    resume_items_low = {s.lower() for s in resume_items}

    def _present(term: str) -> bool:
        if term.lower() in resume_items_low:
            return True
        return _skill_present_in_text(term, raw_text, low)

    ranked: list[dict[str, Any]] = []
    for role, prof in ROLE_SKILL_PROFILES.items():
        core = prof["core"]
        skill_groups = prof.get("skill_groups", [])
        bonus = prof["bonus"]
        proj_kw = prof["project_keywords"]

        matched_core = [t for t in core if _present(t)]
        missing_core = [t for t in core if not _present(t)]
        group_hits = 0
        for g_label, alts in skill_groups:
            if any(_present(a) for a in alts):
                group_hits += 1
            else:
                missing_core.append(g_label)

        matched_bonus = [t for t in bonus if _present(t) and t not in matched_core]

        proj_blob = " ".join(
            f"{p.get('name', '')} {p.get('summary', '')}"
            for p in (parsed.get("projects") or [])
        ).lower()
        proj_hits = sum(1 for kw in proj_kw if kw in proj_blob)

        denom = max(1, len(core) + len(skill_groups))
        core_score = ((len(matched_core) + group_hits) / denom) * 60.0
        bonus_score = min(20.0, len(matched_bonus) * 2.0)
        proj_score = min(14.0, proj_hits * 2.5)
        total = _clamp_int(min(96.0, core_score + bonus_score + proj_score))

        if level == "intern" and "intern" in role.lower() and total >= 35:
            total = min(97, total + 5)

        matched_display = list(dict.fromkeys([*matched_core, *matched_bonus]))[:8]
        role_level = "intern" if "intern" in role.lower() else ("fresher / entry" if level in ("intern", "entry") else "mid-level")
        ranked.append(
            {
                "role": role,
                "match_score": total,
                "level": role_level,
                "why_it_fits": (
                    f"Matches {len(matched_core) + group_hits}/{denom} core requirements"
                    + (f" ({', '.join(matched_core[:4])})" if matched_core else "")
                    + (f", {len(matched_bonus)} bonus skill(s), and {proj_hits} project signal(s)." if matched_bonus or proj_hits else ".")
                ),
                "matched_skills": matched_display,
                "missing_skills": missing_core[:5],
                "search_keywords": ROLE_SEARCH_KEYWORDS.get(role, [role.lower()]),
                "search_links": _role_portal_links(
                    role, preferred_level=level, preferred_location=preferred_location
                ),
            }
        )

    ranked.sort(key=lambda r: r["match_score"], reverse=True)
    top = ranked[:10]
    top_names = ", ".join(r["role"] for r in top[:3])
    return {
        "profile_summary": (
            f"Based on your skills ({', '.join(resume_items[:8]) or 'general CS'}) and projects, "
            f"your strongest target tracks are **{top_names}** (Top 10 ranked below)."
        ),
        "recommended_roles": top,
        "target_company_types": [
            "AI/ML & GenAI product companies and startups",
            "Product engineering teams (India & global tech hubs)",
            "FinTech, cloud, and insurance tech (e.g., Chubb, Goldman Sachs, Razorpay, Stripe)",
        ],
        "recommendation_provider": "offline_matcher",
    }


def _fetch_greenhouse(company: str, slug: str, timeout: float = 8.0) -> list[dict[str, Any]]:
    cache_key = f"gh_full:{slug}"
    cached = _cache_get(cache_key, _CACHE_TTL_SECONDS)
    if cached is not None:
        return cached
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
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
            if not title or not abs_url.startswith("http") or not _is_relevant_tech_title(title):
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


def _fetch_ashby(company: str, slug: str, timeout: float = 6.0) -> list[dict[str, Any]]:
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
            if not title or not job_url.startswith("http") or not _is_relevant_tech_title(title):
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


def _fetch_lever(company: str, slug: str, timeout: float = 6.0) -> list[dict[str, Any]]:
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
            if not title or not hosted.startswith("http") or not _is_relevant_tech_title(title):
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
            if not title or not url.startswith("http") or not _is_relevant_tech_title(title):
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
            if not title or not url.startswith("http") or not _is_relevant_tech_title(title):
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
    # Remove trailing board branding like "| Glassdoor", "| LinkedIn", "| Internshala"
    clean_title = re.sub(
        r"\s*[\|\-–—]\s*(Glassdoor|LinkedIn|Indeed|Internshala|Naukri|Unstop|Wellfound|Instahyre|Jobs|Careers).*$",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip()

    # Glassdoor pattern: "Company hiring Role Title in City" or "Role Title at Company"
    hiring_m = re.match(r"^(.+?)\s+hiring\s+(.+?)(?:\s+in\s+.+)?$", clean_title, re.IGNORECASE)
    if hiring_m:
        return hiring_m.group(1).strip(), hiring_m.group(2).strip()

    at_m = re.match(r"^(.+?)\s+at\s+([^|\-–—]+)", clean_title, re.IGNORECASE)
    if at_m and 1 < len(at_m.group(2).strip()) < 45:
        return at_m.group(2).strip(), at_m.group(1).strip()

    parts = re.split(r"\s+[-–—|]\s+", clean_title, maxsplit=1)
    if len(parts) == 2 and 1 < len(parts[1]) < 45:
        return parts[1].strip(), parts[0].strip()

    source_name = _source_label_from_url(url)
    if source_name.endswith(("Careers", "Jobs")):
        return source_name.replace(" Careers", "").replace(" Jobs", ""), clean_title or title
    company = host.split(".")[0].capitalize() if host else "Employer"
    if company in ("Jobs", "Careers", "Apply", "Boards", "Api", "Glassdoor", "Linkedin", "Naukri", "Internshala"):
        company = source_name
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
    max_age_days: int | None = None,
) -> dict[str, Any] | None:
    title = job["title"]
    if not _is_relevant_tech_title(title):
        return None
    if not _matches_experience_level(title, preferred_level):
        return None

    loc = job.get("location") or ""
    if job.get("source_type") == "live_ats":
        if not _matches_location(loc, preferred_location):
            return None
    elif preferred_location.strip().lower() not in ("", "any", "global", "worldwide"):
        if loc and "check posting" not in loc.lower() and not _matches_location(loc, preferred_location):
            return None

    posted_at = job.get("posted_at", "")
    age_days = _posting_age_days(posted_at)
    # Silently drop blatantly stale (> 270d) archive rows even when no user age filter is set.
    effective_max = max_age_days if (max_age_days is not None and max_age_days > 0) else 270
    if age_days is not None and age_days > effective_max:
        return None

    title_low = title.lower()
    desc_raw = job.get("description", "")
    blob_raw = f"{title}\n{desc_raw}"
    blob_low = blob_raw.lower()

    best_role = ""
    best_title_hits = 0
    best_role_points = 0.0
    for role_name, kws in ROLE_SEARCH_KEYWORDS.items():
        title_hits = sum(1 for kw in kws if kw.lower() in title_low)
        desc_hits = sum(1 for kw in kws if kw.lower() in blob_low)
        rec_boost = next(
            (r["match_score"] / 100.0 for r in recommended_roles if r["role"].lower() == role_name.lower()),
            0.55,
        )
        pts = min(48.0, (title_hits * 22.0 + desc_hits * 4.5) * max(0.6, rec_boost))
        if pts > best_role_points:
            best_role_points = pts
            best_title_hits = title_hits
            best_role = role_name

    if not best_role:
        for rec in recommended_roles:
            kws = rec.get("search_keywords") or [rec["role"].lower()]
            t_hits = sum(1 for kw in kws if kw.lower() in title_low)
            if t_hits > best_title_hits:
                best_title_hits = t_hits
                best_role = rec["role"]
                best_role_points = min(48.0, t_hits * 22.0)

    matched_skills = [
        sk for sk in resume_skills if _skill_present_in_text(sk, blob_raw, blob_low)
    ]
    skill_points = min(42.0, len(matched_skills) * 8.5)

    # Require genuine relevance signal (real skill match OR strong role title match)
    if len(matched_skills) == 0 and best_title_hits < 1:
        return None

    level_points = 0.0
    if preferred_level == "intern" and _INTERN_TITLE_RE.search(title_low):
        level_points = 10.0
    elif preferred_level == "entry" and _ENTRY_TITLE_RE.search(title_low):
        level_points = 8.0
    elif preferred_level == "mid":
        level_points = 6.0

    final_score = _clamp_int(min(100.0, best_role_points + skill_points + level_points))
    status_label = (
        f"Active · {age_days}d ago"
        if age_days is not None
        else ("Active (web listing)" if job.get("source_type") == "live_web" else "Active")
    )
    return {
        "title": title,
        "company": job["company"],
        "location": loc or "See posting",
        "url": job["url"],
        "source": job["source"],
        "source_type": job["source_type"],
        "status": status_label,
        "age_days": age_days,
        "posted_at": posted_at,
        "matched_role": best_role or "Software Developer",
        "matched_skills": matched_skills[:8],
        "match_score": final_score,
    }


def _build_portal_search_links(
    *,
    recommended_roles: list[dict[str, Any]],
    preferred_level: str = "any",
    preferred_location: str = "",
    target_companies: list[str] | None = None,
) -> list[dict[str, str]]:
    """Build guaranteed-valid search URLs across Glassdoor, LinkedIn, Naukri, Internshala, and company portals."""
    loc = preferred_location.strip()
    loc_q = quote_plus(loc) if loc else ""
    links: list[dict[str, str]] = []
    gd_domain = "https://www.glassdoor.co.in" if (not loc or any(m in loc.lower() for m in _INDIA_MARKERS)) else "https://www.glassdoor.com"

    for rec in recommended_roles[:4]:
        role = rec["role"]
        rq = quote_plus(role)
        role_slug = re.sub(r"[^a-z0-9]+", "-", role.lower()).strip("-")
        li_extra = "&f_E=1" if (preferred_level == "intern" or "intern" in role.lower()) else ("&f_E=2" if preferred_level == "entry" else "")

        links.append(
            {
                "label": f"{role} on Glassdoor",
                "platform": "Glassdoor",
                "role": role,
                "url": f"{gd_domain}/Job/jobs.htm?sc.keyword={rq}",
            }
        )
        links.append(
            {
                "label": f"{role} on LinkedIn",
                "platform": "LinkedIn",
                "role": role,
                "url": f"https://www.linkedin.com/jobs/search/?keywords={rq}"
                + (f"&location={loc_q}" if loc_q else "")
                + li_extra,
            }
        )
        if "intern" in role.lower() or preferred_level == "intern":
            links.append(
                {
                    "label": f"{role} on Internshala",
                    "platform": "Internshala",
                    "role": role,
                    "url": f"https://internshala.com/internships/{role_slug}-internship/",
                }
            )
        if not loc or any(m in loc.lower() for m in _INDIA_MARKERS):
            loc_slug = re.sub(r"[^a-z0-9]+", "-", loc.lower()).strip("-")
            links.append(
                {
                    "label": f"{role} on Naukri",
                    "platform": "Naukri",
                    "role": role,
                    "url": f"https://www.naukri.com/{role_slug}-jobs"
                    + (f"-in-{loc_slug}" if loc_slug else ""),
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
    """Recommends Top 10 fitting job profiles and discovers active applications across Glassdoor, web, and ATS."""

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
        # Always compute deterministic equivalence-aware Top 10 ranking directly from resume evidence.
        # (Uses zero LLM quota and stays 100% consistent across runs!)
        return _heuristic_recommend_roles(
            raw_text=resume["raw_text"],
            parsed=resume["parsed"],
            preferred_level=preferred_level,
            preferred_location=preferred_location,
        )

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
        resume_skills: list[str],
        preferred_level: str,
        preferred_location: str,
        target_companies: list[str] | None,
    ) -> list[dict[str, Any]]:
        if not self.llm.is_configured or not recommended_roles:
            return []
        loc = preferred_location.strip() or "India"
        role1 = recommended_roles[0]["role"]
        role2 = recommended_roles[1]["role"] if len(recommended_roles) > 1 else role1
        role3 = recommended_roles[2]["role"] if len(recommended_roles) > 2 else role2
        top_skills = " ".join(resume_skills[:4])
        companies = ", ".join(target_companies) if target_companies else "Apple, Chubb, Google, Microsoft, Amazon, NVIDIA, Razorpay, Databricks"
        level_text = "intern internship" if preferred_level == "intern" else ("fresher entry level" if preferred_level == "entry" else "mid level")

        # Run 3 focused parallel queries so Glassdoor, LinkedIn/Naukri/Internshala, and company portals ALL contribute.
        queries = [
            (
                f"Search Glassdoor ({'glassdoor.co.in' if any(m in loc.lower() for m in _INDIA_MARKERS) else 'glassdoor.com'}) "
                f"for active job application listings for '{role1}', '{role2}', or '{role3}' ({level_text}) in {loc}. "
                "Return direct job-listing URLs."
            ),
            (
                f"Search LinkedIn Jobs, Naukri, Internshala, Unstop, and Wellfound for active open applications "
                f"matching '{role1}' or '{role2}' ({level_text}, skills: {top_skills}) in {loc}. "
                "Return direct job posting URLs."
            ),
            (
                f"Search official career sites ({companies}) for currently open active applications for "
                f"'{role1}' or '{role2}' ({level_text}) in {loc}. "
                "Return direct posting/application URLs."
            ),
        ]

        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(self.llm.web_search, prompt=q) for q in queries]
            for fut in as_completed(futs):
                try:
                    search_resp = fut.result()
                except Exception as exc:
                    logger.warning("Groq browser_search query skipped: %s", exc)
                    continue
                for item in search_resp.get("verified_results") or []:
                    url = item.get("url", "")
                    title = item.get("title", "")
                    if not url or not _is_job_listing_url(url):
                        continue
                    company, role_title = _infer_company_from_url_or_title(title, url)
                    if not _is_relevant_tech_title(role_title):
                        continue
                    src = _source_label_from_url(url)
                    results.append(
                        {
                            "title": role_title[:140],
                            "company": company[:60],
                            "location": preferred_location.strip() or "Check posting",
                            "url": url,
                            "source": src,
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
        max_age_days: int = 0,
        min_match_score: int = 30,
        limit: int = 24,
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

        raw_jobs: list[dict[str, Any]] = []
        active_sources: list[str] = []

        # Run ATS boards & Groq web search in parallel for fast response times.
        with ThreadPoolExecutor(max_workers=2) as pool:
            ats_fut = pool.submit(self._fetch_live_ats_jobs)
            web_fut = (
                pool.submit(
                    self._fetch_web_search_jobs,
                    recommended_roles=rec_roles,
                    resume_skills=resume_skills,
                    preferred_level=inferred_level,
                    preferred_location=preferred_location,
                    target_companies=target_companies,
                )
                if include_web_search and self.llm.is_configured
                else None
            )
            ats_jobs, ats_sources = ats_fut.result()
            raw_jobs.extend(ats_jobs)
            active_sources.extend(ats_sources)

            if web_fut is not None:
                web_jobs = web_fut.result()
                if web_jobs:
                    raw_jobs.extend(web_jobs)
                    active_sources.append("Groq browser_search (Glassdoor/Web)")

        target_set = {c.strip().lower() for c in (target_companies or []) if c.strip()}
        if target_set:
            scoring_pool = [
                j
                for j in raw_jobs
                if any(tc in j["company"].lower() or tc in j["url"].lower() for tc in target_set)
            ]
        else:
            scoring_pool = raw_jobs

        age_limit = max_age_days if max_age_days > 0 else None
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
                max_age_days=age_limit,
            )
            if scored_item is None:
                continue
            if scored_item["match_score"] < min_match_score and not (
                target_set and any(tc in job["company"].lower() for tc in target_set)
            ):
                continue
            seen_urls.add(url_key)
            seen_keys.add(pair_key)
            scored.append(scored_item)

        scored.sort(
            key=lambda x: (
                x["match_score"],
                -(x["age_days"] if x["age_days"] is not None else 180),
            ),
            reverse=True,
        )

        portal_links = _build_portal_search_links(
            recommended_roles=rec_roles,
            preferred_level=inferred_level,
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
            "filters_applied": {
                "level": inferred_level,
                "location": preferred_location.strip() or "Any / Global",
                "min_match_score": min_match_score,
                "target_companies": list(target_companies or []),
            },
            "portal_search_links": portal_links,
            "web_search_enabled": bool(include_web_search and self.llm.is_configured),
        }
