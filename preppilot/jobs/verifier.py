"""Phase 4: Evidence-backed active job verification service (NOT HTTP 200 alone)."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx

from preppilot.jobs.models import JobStatus

logger = logging.getLogger(__name__)

_CLOSED_PHRASES_RE = re.compile(
    r"("
    r"no longer accepting applications|"
    r"this job (?:is|has been) (?:closed|expired|removed|no longer available)|"
    r"job (?:is )?(?:no longer available|not found|has expired|closed)|"
    r"position has been filled|"
    r"vacancy (?:is )?closed|"
    r"applications (?:are|have) closed|"
    r"posting (?:is )?(?:closed|expired|removed)|"
    r"page not found|"
    r"sorry,\s*the (?:job|page) you are looking for"
    r")",
    re.IGNORECASE,
)

_APPLY_INDICATORS_RE = re.compile(
    r"(apply\s+now|submit\s+application|apply\s+for\s+this\s+job|application\s+form|"
    r"easy\s+apply|start\s+application|name=\"email\"|type=\"file\")",
    re.IGNORECASE,
)

_TITLE_EXTRACT_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _token_overlap(expected: str, observed: str) -> float:
    e_toks = {t for t in re.findall(r"[a-z0-9]+", (expected or "").lower()) if len(t) >= 3}
    o_toks = {t for t in re.findall(r"[a-z0-9]+", (observed or "").lower()) if len(t) >= 3}
    if not e_toks or not o_toks:
        return 0.0
    return len(e_toks & o_toks) / float(len(e_toks))


def _host_matches_expected(original_url: str, final_url: str, employer: str) -> bool:
    orig_host = (urlparse(original_url).netloc or "").lower().removeprefix("www.")
    fin_host = (urlparse(final_url).netloc or "").lower().removeprefix("www.")
    if not fin_host:
        return False
    if orig_host == fin_host:
        return True
    # Allow subdomain/root transitions (e.g. boards.greenhouse.io -> job-boards.greenhouse.io)
    orig_tail = ".".join(orig_host.split(".")[-2:])
    fin_tail = ".".join(fin_host.split(".")[-2:])
    if orig_tail and orig_tail == fin_tail:
        return True
    emp_slug = re.sub(r"[^a-z0-9]+", "", (employer or "").lower())
    if emp_slug and len(emp_slug) >= 4 and emp_slug in fin_host.replace(".", ""):
        return True
    return False


def _assess_html_response(
    *,
    job: dict[str, Any],
    http_status: int,
    final_url: str,
    body_text: str,
) -> tuple[JobStatus, dict[str, Any]]:
    """Evaluate HTML posting availability using content, redirect target, and title match."""
    checks: dict[str, Any] = {
        "method": "html_content",
        "http_status": http_status,
        "final_url": final_url,
        "redirect_host_match": _host_matches_expected(job["application_url"], final_url, job["employer"]),
    }

    if http_status in (404, 410):
        checks["reason"] = f"Posting removed (HTTP {http_status})."
        return JobStatus.CLOSED, checks
    if http_status in (401, 403, 429) or http_status >= 500:
        checks["reason"] = f"Verification blocked or unavailable (HTTP {http_status}); cannot confirm open."
        return JobStatus.NEEDS_RECHECK, checks
    if http_status != 200:
        checks["reason"] = f"Unexpected HTTP status {http_status}."
        return JobStatus.NEEDS_RECHECK, checks

    # Check if redirected to a generic careers homepage or unrelated domain
    final_path = (urlparse(final_url).path or "").rstrip("/").lower()
    if final_path in ("", "/careers", "/jobs", "/search", "/en/search") and final_url.rstrip("/") != job["application_url"].rstrip("/"):
        checks["reason"] = "Redirected away from the specific vacancy to a generic homepage/search page."
        return JobStatus.CLOSED, checks

    if not checks["redirect_host_match"]:
        checks["reason"] = "Redirected to an unexpected domain; manual check required."
        return JobStatus.NEEDS_RECHECK, checks

    plain = re.sub(r"<[^>]+>", " ", body_text or "")
    plain = " ".join(plain.split())
    closed_match = _CLOSED_PHRASES_RE.search(plain[:15000])
    if closed_match:
        checks["closed_phrase"] = closed_match.group(0)
        checks["reason"] = f"Page explicitly states vacancy is closed ('{closed_match.group(0)}')."
        return JobStatus.CLOSED, checks

    page_title_m = _TITLE_EXTRACT_RE.search(body_text or "")
    page_title = " ".join(page_title_m.group(1).split()) if page_title_m else ""
    title_score = _token_overlap(job["exact_title"], f"{page_title} {plain[:3000]}")
    has_apply = bool(_APPLY_INDICATORS_RE.search(body_text or ""))
    checks["title_overlap"] = round(title_score, 3)
    checks["apply_indicator_found"] = has_apply
    checks["page_title"] = page_title[:160]

    # Require BOTH non-trivial title match AND apply indicator — never trust bare HTTP 200!
    if title_score >= 0.45 and has_apply:
        checks["reason"] = "Posting matches expected title/host and exposes active application controls."
        return JobStatus.VERIFIED_OPEN, checks
    if title_score < 0.25 and plain:
        checks["reason"] = "Page content does not match expected job title; needs manual recheck."
        return JobStatus.NEEDS_RECHECK, checks
    checks["reason"] = "HTTP 200 returned without confirmed application controls (possible JS-rendered page)."
    return JobStatus.NEEDS_RECHECK, checks


class JobVerifier:
    """Dedicated availability verifier using source-specific ATS APIs and safe HTML checks."""

    def __init__(self, *, timeout_seconds: float = 8.0, ttl_minutes: int = 60, max_concurrent: int = 6) -> None:
        self.timeout_seconds = timeout_seconds
        self.ttl_minutes = ttl_minutes
        self.max_concurrent = max(1, max_concurrent)

    def is_verification_stale(self, job: dict[str, Any]) -> bool:
        checked_at = job.get("last_verified_at")
        if not checked_at:
            return True
        try:
            dt = datetime.fromisoformat(str(checked_at).replace("Z", "+00:00"))
            age_min = (datetime.now(timezone.utc) - dt).total_seconds() / 60.0
            return age_min > self.ttl_minutes
        except ValueError:
            return True

    async def _verify_greenhouse_api(
        self, client: httpx.AsyncClient, job: dict[str, Any]
    ) -> tuple[JobStatus, int | None, str, dict[str, Any]] | None:
        raw_meta = job.get("raw_payload") or {}
        slug = raw_meta.get("board_slug")
        ext_id = raw_meta.get("external_id") or job.get("external_id")
        if not slug or not ext_id:
            return None
        api_url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs/{ext_id}"
        resp = await client.get(api_url)
        if resp.status_code == 404:
            return JobStatus.CLOSED, 404, api_url, {
                "method": "greenhouse_api",
                "reason": "Greenhouse API reports job ID removed (HTTP 404).",
            }
        if resp.status_code != 200:
            return JobStatus.NEEDS_RECHECK, resp.status_code, api_url, {
                "method": "greenhouse_api",
                "reason": f"Greenhouse API returned HTTP {resp.status_code}.",
            }
        data = resp.json()
        api_title = str(data.get("title") or "")
        title_match = _token_overlap(job["exact_title"], api_title)
        if title_match >= 0.5 and data.get("absolute_url"):
            return JobStatus.VERIFIED_OPEN, 200, str(data["absolute_url"]), {
                "method": "greenhouse_api",
                "api_title": api_title,
                "title_overlap": round(title_match, 3),
                "reason": "Confirmed active via Greenhouse employer board API.",
            }
        return JobStatus.NEEDS_RECHECK, 200, api_url, {
            "method": "greenhouse_api",
            "api_title": api_title,
            "reason": "Greenhouse API returned a mismatched title.",
        }

    async def _verify_lever_api(
        self, client: httpx.AsyncClient, job: dict[str, Any]
    ) -> tuple[JobStatus, int | None, str, dict[str, Any]] | None:
        raw_meta = job.get("raw_payload") or {}
        slug = raw_meta.get("board_slug")
        ext_id = raw_meta.get("external_id") or job.get("external_id")
        if not slug or not ext_id:
            return None
        api_url = f"https://api.lever.co/v0/postings/{slug}/{ext_id}"
        resp = await client.get(api_url)
        if resp.status_code == 404:
            return JobStatus.CLOSED, 404, api_url, {
                "method": "lever_api",
                "reason": "Lever API reports posting removed (HTTP 404).",
            }
        if resp.status_code != 200:
            return JobStatus.NEEDS_RECHECK, resp.status_code, api_url, {
                "method": "lever_api",
                "reason": f"Lever API returned HTTP {resp.status_code}.",
            }
        data = resp.json()
        api_title = str(data.get("text") or "")
        title_match = _token_overlap(job["exact_title"], api_title)
        if title_match >= 0.5 and data.get("hostedUrl"):
            return JobStatus.VERIFIED_OPEN, 200, str(data["hostedUrl"]), {
                "method": "lever_api",
                "api_title": api_title,
                "title_overlap": round(title_match, 3),
                "reason": "Confirmed active via Lever employer posting API.",
            }
        return JobStatus.NEEDS_RECHECK, 200, api_url, {
            "method": "lever_api",
            "api_title": api_title,
            "reason": "Lever API returned a mismatched title.",
        }

    async def _verify_ashby_api(
        self, client: httpx.AsyncClient, job: dict[str, Any]
    ) -> tuple[JobStatus, int | None, str, dict[str, Any]] | None:
        raw_meta = job.get("raw_payload") or {}
        slug = raw_meta.get("board_slug")
        if not slug:
            return None
        api_url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
        resp = await client.get(api_url)
        if resp.status_code != 200:
            return JobStatus.NEEDS_RECHECK, resp.status_code, api_url, {
                "method": "ashby_api",
                "reason": f"Ashby API returned HTTP {resp.status_code}.",
            }
        data = resp.json()
        target_id = str(raw_meta.get("external_id") or job.get("external_id") or "")
        for item in data.get("jobs") or []:
            if (target_id and str(item.get("id") or "") == target_id) or (
                str(item.get("jobUrl") or "").rstrip("/") == job["application_url"].rstrip("/")
            ):
                if item.get("isListed") is False:
                    return JobStatus.CLOSED, 200, api_url, {
                        "method": "ashby_api",
                        "reason": "Ashby marks this posting as unlisted/closed.",
                    }
                return JobStatus.VERIFIED_OPEN, 200, str(item.get("jobUrl") or job["application_url"]), {
                    "method": "ashby_api",
                    "api_title": str(item.get("title") or ""),
                    "reason": "Confirmed listed and active via Ashby employer board API.",
                }
        return JobStatus.CLOSED, 200, api_url, {
            "method": "ashby_api",
            "reason": "Posting no longer appears on Ashby employer board.",
        }

    async def verify_one_async(
        self, client: httpx.AsyncClient, job: dict[str, Any]
    ) -> dict[str, Any]:
        checked_at = _utc_now()
        src = (job.get("primary_source") or "").lower()
        try:
            ats_res = None
            if "greenhouse" in src:
                ats_res = await self._verify_greenhouse_api(client, job)
            elif "lever" in src:
                ats_res = await self._verify_lever_api(client, job)
            elif "ashby" in src:
                ats_res = await self._verify_ashby_api(client, job)
            if ats_res is not None:
                status, http_code, final_url, checks = ats_res
                return {
                    "job_id": job["job_id"],
                    "status": status.value,
                    "http_status": http_code,
                    "final_url": final_url,
                    "checks": checks,
                    "checked_at": checked_at,
                }

            resp = await client.get(job["application_url"])
            status, checks = _assess_html_response(
                job=job,
                http_status=resp.status_code,
                final_url=str(resp.url),
                body_text=resp.text[:50000],
            )
            return {
                "job_id": job["job_id"],
                "status": status.value,
                "http_status": resp.status_code,
                "final_url": str(resp.url),
                "checks": checks,
                "checked_at": checked_at,
            }
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            return {
                "job_id": job["job_id"],
                "status": JobStatus.NEEDS_RECHECK.value,
                "http_status": None,
                "final_url": None,
                "checks": {
                    "method": "network_error",
                    "reason": f"Verification request failed ({exc}); status uncertain.",
                },
                "checked_at": checked_at,
            }
        except Exception as exc:
            return {
                "job_id": job["job_id"],
                "status": JobStatus.NEEDS_RECHECK.value,
                "http_status": None,
                "final_url": None,
                "checks": {
                    "method": "error",
                    "reason": f"Verification error ({exc}); status uncertain.",
                },
                "checked_at": checked_at,
            }

    async def verify_batch_async(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not jobs:
            return []
        per_req_timeout = min(5.0, float(self.timeout_seconds))
        sem = asyncio.Semaphore(max(self.max_concurrent, 10))
        async with httpx.AsyncClient(
            timeout=per_req_timeout,
            follow_redirects=True,
            headers={"User-Agent": "PrepPilot-JobVerifier/1.0"},
        ) as client:
            async def _guarded(j: dict[str, Any]) -> dict[str, Any]:
                async with sem:
                    try:
                        return await asyncio.wait_for(
                            self.verify_one_async(client, j),
                            timeout=per_req_timeout + 1.5,
                        )
                    except asyncio.TimeoutError:
                        return {
                            "job_id": j["job_id"],
                            "status": JobStatus.NEEDS_RECHECK.value,
                            "http_status": None,
                            "final_url": None,
                            "checks": {
                                "method": "timeout",
                                "reason": f"Verification timed out after {per_req_timeout:.0f}s; status uncertain.",
                            },
                            "checked_at": _utc_now(),
                        }

            return await asyncio.gather(*(_guarded(j) for j in jobs))

    def verify_batch(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return asyncio.run(self.verify_batch_async(jobs))
