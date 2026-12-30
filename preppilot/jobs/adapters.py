"""Phase 2: Extensible async multi-source job discovery adapters."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx

from preppilot.config import Settings
from preppilot.interview.job_matcher import (
    ASHBY_BOARDS,
    GREENHOUSE_BOARDS,
    LEVER_BOARDS,
    _format_ts,
    _infer_company_from_url_or_title,
    _is_job_listing_url,
    _is_relevant_tech_title,
    _source_label_from_url,
)
from preppilot.llm.groq_client import GroqLLMClient

logger = logging.getLogger(__name__)


def _parse_board_overrides(raw: str, defaults: tuple[tuple[str, str], ...]) -> list[tuple[str, str]]:
    """Merge default public ATS slugs with optional comma-separated 'Company:slug' env config."""
    merged: dict[str, tuple[str, str]] = {slug.lower(): (name, slug) for name, slug in defaults}
    for entry in (raw or "").split(","):
        item = entry.strip()
        if not item:
            continue
        if ":" in item:
            name, slug = [p.strip() for p in item.split(":", 1)]
        else:
            name, slug = item.capitalize(), item
        if slug:
            merged[slug.lower()] = (name or slug.capitalize(), slug)
    return list(merged.values())


async def _async_get_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    max_retries: int = 1,
) -> Any | None:
    """Async GET with connection reuse and jittered backoff on 429/transient 5xx."""
    for attempt in range(max_retries + 1):
        try:
            resp = await client.get(url, headers=headers, params=params)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                ra = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
                delay = min(8.0, float(ra)) if ra and ra.replace(".", "", 1).isdigit() else (0.5 * (2 ** attempt) + random.uniform(0.05, 0.25))
                await asyncio.sleep(delay)
                continue
            logger.debug("GET %s returned HTTP %s", url, resp.status_code)
            return None
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            if attempt < max_retries:
                await asyncio.sleep(0.4 * (2 ** attempt) + random.uniform(0.05, 0.2))
                continue
            logger.debug("GET %s failed: %s", url, exc)
            return None
        except Exception as exc:
            logger.debug("GET %s unexpected error: %s", url, exc)
            return None
    return None


class JobSourceAdapter(ABC):
    """Abstract adapter interface implemented by every job discovery source."""

    name: str
    source_type: str  # "official_ats" | "aggregator" | "web_search"
    requires_api_key: bool = False

    @abstractmethod
    def is_configured(self) -> bool: ...

    def status_info(self) -> dict[str, Any]:
        configured = self.is_configured()
        return {
            "name": self.name,
            "source_type": self.source_type,
            "enabled": configured,
            "requires_api_key": self.requires_api_key,
            "note": "Ready" if configured else "Disabled (missing API key or config)",
        }

    @abstractmethod
    async def fetch(
        self,
        client: httpx.AsyncClient,
        *,
        queries: list[str],
        location: str,
        country: str | None = None,
        max_pages: int = 1,
    ) -> list[dict[str, Any]]: ...


class JSearchAdapter(JobSourceAdapter):
    """RapidAPI JSearch adapter covering India & global postings (requires JSEARCH_API_KEY)."""

    name = "JSearch (RapidAPI)"
    source_type = "aggregator"
    requires_api_key = True

    def __init__(self, settings: Settings) -> None:
        self.api_key = (settings.jsearch_api_key or "").strip()
        self.host = (settings.jsearch_host or "jsearch.p.rapidapi.com").strip()

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def status_info(self) -> dict[str, Any]:
        ok = self.is_configured()
        return {
            "name": self.name,
            "source_type": self.source_type,
            "enabled": ok,
            "requires_api_key": True,
            "note": "Ready (JSEARCH_API_KEY configured)" if ok else "Disabled: set JSEARCH_API_KEY in .env for broad India/global discovery",
        }

    async def fetch(
        self,
        client: httpx.AsyncClient,
        *,
        queries: list[str],
        location: str,
        country: str | None = None,
        max_pages: int = 1,
    ) -> list[dict[str, Any]]:
        if not self.is_configured():
            return []
        headers = {
            "X-RapidAPI-Key": self.api_key,
            "X-RapidAPI-Host": self.host,
        }
        url = f"https://{self.host}/search"
        out: list[dict[str, Any]] = []
        for q in queries[:3]:
            full_q = f"{q} in {location}".strip() if location and location.lower() not in ("any", "global", "worldwide") else q
            for page in range(1, max(1, min(3, max_pages)) + 1):
                params: dict[str, Any] = {"query": full_q, "page": str(page), "num_pages": "1"}
                if country:
                    params["country"] = country.lower()
                data = await _async_get_json(client, url, headers=headers, params=params)
                if not isinstance(data, dict):
                    continue
                for j in data.get("data") or []:
                    title = str(j.get("job_title") or "").strip()
                    employer = str(j.get("employer_name") or "").strip()
                    apply_link = str(j.get("job_apply_link") or j.get("job_google_link") or "").strip()
                    if not title or not employer or not apply_link.startswith(("http://", "https://")):
                        continue
                    loc_parts = [p for p in (j.get("job_city"), j.get("job_state"), j.get("job_country")) if p]
                    loc = ", ".join(loc_parts) or ("Remote" if j.get("job_is_remote") else "Not disclosed")
                    out.append({
                        "external_id": str(j.get("job_id") or ""),
                        "company": employer,
                        "title": title,
                        "description": str(j.get("job_description") or ""),
                        "location": loc,
                        "city": j.get("job_city") or None,
                        "country": j.get("job_country") or None,
                        "work_mode": "Remote" if j.get("job_is_remote") else "",
                        "employment_type": str(j.get("job_employment_type") or ""),
                        "salary_min": j.get("job_min_salary"),
                        "salary_max": j.get("job_max_salary"),
                        "salary_currency": j.get("job_salary_currency"),
                        "posted_at": _format_ts(j.get("job_posted_at_datetime_utc") or j.get("job_posted_at_timestamp")),
                        "deadline": _format_ts(j.get("job_offer_expiration_datetime_utc")) or None,
                        "application_url": apply_link,
                        "source": self.name,
                        "source_type": self.source_type,
                    })
        return out


class GreenhouseAdapter(JobSourceAdapter):
    """Public Greenhouse job-board feed adapter (employer-specific board slugs)."""

    name = "Greenhouse ATS"
    source_type = "official_ats"

    def __init__(self, settings: Settings) -> None:
        self.boards = _parse_board_overrides(settings.greenhouse_board_slugs, GREENHOUSE_BOARDS)

    def is_configured(self) -> bool:
        return bool(self.boards)

    def status_info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_type": self.source_type,
            "enabled": True,
            "requires_api_key": False,
            "note": f"Ready ({len(self.boards)} public employer boards; configure GREENHOUSE_BOARD_SLUGS to add more)",
        }

    async def _fetch_board(self, client: httpx.AsyncClient, company: str, slug: str) -> list[dict[str, Any]]:
        url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
        data = await _async_get_json(client, url)
        if not isinstance(data, dict):
            return []
        items: list[dict[str, Any]] = []
        for j in data.get("jobs") or []:
            title = str(j.get("title") or "").strip()
            abs_url = str(j.get("absolute_url") or "").strip()
            if not title or not abs_url.startswith("http") or not _is_relevant_tech_title(title):
                continue
            loc = ((j.get("location") or {}).get("name") or "").strip() or "Not disclosed"
            items.append({
                "external_id": str(j.get("id") or ""),
                "board_slug": slug,
                "company": company,
                "title": title,
                "location": loc,
                "application_url": abs_url,
                "source": self.name,
                "source_type": self.source_type,
                "posted_at": _format_ts(j.get("updated_at") or j.get("first_published")),
                "description": str(j.get("content") or ""),
            })
        items.sort(key=lambda x: str(x.get("posted_at") or ""), reverse=True)
        return items[:40]

    async def fetch(
        self,
        client: httpx.AsyncClient,
        *,
        queries: list[str],
        location: str,
        country: str | None = None,
        max_pages: int = 1,
    ) -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(8)

        async def _guarded(company: str, slug: str) -> list[dict[str, Any]]:
            async with sem:
                return await self._fetch_board(client, company, slug)

        results = await asyncio.gather(
            *(_guarded(c, s) for c, s in self.boards),
            return_exceptions=True,
        )
        out: list[dict[str, Any]] = []
        for res in results:
            if isinstance(res, list):
                out.extend(res)
        return out


class LeverAdapter(JobSourceAdapter):
    """Public Lever postings feed adapter (employer-specific board slugs)."""

    name = "Lever ATS"
    source_type = "official_ats"

    def __init__(self, settings: Settings) -> None:
        self.boards = _parse_board_overrides(settings.lever_board_slugs, LEVER_BOARDS)

    def is_configured(self) -> bool:
        return bool(self.boards)

    def status_info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_type": self.source_type,
            "enabled": True,
            "requires_api_key": False,
            "note": f"Ready ({len(self.boards)} public employer boards; configure LEVER_BOARD_SLUGS to add more)",
        }

    async def _fetch_board(self, client: httpx.AsyncClient, company: str, slug: str) -> list[dict[str, Any]]:
        url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
        data = await _async_get_json(client, url)
        if not isinstance(data, list):
            return []
        items: list[dict[str, Any]] = []
        for j in data:
            title = str(j.get("text") or "").strip()
            hosted = str(j.get("hostedUrl") or j.get("applyUrl") or "").strip()
            if not title or not hosted.startswith("http") or not _is_relevant_tech_title(title):
                continue
            cats = j.get("categories") or {}
            loc = str(cats.get("location") or "").strip() or "Not disclosed"
            items.append({
                "external_id": str(j.get("id") or ""),
                "board_slug": slug,
                "company": company,
                "title": title,
                "location": loc,
                "employment_type": str(cats.get("commitment") or ""),
                "application_url": hosted,
                "source": self.name,
                "source_type": self.source_type,
                "posted_at": _format_ts(j.get("createdAt")),
                "description": str(j.get("descriptionPlain") or j.get("description") or ""),
            })
        items.sort(key=lambda x: str(x.get("posted_at") or ""), reverse=True)
        return items[:40]

    async def fetch(
        self,
        client: httpx.AsyncClient,
        *,
        queries: list[str],
        location: str,
        country: str | None = None,
        max_pages: int = 1,
    ) -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(8)

        async def _guarded(company: str, slug: str) -> list[dict[str, Any]]:
            async with sem:
                return await self._fetch_board(client, company, slug)

        results = await asyncio.gather(
            *(_guarded(c, s) for c, s in self.boards),
            return_exceptions=True,
        )
        out: list[dict[str, Any]] = []
        for res in results:
            if isinstance(res, list):
                out.extend(res)
        return out


class AshbyAdapter(JobSourceAdapter):
    """Public Ashby job-board feed adapter."""

    name = "Ashby ATS"
    source_type = "official_ats"

    def __init__(self, settings: Settings) -> None:
        self.boards = _parse_board_overrides(settings.ashby_board_slugs, ASHBY_BOARDS)

    def is_configured(self) -> bool:
        return bool(self.boards)

    def status_info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_type": self.source_type,
            "enabled": True,
            "requires_api_key": False,
            "note": f"Ready ({len(self.boards)} public employer boards; configure ASHBY_BOARD_SLUGS to add more)",
        }

    async def _fetch_board(self, client: httpx.AsyncClient, company: str, slug: str) -> list[dict[str, Any]]:
        url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
        data = await _async_get_json(client, url)
        if not isinstance(data, dict):
            return []
        items: list[dict[str, Any]] = []
        for j in data.get("jobs") or []:
            title = str(j.get("title") or "").strip()
            job_url = str(j.get("jobUrl") or j.get("applyUrl") or "").strip()
            if not title or not job_url.startswith("http") or not _is_relevant_tech_title(title):
                continue
            loc = str(j.get("location") or "").strip() or ("Remote" if j.get("isRemote") else "Not disclosed")
            items.append({
                "external_id": str(j.get("id") or ""),
                "board_slug": slug,
                "company": company,
                "title": title,
                "location": loc,
                "work_mode": "Remote" if j.get("isRemote") else "",
                "employment_type": str(j.get("employmentType") or ""),
                "application_url": job_url,
                "source": self.name,
                "source_type": self.source_type,
                "posted_at": _format_ts(j.get("publishedAt")),
                "description": str(j.get("descriptionPlain") or j.get("descriptionHtml") or ""),
            })
        items.sort(key=lambda x: str(x.get("posted_at") or ""), reverse=True)
        return items[:40]

    async def fetch(
        self,
        client: httpx.AsyncClient,
        *,
        queries: list[str],
        location: str,
        country: str | None = None,
        max_pages: int = 1,
    ) -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(8)

        async def _guarded(company: str, slug: str) -> list[dict[str, Any]]:
            async with sem:
                return await self._fetch_board(client, company, slug)

        results = await asyncio.gather(
            *(_guarded(c, s) for c, s in self.boards),
            return_exceptions=True,
        )
        out: list[dict[str, Any]] = []
        for res in results:
            if isinstance(res, list):
                out.extend(res)
        return out


class ArbeitnowAdapter(JobSourceAdapter):
    """Public Arbeitnow job-board API adapter."""

    name = "Arbeitnow"
    source_type = "aggregator"

    def is_configured(self) -> bool:
        return True

    async def fetch(
        self,
        client: httpx.AsyncClient,
        *,
        queries: list[str],
        location: str,
        country: str | None = None,
        max_pages: int = 1,
    ) -> list[dict[str, Any]]:
        data = await _async_get_json(client, "https://www.arbeitnow.com/api/job-board-api")
        if not isinstance(data, dict):
            return []
        items: list[dict[str, Any]] = []
        for j in data.get("data") or []:
            title = str(j.get("title") or "").strip()
            url = str(j.get("url") or "").strip()
            if not title or not url.startswith("http") or not _is_relevant_tech_title(title):
                continue
            tags = " ".join(j.get("tags") or [])
            loc = "Remote" if j.get("remote") else (str(j.get("location") or "").strip() or "Not disclosed")
            items.append({
                "external_id": str(j.get("slug") or ""),
                "company": str(j.get("company_name") or "Unknown").strip(),
                "title": title,
                "location": loc,
                "work_mode": "Remote" if j.get("remote") else "",
                "application_url": url,
                "source": self.name,
                "source_type": self.source_type,
                "posted_at": _format_ts(j.get("created_at")),
                "description": f"{tags} {j.get('description', '')}",
            })
        return items


class RemotiveAdapter(JobSourceAdapter):
    """Public Remotive remote jobs API adapter."""

    name = "Remotive"
    source_type = "aggregator"

    def is_configured(self) -> bool:
        return True

    async def fetch(
        self,
        client: httpx.AsyncClient,
        *,
        queries: list[str],
        location: str,
        country: str | None = None,
        max_pages: int = 1,
    ) -> list[dict[str, Any]]:
        data = await _async_get_json(client, "https://remotive.com/api/remote-jobs?limit=80")
        if not isinstance(data, dict):
            return []
        items: list[dict[str, Any]] = []
        for j in data.get("jobs") or []:
            title = str(j.get("title") or "").strip()
            url = str(j.get("url") or "").strip()
            if not title or not url.startswith("http") or not _is_relevant_tech_title(title):
                continue
            items.append({
                "external_id": str(j.get("id") or ""),
                "company": str(j.get("company_name") or "Unknown").strip(),
                "title": title,
                "location": str(j.get("candidate_required_location") or "Remote").strip(),
                "work_mode": "Remote",
                "employment_type": str(j.get("job_type") or ""),
                "salary_text": str(j.get("salary") or "").strip() or None,
                "application_url": url,
                "source": self.name,
                "source_type": self.source_type,
                "posted_at": _format_ts(j.get("publication_date")),
                "description": str(j.get("description") or ""),
            })
        return items


class GroqWebSearchAdapter(JobSourceAdapter):
    """Optional Groq browser_search adapter returning verified tool URLs only."""

    name = "Groq Web Search"
    source_type = "web_search"
    requires_api_key = True

    def __init__(self, llm: GroqLLMClient) -> None:
        self.llm = llm

    def is_configured(self) -> bool:
        return self.llm.is_configured

    def status_info(self) -> dict[str, Any]:
        ok = self.is_configured()
        return {
            "name": self.name,
            "source_type": self.source_type,
            "enabled": ok,
            "requires_api_key": True,
            "note": "Ready (uses GROQ_API_KEY browser_search)" if ok else "Disabled: set GROQ_API_KEY in .env or Sidebar Settings",
        }

    async def fetch(
        self,
        client: httpx.AsyncClient,
        *,
        queries: list[str],
        location: str,
        country: str | None = None,
        max_pages: int = 1,
    ) -> list[dict[str, Any]]:
        if not self.is_configured() or not queries:
            return []
        loc = location.strip() or "India"
        prompt = (
            f"Search official career sites and reputable job boards for currently open postings matching "
            f"{', '.join(queries[:3])} in {loc}. Return direct job posting/application URLs only."
        )
        # Let errors propagate to SourceRegistry telemetry instead of silently returning []
        resp = await asyncio.to_thread(self.llm.web_search, prompt=prompt)

        out: list[dict[str, Any]] = []
        for item in resp.get("verified_results") or []:
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            if not url or not _is_job_listing_url(url):
                continue
            company, role_title = _infer_company_from_url_or_title(title, url)
            if not _is_relevant_tech_title(role_title):
                continue
            out.append({
                "company": company[:60],
                "title": role_title[:140],
                "location": loc,
                "application_url": url,
                "source": _source_label_from_url(url),
                "source_type": self.source_type,
                "posted_at": "",
                "description": str(item.get("snippet") or ""),
            })
        return out


class SourceRegistry:
    """Runs configured adapters concurrently with pooled connections and TTL caching."""

    def __init__(self, settings: Settings, llm: GroqLLMClient, adapters: list[JobSourceAdapter] | None = None) -> None:
        self.settings = settings
        self.adapters: list[JobSourceAdapter] = adapters or [
            JSearchAdapter(settings),
            GreenhouseAdapter(settings),
            LeverAdapter(settings),
            AshbyAdapter(settings),
            ArbeitnowAdapter(),
            RemotiveAdapter(),
            GroqWebSearchAdapter(llm),
        ]
        self._cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

    def list_statuses(self) -> list[dict[str, Any]]:
        return [a.status_info() for a in self.adapters]

    async def discover_async(
        self,
        *,
        queries: list[str],
        location: str,
        country: str | None = None,
        include_web_search: bool = False,
        force_refresh: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Run all enabled adapters concurrently and return (raw_jobs, per_source_telemetry)."""
        ttl = self.settings.job_cache_ttl_minutes * 60
        active_adapters = [
            a
            for a in self.adapters
            if a.is_configured() and (include_web_search or a.source_type != "web_search")
        ]
        limits = httpx.Limits(
            max_keepalive_connections=self.settings.job_max_concurrent_requests,
            max_connections=self.settings.job_max_concurrent_requests * 2,
        )
        telemetry: list[dict[str, Any]] = []
        raw_jobs: list[dict[str, Any]] = []

        async with httpx.AsyncClient(
            timeout=min(6.0, self.settings.job_request_timeout_seconds),
            follow_redirects=True,
            limits=limits,
            headers={"User-Agent": "PrepPilot-JobVerifier/1.0"},
        ) as client:
            async def _run_one(adapter: JobSourceAdapter) -> tuple[str, list[dict[str, Any]], str | None, bool, float]:
                cache_key = f"{adapter.name}|{','.join(sorted(q.lower() for q in queries[:3]))}|{location.lower()}|{country or ''}"
                if not force_refresh and cache_key in self._cache:
                    ts, cached = self._cache[cache_key]
                    if (time.monotonic() - ts) <= ttl:
                        return adapter.name, list(cached), None, True, 0.0
                t0 = time.perf_counter()
                try:
                    batch = await asyncio.wait_for(
                        adapter.fetch(
                            client,
                            queries=queries,
                            location=location,
                            country=country,
                        ),
                        timeout=18.0,
                    )
                    ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if batch:
                        self._cache[cache_key] = (time.monotonic(), list(batch))
                    return adapter.name, batch, None, False, ms
                except asyncio.TimeoutError:
                    ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return adapter.name, [], "Timed out after 18s", False, ms
                except Exception as exc:
                    ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return adapter.name, [], str(exc), False, ms

            results = await asyncio.gather(*(_run_one(a) for a in active_adapters))

        for name, batch, err, cached_hit, ms in results:
            telemetry.append({
                "source": name,
                "status": "error" if err else ("cached" if cached_hit else "ok"),
                "count": len(batch),
                "latency_ms": ms,
                "error": err,
            })
            raw_jobs.extend(batch)

        # Include explicitly disabled sources so UI never hides missing credentials
        active_names = {a.name for a in active_adapters}
        for a in self.adapters:
            if a.name not in active_names:
                info = a.status_info()
                telemetry.append({
                    "source": a.name,
                    "status": "disabled",
                    "count": 0,
                    "latency_ms": 0.0,
                    "error": info["note"],
                })
        return raw_jobs, telemetry

    def discover(
        self,
        *,
        queries: list[str],
        location: str,
        country: str | None = None,
        include_web_search: bool = False,
        force_refresh: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Synchronous bridge usable from FastAPI worker threads or CLI/tests."""
        return asyncio.run(
            self.discover_async(
                queries=queries,
                location=location,
                country=country,
                include_web_search=include_web_search,
                force_refresh=force_refresh,
            )
        )
