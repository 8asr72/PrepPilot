"""Orchestration service uniting profiles, async discovery, verification, matching, tracking, and prep."""

from __future__ import annotations

import logging
import time
from typing import Any

from preppilot.config import Settings
from preppilot.db.sqlite_store import SQLiteStore
from preppilot.interview.job_matcher import _heuristic_recommend_roles
from preppilot.interview.mock_interviewer import MockInterviewer
from preppilot.jobs.adapters import SourceRegistry
from preppilot.jobs.intelligence import JobInterviewPrep, SkillGapAnalyzer
from preppilot.jobs.matcher import (
    HybridJobMatcher,
    build_dual_sections,
    filter_and_sort_jobs,
)
from preppilot.jobs.models import (
    ApplicationStatus,
    CandidateProfile,
    JobStatus,
    MatchWeights,
)
from preppilot.jobs.normalizer import deduplicate_jobs, normalize_raw_job
from preppilot.jobs.profile import (
    build_candidate_profile,
    merge_user_profile_edits,
    profile_source_hash,
)
from preppilot.jobs.verifier import JobVerifier
from preppilot.llm.groq_client import GroqLLMClient
from preppilot.retrieval.embeddings import EmbeddingProvider
from preppilot.retrieval.reranker import RerankerProvider

logger = logging.getLogger(__name__)


class JobIntelligenceService:
    """High-level facade injected into AppContainer for Job Discovery & Career Intelligence."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: SQLiteStore,
        embedder: EmbeddingProvider,
        reranker: RerankerProvider,
        llm: GroqLLMClient,
        mock_interviewer: MockInterviewer | None = None,
        registry: SourceRegistry | None = None,
        verifier: JobVerifier | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.llm = llm
        self.mock_interviewer = mock_interviewer
        self.registry = registry or SourceRegistry(settings=settings, llm=llm)
        self.verifier = verifier or JobVerifier(
            timeout_seconds=settings.job_request_timeout_seconds,
            ttl_minutes=settings.job_verification_ttl_minutes,
            max_concurrent=settings.job_max_concurrent_requests,
        )
        self.matcher = HybridJobMatcher(
            store=store,
            embedder=embedder,
            reranker=reranker,
            weights=MatchWeights(
                skills=settings.job_weight_skills,
                semantic=settings.job_weight_semantic,
                projects_experience=settings.job_weight_projects,
                education_graduation=settings.job_weight_education,
                location_work_mode=settings.job_weight_location,
            ),
            rrf_k=settings.rrf_k,
        )
        self.gap_analyzer = SkillGapAnalyzer(store=store, llm=llm)
        self.interview_prep = JobInterviewPrep(llm=llm)

    # ------------------------------------------------------------------
    # Phase 1: Cached, editable Candidate Profile
    # ------------------------------------------------------------------
    def get_or_build_profile(self, resume_id: str, *, force_rebuild: bool = False) -> CandidateProfile:
        resume = self.store.get_resume(resume_id)
        if not resume:
            raise KeyError(f"Resume not found: {resume_id}")
        src_hash = profile_source_hash(resume["raw_text"], resume["parsed"])
        cached = self.store.get_candidate_profile(resume_id)
        if cached and not force_rebuild:
            # Preserve user-edited profiles even across re-reads unless force_rebuild requested
            if cached["is_user_edited"] or cached["source_hash"] == src_hash:
                return CandidateProfile.from_dict(
                    resume_id, cached["profile"], is_user_edited=cached["is_user_edited"]
                )
        profile = build_candidate_profile(resume)
        self.store.upsert_candidate_profile(
            resume_id=resume_id,
            profile=profile.to_dict(),
            source_hash=src_hash,
            is_user_edited=False,
        )
        return profile

    def update_profile(self, resume_id: str, updates: dict[str, Any]) -> CandidateProfile:
        resume = self.store.get_resume(resume_id)
        if not resume:
            raise KeyError(f"Resume not found: {resume_id}")
        current = self.get_or_build_profile(resume_id)
        merged = merge_user_profile_edits(current, updates)
        src_hash = profile_source_hash(resume["raw_text"], resume["parsed"])
        self.store.upsert_candidate_profile(
            resume_id=resume_id,
            profile=merged.to_dict(),
            source_hash=src_hash,
            is_user_edited=True,
        )
        return merged

    def source_statuses(self) -> list[dict[str, Any]]:
        return self.registry.list_statuses()

    # ------------------------------------------------------------------
    # Phases 2–8: Discover -> Normalize -> Dedupe -> Verify -> Match
    # ------------------------------------------------------------------
    def discover_and_match(
        self,
        *,
        resume_id: str,
        extra_roles: list[str] | None = None,
        preferred_location: str = "",
        country: str | None = None,
        preferred_work_mode: str = "",
        region: str = "all",
        city_filter: str = "",
        employment_types: list[str] | None = None,
        work_modes: list[str] | None = None,
        company_filter: str = "",
        title_filter: str = "",
        max_experience_years: float | None = None,
        min_salary: float | None = None,
        max_salary: float | None = None,
        eligibility_statuses: list[str] | None = None,
        verification_statuses: list[str] | None = None,
        sort_by: str = "best_match",
        include_web_search: bool = False,
        verify_availability: bool = True,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        resume = self.store.get_resume(resume_id)
        if not resume:
            raise KeyError(f"Resume not found: {resume_id}")
        profile = self.get_or_build_profile(resume_id)

        # Derive target search roles from profile (plus user-added extra roles)
        rec = _heuristic_recommend_roles(
            raw_text=resume["raw_text"],
            parsed=resume["parsed"],
            preferred_location=preferred_location,
        )
        derived_roles = [r["role"] for r in rec.get("recommended_roles", [])[:3]]
        search_queries = list(
            dict.fromkeys([
                *(x.strip() for x in (extra_roles or []) if x.strip()),
                *profile.preferred_roles,
                *derived_roles,
            ])
        )[:5] or ["Software Engineer", "AI/ML Intern"]

        t_discover = time.perf_counter()
        raw_jobs, telemetry = self.registry.discover(
            queries=search_queries,
            location=preferred_location or (profile.preferred_locations[0] if profile.preferred_locations else ""),
            country=country,
            include_web_search=include_web_search,
            force_refresh=force_refresh,
        )
        discover_ms = round((time.perf_counter() - t_discover) * 1000.0, 2)

        # Normalize & deduplicate BEFORE expensive persistence/embeddings/reranking
        t_norm = time.perf_counter()
        normalized = [n for r in raw_jobs if (n := normalize_raw_job(r)) is not None]
        deduped, dup_removed = deduplicate_jobs(normalized)
        norm_dedupe_ms = round((time.perf_counter() - t_norm) * 1000.0, 2)

        # Single-transaction batched SQLite persistence (prevents 1000+ WAL commits)
        t_persist = time.perf_counter()
        persisted_jobs = self.store.upsert_jobs_batch([nj.to_dict() for nj in deduped])
        persist_ms = round((time.perf_counter() - t_persist) * 1000.0, 2)

        # If live discovery yielded nothing (e.g., offline), fall back only to cached non-demo DB jobs
        if not persisted_jobs:
            persisted_jobs = self.store.list_jobs(include_demo=False, include_closed=False, limit=120)

        # Fast first-stage shortlist (apply user filters + keyword/freshness pre-rank) so CPU
        # embeddings, Cross-Encoder reranking, and live verification run only on the best ~80 jobs!
        pre_filtered = filter_and_sort_jobs(
            persisted_jobs,
            region=region,
            country=country or "",
            city=city_filter,
            employment_types=employment_types,
            work_modes=work_modes,
            company=company_filter,
            title_query=title_filter,
            max_experience_years=max_experience_years,
            min_salary=min_salary,
            max_salary=max_salary,
            sort_by="newest",
        )
        pool_for_matching = pre_filtered if pre_filtered else []
        if len(pool_for_matching) > 80:
            profile_sk_low = {s.lower() for s in profile.skills}
            pool_for_matching.sort(
                key=lambda j: (
                    sum(1 for s in (j.get("required_skills") or []) if s.lower() in profile_sk_low)
                    + sum(0.5 for s in (j.get("preferred_skills") or []) if s.lower() in profile_sk_low),
                    str(j.get("posted_at") or ""),
                ),
                reverse=True,
            )
            pool_for_matching = pool_for_matching[:80]

        # Phase 6: Hybrid matching on shortlisted jobs first (fast CPU embedding + Cross-Encoder)
        t_match = time.perf_counter()
        ranked = self.matcher.score_and_rank(
            profile=profile,
            raw_resume_text=resume["raw_text"],
            jobs=pool_for_matching,
            preferred_location=preferred_location,
            preferred_work_mode=preferred_work_mode,
            shortlist_size=25,
            persist_matches=True,
        )
        match_ms = round((time.perf_counter() - t_match) * 1000.0, 2)

        # Phase 4: Verify availability for the top ranked/fresh shortlisted jobs (NOT 30 random ones!)
        t_verify = time.perf_counter()
        verified_open = 0
        needs_recheck = 0
        closed_count = 0
        if verify_availability and ranked:
            # Verify top resume matches + newest postings (up to job_verify_max_jobs)
            verify_cap = min(25, self.settings.job_verify_max_jobs)
            by_fresh = sorted(ranked, key=lambda x: str(x.get("posted_at") or ""), reverse=True)
            priority_ids: list[str] = []
            seen_p: set[str] = set()
            for item in (*ranked[:12], *by_fresh[:18]):
                jid = item["job_id"]
                if jid not in seen_p and (force_refresh or self.verifier.is_verification_stale(item)):
                    seen_p.add(jid)
                    priority_ids.append(jid)
                if len(priority_ids) >= verify_cap:
                    break
            id_set = set(priority_ids)
            to_check = [j for j in ranked if j["job_id"] in id_set]
            if to_check:
                ver_results = self.verifier.verify_batch(to_check)
                self.store.record_job_verifications_batch(ver_results)
                ver_map = {vr["job_id"]: vr for vr in ver_results}
                for idx, j in enumerate(ranked):
                    if j["job_id"] in ver_map:
                        vr = ver_map[j["job_id"]]
                        ranked[idx] = {
                            **j,
                            "verification_status": vr["status"],
                            "last_verified_at": vr["checked_at"],
                            "verification_evidence": vr["checks"],
                        }
        verify_ms = round((time.perf_counter() - t_verify) * 1000.0, 2)

        for j in ranked:
            st_val = j.get("verification_status")
            if st_val == JobStatus.VERIFIED_OPEN.value:
                verified_open += 1
            elif st_val == JobStatus.CLOSED.value:
                closed_count += 1
            else:
                needs_recheck += 1

        # Remove jobs confirmed CLOSED during live verification
        ranked_open = [j for j in ranked if j.get("verification_status") != JobStatus.CLOSED.value]

        # Phase 8: Functional filtering & sorting preserving both independent sections
        filtered = filter_and_sort_jobs(
            ranked_open,
            region=region,
            country=country or "",
            city=city_filter,
            employment_types=employment_types,
            work_modes=work_modes,
            company=company_filter,
            title_query=title_filter,
            max_experience_years=max_experience_years,
            min_salary=min_salary,
            max_salary=max_salary,
            eligibility_statuses=eligibility_statuses,
            verification_statuses=verification_statuses,
            sort_by=sort_by,
        )

        sections = build_dual_sections(filtered, preferred_location=preferred_location)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.info(
            "discover_and_match completed in %.1fms (raw=%d, unique=%d, shortlist=%d, persist=%.1fms, match=%.1fms, verify=%.1fms)",
            elapsed_ms, len(raw_jobs), len(deduped), len(pool_for_matching), persist_ms, match_ms, verify_ms,
        )

        return {
            "resume_id": resume_id,
            "profile": profile.to_dict(),
            "search_queries": search_queries,
            "source_telemetry": telemetry,
            "dedup_summary": {
                "raw_fetched": len(raw_jobs),
                "normalized": len(normalized),
                "unique_jobs": len(deduped),
                "duplicates_removed": dup_removed,
            },
            "verification_summary": {
                "verified_open": verified_open,
                "needs_recheck": needs_recheck,
                "closed_excluded": closed_count,
            },
            "top_resume_matches": sections["top_resume_matches"],
            "top_active_opportunities": sections["top_active_opportunities"],
            "note_active_section": sections["note_active_section"],
            "score_disclaimer": sections["score_disclaimer"],
            "filtered_total": len(filtered),
            "filtered_jobs": filtered[:60],
            "latency_ms": elapsed_ms,
            "stage_latency_ms": {
                "discover_ms": discover_ms,
                "norm_dedupe_ms": norm_dedupe_ms,
                "persist_ms": persist_ms,
                "match_ms": match_ms,
                "verify_ms": verify_ms,
            },
            "recommended_roles": rec.get("recommended_roles", []),
        }

    def filter_cached_jobs(
        self,
        *,
        resume_id: str,
        region: str = "all",
        country: str = "",
        city: str = "",
        employment_types: list[str] | None = None,
        work_modes: list[str] | None = None,
        company_filter: str = "",
        title_filter: str = "",
        max_experience_years: float | None = None,
        min_salary: float | None = None,
        max_salary: float | None = None,
        eligibility_statuses: list[str] | None = None,
        verification_statuses: list[str] | None = None,
        sort_by: str = "best_match",
        preferred_location: str = "",
    ) -> dict[str, Any]:
        """Fast re-filter/sort over cached DB matches without re-calling external APIs."""
        rows = self.store.list_resume_job_matches(resume_id)
        enriched = [
            {
                **r,
                "eligibility": (r.get("breakdown") or {}).get("eligibility", {"status": r["eligibility_status"]}),
                "matched_required_skills": (r.get("breakdown") or {}).get("matched_required_skills", []),
                "missing_required_skills": (r.get("breakdown") or {}).get("missing_required_skills", []),
                "matched_preferred_skills": (r.get("breakdown") or {}).get("matched_preferred_skills", []),
                "missing_preferred_skills": (r.get("breakdown") or {}).get("missing_preferred_skills", []),
                "relevant_projects": (r.get("breakdown") or {}).get("relevant_projects", []),
                "relevant_experience": (r.get("breakdown") or {}).get("relevant_experience", []),
            }
            for r in rows
            if r.get("verification_status") != JobStatus.CLOSED.value
        ]
        filtered = filter_and_sort_jobs(
            enriched,
            region=region,
            country=country,
            city=city,
            employment_types=employment_types,
            work_modes=work_modes,
            company=company_filter,
            title_query=title_filter,
            max_experience_years=max_experience_years,
            min_salary=min_salary,
            max_salary=max_salary,
            eligibility_statuses=eligibility_statuses,
            verification_statuses=verification_statuses,
            sort_by=sort_by,
        )
        sections = build_dual_sections(filtered, preferred_location=preferred_location)
        return {
            "resume_id": resume_id,
            "top_resume_matches": sections["top_resume_matches"],
            "top_active_opportunities": sections["top_active_opportunities"],
            "note_active_section": sections["note_active_section"],
            "score_disclaimer": sections["score_disclaimer"],
            "filtered_total": len(filtered),
            "filtered_jobs": filtered[:60],
        }

    def verify_single_job(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        res = self.verifier.verify_batch([job])[0]
        rec = self.store.record_job_verification(
            job_id=job_id,
            status=res["status"],
            http_status=res["http_status"],
            final_url=res["final_url"],
            checks=res["checks"],
            checked_at=res["checked_at"],
        )
        return {"job": self.store.get_job(job_id), "verification": rec}

    def generate_skill_gap(self, *, resume_id: str, job_id: str, use_llm: bool = True) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        profile = self.get_or_build_profile(resume_id)
        return self.gap_analyzer.analyze(profile=profile, job=job, use_llm=use_llm)

    def generate_interview_prep(
        self,
        *,
        resume_id: str,
        job_id: str,
        start_mock: bool = False,
        difficulty: str = "intermediate",
    ) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        profile = self.get_or_build_profile(resume_id)
        prep = self.interview_prep.generate(profile=profile, job=job)
        if start_mock and self.mock_interviewer is not None:
            mock_qs = [
                {
                    "question": q["question"],
                    "topic": q.get("topic") or q.get("category") or job["exact_title"],
                    "difficulty": q.get("difficulty") or difficulty,
                    "reference_context": f"{q.get('suggested_answer', '')}\nJD: {job.get('description', '')[:1200]}",
                }
                for q in prep["questions"][:6]
            ]
            iv = self.store.create_mock_interview(
                mode="resume",
                subject=f"{job['employer']} - {job['exact_title']}"[:80],
                resume_id=resume_id,
                difficulty=difficulty,
                questions=mock_qs,
            )
            prep["mock_interview"] = iv
        return prep

    def validate_application_status(self, status: str) -> str:
        norm = status.strip().upper()
        valid = {s.value for s in ApplicationStatus}
        if norm not in valid:
            raise ValueError(f"Invalid application status '{status}'. Allowed: {sorted(valid)}")
        return norm
