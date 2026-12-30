"""Phase 6, 7 & 8: Hybrid resume-to-job matching (FAISS + BM25 + RRF + Cross-Encoder) & dual sections."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from preppilot.db.sqlite_store import SQLiteStore
from preppilot.jobs.eligibility import evaluate_eligibility
from preppilot.jobs.models import (
    SCORE_DISCLAIMER,
    CandidateProfile,
    EligibilityStatus,
    JobStatus,
    MatchWeights,
)
from preppilot.jobs.profile import profile_text_for_embedding
from preppilot.retrieval.bm25_store import tokenize_technical
from preppilot.retrieval.embeddings import EmbeddingProvider
from preppilot.retrieval.reranker import RerankerProvider
from preppilot.retrieval.rrf import reciprocal_rank_fusion

_EVIDENCE_WEIGHT = {
    "experience": 1.0,
    "project": 0.9,
    "listed": 0.72,
    "mentioned": 0.35,  # Passing mention does NOT count as strong practical experience
}


def _skill_in_profile(skill: str, profile: CandidateProfile) -> tuple[bool, float, str]:
    sk_low = skill.strip().lower()
    for cand_sk in profile.skills:
        if cand_sk.lower() == sk_low:
            ev = profile.skill_evidence.get(cand_sk, "listed")
            return True, _EVIDENCE_WEIGHT.get(ev, 0.7), ev
    return False, 0.0, ""


def _compute_posting_freshness_score(posted_at: str | None) -> float:
    if not posted_at:
        return 0.25
    try:
        dt = datetime.strptime(posted_at[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        age_days = max(0, (datetime.now(timezone.utc) - dt).days)
        return math.exp(-age_days / 30.0)
    except ValueError:
        return 0.25


def _posting_age_days(posted_at: str | None) -> int | None:
    if not posted_at:
        return None
    try:
        dt = datetime.strptime(posted_at[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return max(0, (datetime.now(timezone.utc) - dt).days)
    except ValueError:
        return None


def _project_and_experience_relevance(profile: CandidateProfile, job: dict[str, Any]) -> tuple[float, list[str], list[str]]:
    job_tokens = set(tokenize_technical(f"{job.get('exact_title', '')} {job.get('description', '')[:3000]}"))
    if not job_tokens:
        return 0.0, [], []

    relevant_projects: list[str] = []
    proj_scores: list[float] = []
    for p in profile.projects:
        p_toks = set(tokenize_technical(f"{p.get('name', '')} {p.get('summary', '')} {' '.join(p.get('tech_stack') or [])}"))
        if not p_toks:
            continue
        overlap = len(p_toks & job_tokens) / max(1, min(len(p_toks), 14))
        if overlap >= 0.14:
            relevant_projects.append(str(p.get("name") or "Project"))
            proj_scores.append(min(1.0, overlap * 1.6))

    relevant_exp: list[str] = []
    exp_scores: list[float] = []
    for e in (*profile.full_time_experience, *profile.internships):
        e_toks = set(tokenize_technical(f"{e.get('role', '')} {e.get('organization', '')} {' '.join(e.get('highlights') or [])}"))
        if not e_toks:
            continue
        overlap = len(e_toks & job_tokens) / max(1, min(len(e_toks), 14))
        if overlap >= 0.12:
            label = f"{e.get('role', '')}" + (f" @ {e['organization']}" if e.get("organization") else "")
            relevant_exp.append(label.strip())
            exp_scores.append(min(1.0, overlap * 1.8))

    best_proj = max(proj_scores, default=0.0)
    best_exp = max(exp_scores, default=0.0)
    # Combined relevance favoring direct experience slightly while valuing strong projects for freshers
    score = min(1.0, 0.55 * best_proj + 0.45 * best_exp) if (profile.full_time_experience or profile.internships) else best_proj
    return round(score, 4), relevant_projects[:3], relevant_exp[:3]


def _location_work_mode_score(
    profile: CandidateProfile,
    job: dict[str, Any],
    *,
    preferred_location: str = "",
    preferred_work_mode: str = "",
) -> float:
    job_loc = str(job.get("location") or "").lower()
    job_country = str(job.get("country") or "").lower()
    job_mode = str(job.get("work_mode") or "").lower()

    pref_loc = (preferred_location or (profile.preferred_locations[0] if profile.preferred_locations else "")).strip().lower()
    loc_score = 0.7
    if pref_loc and pref_loc not in ("any", "global", "worldwide", "all"):
        if pref_loc == "international":
            loc_score = 0.9 if (job_country and job_country != "india") or job_mode == "remote" else 0.35
        elif pref_loc == "india":
            if job_country == "india" or "india" in job_loc or any(c in job_loc for c in ("bengaluru", "bangalore", "hyderabad", "pune", "mumbai", "chennai", "noida", "gurugram", "gurgaon", "delhi")):
                loc_score = 1.0
            elif job_mode == "remote" and ("worldwide" in job_loc or "global" in job_loc or "anywhere" in job_loc or job_loc == "remote"):
                loc_score = 0.85
            else:
                loc_score = 0.2
        elif pref_loc in job_loc or pref_loc == job_country:
            loc_score = 1.0
        elif job_mode == "remote":
            loc_score = 0.75
        else:
            loc_score = 0.25

    mode_score = 0.7
    pref_m = (preferred_work_mode or (profile.work_mode[0] if profile.work_mode else "")).strip().lower()
    if pref_m and pref_m != "any":
        mode_score = 1.0 if job_mode == pref_m else (0.5 if job_mode == "not disclosed" else 0.25)

    return round(0.7 * loc_score + 0.3 * mode_score, 4)


def _education_alignment_score(elig_checks: dict[str, dict[str, Any]]) -> float:
    statuses = [
        elig_checks.get(k, {}).get("status", "not_specified")
        for k in ("degree", "specialization", "graduation_year")
    ]
    pts = []
    for st in statuses:
        if st == "pass":
            pts.append(1.0)
        elif st == "not_specified":
            pts.append(0.7)
        elif st == "uncertain":
            pts.append(0.55)
        else:
            pts.append(0.0)
    return round(sum(pts) / len(pts), 4)


def _build_explanation(
    *,
    job: dict[str, Any],
    match_pct: float,
    elig_status: EligibilityStatus,
    matched_req: list[str],
    missing_req: list[str],
    rel_projects: list[str],
    rel_exp: list[str],
    failed_mandatory: list[str],
) -> str:
    parts = [f"Estimated relevance: {match_pct:.0f}% ({elig_status.value})."]
    if matched_req:
        parts.append(f"Matched required skills: {', '.join(matched_req[:5])}.")
    if missing_req:
        parts.append(f"Missing required skills: {', '.join(missing_req[:4])}.")
    if rel_projects:
        parts.append(f"Relevant projects: {', '.join(rel_projects[:2])}.")
    if rel_exp:
        parts.append(f"Relevant experience: {', '.join(rel_exp[:2])}.")
    if failed_mandatory:
        parts.append(f"Mandatory concern: {failed_mandatory[0]}")
    return " ".join(parts)


class HybridJobMatcher:
    """Reuses PrepPilot's embedder, FAISS, BM25, RRF, and Cross-Encoder for job matching."""

    def __init__(
        self,
        *,
        store: SQLiteStore,
        embedder: EmbeddingProvider,
        reranker: RerankerProvider,
        weights: MatchWeights | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.weights = (weights or MatchWeights()).normalized()
        self.rrf_k = rrf_k

    def _get_or_compute_job_vectors(self, jobs: list[dict[str, Any]]) -> np.ndarray:
        """Cache job embeddings in SQLite keyed by model name to avoid re-embedding."""
        model_name = self.embedder.model_name
        missing_idxs: list[int] = []
        missing_texts: list[str] = []
        vectors: list[np.ndarray | None] = [None] * len(jobs)

        for idx, job in enumerate(jobs):
            cached = job.get("embedding")
            if cached and job.get("embedding_model") == model_name and len(cached) == self.embedder.dimension:
                vectors[idx] = np.asarray(cached, dtype=np.float32)
            else:
                missing_idxs.append(idx)
                text = f"{job.get('exact_title', '')}\n{job.get('employer', '')}\n{job.get('description', '')[:3000]}"
                missing_texts.append(text)

        if missing_texts:
            computed = self.embedder.embed_texts(missing_texts)
            batch_updates: list[tuple[str, list[float], str]] = []
            for pos, vec in zip(missing_idxs, computed):
                arr = np.asarray(vec, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    arr = arr / norm
                vectors[pos] = arr
                batch_updates.append((
                    jobs[pos]["job_id"],
                    [round(float(x), 6) for x in arr.tolist()],
                    model_name,
                ))
            self.store.update_job_embeddings_batch(batch_updates)

        mat = np.vstack([v for v in vectors if v is not None]).astype(np.float32)
        return mat

    def score_and_rank(
        self,
        *,
        profile: CandidateProfile,
        raw_resume_text: str,
        jobs: list[dict[str, Any]],
        preferred_location: str = "",
        preferred_work_mode: str = "",
        shortlist_size: int = 30,
        persist_matches: bool = True,
    ) -> list[dict[str, Any]]:
        """Execute 6-stage hybrid matching over deduplicated jobs."""
        if not jobs:
            return []

        # Exclude CLOSED jobs outright from matching
        open_candidates = [j for j in jobs if j.get("verification_status") != JobStatus.CLOSED.value]
        if not open_candidates:
            return []

        # Stage 1: Hard eligibility evaluation for every candidate job
        elig_map = {
            j["job_id"]: evaluate_eligibility(profile, j, preferred_location=preferred_location)
            for j in open_candidates
        }

        # Stage 2 & 3: Dense FAISS cosine + sparse BM25 + RRF fusion
        resume_embed_text = profile_text_for_embedding(profile, raw_resume_text)
        q_vec = np.asarray(self.embedder.embed_query(resume_embed_text), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm

        job_matrix = self._get_or_compute_job_vectors(open_candidates)
        dim = job_matrix.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(job_matrix)
        top_n = min(len(open_candidates), max(shortlist_size, 50))
        sim_scores, sim_idxs = index.search(q_vec.reshape(1, -1), top_n)

        vector_hits: list[tuple[dict[str, Any], float]] = []
        semantic_score_by_id: dict[str, float] = {}
        for idx, sim in zip(sim_idxs[0], sim_scores[0]):
            if idx < 0:
                continue
            j = open_candidates[int(idx)]
            sim_clamped = max(0.0, min(1.0, float(sim)))
            semantic_score_by_id[j["job_id"]] = sim_clamped
            vector_hits.append(({"chunk_id": j["job_id"], "job": j}, sim_clamped))

        # BM25 stage over job title + required/preferred skills + description
        corpus_docs = [
            f"{j.get('exact_title', '')} {' '.join(j.get('required_skills') or [])} "
            f"{' '.join(j.get('preferred_skills') or [])} {j.get('description', '')[:2500]}"
            for j in open_candidates
        ]
        tokenized_corpus = [tokenize_technical(doc) or ["job"] for doc in corpus_docs]
        bm25 = BM25Okapi(tokenized_corpus)
        q_tokens = tokenize_technical(resume_embed_text) or ["software"]
        bm25_raw = bm25.get_scores(q_tokens)
        bm25_pairs = sorted(
            [(i, float(s)) for i, s in enumerate(bm25_raw)],
            key=lambda p: p[1],
            reverse=True,
        )[:top_n]
        bm25_hits = [
            ({"chunk_id": open_candidates[i]["job_id"], "job": open_candidates[i]}, s)
            for i, s in bm25_pairs
        ]

        fused = reciprocal_rank_fusion(
            {"vector": vector_hits, "bm25": bm25_hits},
            k=self.rrf_k,
        )

        # Stage 5: Cross-Encoder reranking on shortlist only (keeps latency low!)
        shortlist = fused[: max(1, min(shortlist_size, len(fused)))]
        rerank_by_id: dict[str, float] = {}
        if shortlist:
            rerank_texts = [
                f"{cand.chunk['job'].get('exact_title', '')} at {cand.chunk['job'].get('employer', '')}. "
                f"{cand.chunk['job'].get('description', '')[:1200]}"
                for cand in shortlist
            ]
            rr_scores = self.reranker.score_pairs(resume_embed_text[:1200], rerank_texts)
            for cand, sc in zip(shortlist, rr_scores):
                rerank_by_id[cand.chunk["chunk_id"]] = max(0.0, min(1.0, float(sc)))

        # Stage 6: Deterministic weighted scoring with explicit mandatory requirement separation
        w = self.weights
        results: list[dict[str, Any]] = []
        match_batch: list[dict[str, Any]] = []
        for j in open_candidates:
            jid = j["job_id"]
            elig = elig_map[jid]

            req_skills = list(j.get("required_skills") or [])
            pref_skills = list(j.get("preferred_skills") or [])
            matched_req: list[str] = []
            missing_req: list[str] = []
            matched_pref: list[str] = []
            missing_pref: list[str] = []
            req_weight_sum = 0.0
            pref_weight_sum = 0.0

            for sk in req_skills:
                ok, ev_w, _ = _skill_in_profile(sk, profile)
                if ok:
                    matched_req.append(sk)
                    req_weight_sum += ev_w
                else:
                    missing_req.append(sk)

            for sk in pref_skills:
                ok, ev_w, _ = _skill_in_profile(sk, profile)
                if ok:
                    matched_pref.append(sk)
                    pref_weight_sum += ev_w
                else:
                    missing_pref.append(sk)

            if req_skills and pref_skills:
                skill_score = 0.78 * (req_weight_sum / len(req_skills)) + 0.22 * (pref_weight_sum / len(pref_skills))
            elif req_skills:
                skill_score = req_weight_sum / len(req_skills)
            elif pref_skills:
                skill_score = pref_weight_sum / len(pref_skills)
            else:
                skill_score = 0.4  # Incomplete JD skills -> neutral partial score

            semantic_raw = semantic_score_by_id.get(jid, 0.0)
            # Blend slight reranker bonus only inside semantic band without hiding missing skills
            rerank_val = rerank_by_id.get(jid)
            semantic_score = (0.7 * semantic_raw + 0.3 * rerank_val) if rerank_val is not None else semantic_raw

            proj_exp_score, rel_projects, rel_exp = _project_and_experience_relevance(profile, j)
            edu_score = _education_alignment_score(elig.checks)
            loc_score = _location_work_mode_score(
                profile,
                j,
                preferred_location=preferred_location,
                preferred_work_mode=preferred_work_mode,
            )

            raw_pct = 100.0 * (
                w.skills * skill_score
                + w.semantic * semantic_score
                + w.projects_experience * proj_exp_score
                + w.education_graduation * edu_score
                + w.location_work_mode * loc_score
            )
            # Mandatory gate: a failed mandatory requirement must NEVER be disguised by semantic score!
            mandatory_capped = False
            if elig.status == EligibilityStatus.NOT_ELIGIBLE:
                raw_pct = min(raw_pct, 49.0)
                mandatory_capped = True

            match_pct = round(max(0.0, min(100.0, raw_pct)), 1)
            all_matched = list(dict.fromkeys([*matched_req, *matched_pref]))
            all_missing = list(dict.fromkeys([*missing_req, *missing_pref]))
            explanation = _build_explanation(
                job=j,
                match_pct=match_pct,
                elig_status=elig.status,
                matched_req=matched_req,
                missing_req=missing_req,
                rel_projects=rel_projects,
                rel_exp=rel_exp,
                failed_mandatory=elig.failed_mandatory,
            )
            breakdown = {
                "weights": w.to_dict(),
                "components": {
                    "skill_relevance": round(skill_score * 100.0, 1),
                    "semantic_similarity": round(semantic_score * 100.0, 1),
                    "projects_experience": round(proj_exp_score * 100.0, 1),
                    "education_graduation": round(edu_score * 100.0, 1),
                    "location_work_mode": round(loc_score * 100.0, 1),
                },
                "rerank_score": round(rerank_val, 4) if rerank_val is not None else None,
                "mandatory_capped": mandatory_capped,
                "matched_required_skills": matched_req,
                "matched_preferred_skills": matched_pref,
                "missing_required_skills": missing_req,
                "missing_preferred_skills": missing_pref,
                "relevant_projects": rel_projects,
                "relevant_experience": rel_exp,
                "eligibility": elig.to_dict(),
                "score_label": "Estimated relevance score (Resume Match %)",
            }

            if persist_matches:
                match_batch.append({
                    "resume_id": profile.resume_id,
                    "job_id": jid,
                    "match_score": match_pct,
                    "eligibility_status": elig.status.value,
                    "breakdown": breakdown,
                    "matched_skills": all_matched,
                    "missing_skills": all_missing,
                    "explanation": explanation,
                })

            item = {
                **{k: v for k, v in j.items() if k != "embedding"},
                "match_score": match_pct,
                "score_label": "Estimated relevance score",
                "eligibility_status": elig.status.value,
                "eligibility": elig.to_dict(),
                "matched_skills": all_matched,
                "missing_skills": all_missing,
                "matched_required_skills": matched_req,
                "matched_preferred_skills": matched_pref,
                "missing_required_skills": missing_req,
                "missing_preferred_skills": missing_pref,
                "relevant_projects": rel_projects,
                "relevant_experience": rel_exp,
                "breakdown": breakdown,
                "explanation": explanation,
                "age_days": _posting_age_days(j.get("posted_at")),
            }
            results.append(item)

        if persist_matches and match_batch:
            self.store.upsert_resume_job_matches_batch(match_batch)

        results.sort(
            key=lambda r: (
                0 if r["eligibility_status"] == EligibilityStatus.ELIGIBLE.value else (1 if r["eligibility_status"] == EligibilityStatus.POTENTIALLY_ELIGIBLE.value else 2),
                -r["match_score"],
            )
        )
        return results


def filter_and_sort_jobs(
    jobs: list[dict[str, Any]],
    *,
    region: str = "all",
    country: str = "",
    city: str = "",
    employment_types: list[str] | None = None,
    work_modes: list[str] | None = None,
    company: str = "",
    title_query: str = "",
    max_experience_years: float | None = None,
    min_salary: float | None = None,
    max_salary: float | None = None,
    eligibility_statuses: list[str] | None = None,
    verification_statuses: list[str] | None = None,
    sort_by: str = "best_match",
) -> list[dict[str, Any]]:
    """Apply real, functional filters & sorting across discovered job records."""
    emp_set = {e.lower() for e in (employment_types or []) if e}
    mode_set = {m.lower() for m in (work_modes or []) if m}
    elig_set = {e.upper() for e in (eligibility_statuses or []) if e}
    ver_set = {v.upper() for v in (verification_statuses or []) if v}
    comp_q = company.strip().lower()
    t_q = title_query.strip().lower()
    ctry_q = country.strip().lower()
    city_q = city.strip().lower()
    reg = (region or "all").strip().lower()

    out: list[dict[str, Any]] = []
    for j in jobs:
        j_country = str(j.get("country") or "").lower()
        j_city = str(j.get("city") or "").lower()
        j_loc = str(j.get("location") or "").lower()
        j_mode = str(j.get("work_mode") or "").lower()
        j_emp = str(j.get("employment_type") or "").lower()

        if reg == "india" and not (j_country == "india" or "india" in j_loc or any(c in j_loc for c in ("bengaluru", "bangalore", "hyderabad", "pune", "mumbai", "chennai", "noida", "gurugram", "delhi"))):
            continue
        if reg == "international" and j_country == "india":
            continue
        if ctry_q and ctry_q not in j_country and ctry_q not in j_loc:
            continue
        if city_q and city_q not in j_city and city_q not in j_loc:
            continue
        if emp_set and j_emp not in emp_set:
            continue
        # If user selects all 3 work modes, treat it as unrestricted (don't hide 'Not disclosed' ATS postings)
        if mode_set and not {"remote", "hybrid", "on-site"}.issubset(mode_set) and j_mode not in mode_set:
            continue
        if comp_q and comp_q not in str(j.get("employer") or "").lower():
            continue
        if t_q and t_q not in str(j.get("exact_title") or "").lower():
            continue
        if max_experience_years is not None:
            min_mo = j.get("experience_min_months")
            if min_mo is not None and min_mo > max_experience_years * 12.0:
                continue
        if min_salary is not None:
            s_hi = j.get("salary_max") or j.get("salary_min")
            if s_hi is None or float(s_hi) < min_salary:
                continue
        if max_salary is not None:
            s_lo = j.get("salary_min") or j.get("salary_max")
            if s_lo is None or float(s_lo) > max_salary:
                continue
        if elig_set and str(j.get("eligibility_status") or "").upper() not in elig_set:
            continue
        if ver_set and str(j.get("verification_status") or "").upper() not in ver_set:
            continue
        out.append(j)

    if sort_by == "newest":
        out.sort(key=lambda x: str(x.get("posted_at") or ""), reverse=True)
    elif sort_by == "company":
        out.sort(key=lambda x: str(x.get("employer") or "").lower())
    elif sort_by == "location":
        out.sort(key=lambda x: str(x.get("location") or "").lower())
    else:  # best_match
        out.sort(
            key=lambda x: (
                float(x.get("match_score") or 0.0),
                _compute_posting_freshness_score(x.get("posted_at")),
            ),
            reverse=True,
        )
    return out


def build_dual_sections(
    jobs: list[dict[str, Any]],
    *,
    preferred_location: str = "",
) -> dict[str, Any]:
    """Build Section A (Top 5 Best Resume Matches) & Section B (Top 10 Active Opportunities)."""
    # Section A: Top 5 eligible/potentially eligible non-closed matches ranked by relevance
    section_a_pool = [
        j
        for j in jobs
        if j.get("verification_status") != JobStatus.CLOSED.value
        and j.get("eligibility_status") in (EligibilityStatus.ELIGIBLE.value, EligibilityStatus.POTENTIALLY_ELIGIBLE.value)
        and not j.get("is_demo")
    ]
    section_a_pool.sort(
        key=lambda j: (
            0 if j.get("eligibility_status") == EligibilityStatus.ELIGIBLE.value else 1,
            -float(j.get("match_score") or 0.0),
            0 if j.get("verification_status") == JobStatus.VERIFIED_OPEN.value else 1,
        )
    )
    top_5_matches = section_a_pool[:5]

    # Section B: STRICTLY VERIFIED_OPEN jobs only! Independent of Top 5 match score.
    # Never pad missing slots with NEEDS_RECHECK, CLOSED, or demo listings.
    pref_loc = preferred_location.strip().lower()
    section_b_pool = [
        j
        for j in jobs
        if j.get("verification_status") == JobStatus.VERIFIED_OPEN.value
        and not j.get("is_demo")
    ]

    def _active_rank(j: dict[str, Any]) -> tuple[float, float, float, float]:
        freshness = _compute_posting_freshness_score(j.get("posted_at"))
        level_fit = 1.0 if j.get("eligibility_status") == EligibilityStatus.ELIGIBLE.value else (0.7 if j.get("eligibility_status") == EligibilityStatus.POTENTIALLY_ELIGIBLE.value else 0.3)
        loc_fit = 1.0 if (not pref_loc or pref_loc in str(j.get("location") or "").lower() or pref_loc in str(j.get("country") or "").lower() or j.get("work_mode") == "Remote") else 0.4
        rel = float(j.get("match_score") or 0.0) / 100.0
        return (freshness, loc_fit, level_fit, rel)

    section_b_pool.sort(key=_active_rank, reverse=True)
    top_10_active = section_b_pool[:10]

    return {
        "top_resume_matches": top_5_matches,
        "top_active_opportunities": top_10_active,
        "score_disclaimer": SCORE_DISCLAIMER,
        "note_active_section": (
            f"Showing {len(top_10_active)} verified-open opportunity(ies). "
            "Unverified (NEEDS_RECHECK) and CLOSED vacancies are strictly excluded."
        ),
    }
