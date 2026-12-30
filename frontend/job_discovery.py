"""Streamlit UI for Job Discovery, Resume Matching, Tracking, Skill Gaps, and Job Interview Prep."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from frontend.api_client import PrepPilotClient

APP_STATUS_OPTIONS = [
    "SAVED",
    "APPLIED",
    "ASSESSMENT",
    "INTERVIEW",
    "OFFER",
    "REJECTED",
    "WITHDRAWN",
]


def _fmt_missing(val: Any, fallback: str = "Not disclosed") -> str:
    if val is None:
        return fallback
    txt = str(val).strip()
    return txt if txt else fallback


def _ver_badge_color(status: str) -> str:
    if status == "VERIFIED_OPEN":
        return "green"
    if status == "CLOSED":
        return "red"
    return "orange"


def _elig_badge_color(status: str) -> str:
    if status == "ELIGIBLE":
        return "green"
    if status == "NOT_ELIGIBLE":
        return "red"
    return "blue"


def _render_job_card(
    client: PrepPilotClient,
    job: dict[str, Any],
    *,
    resume_id: str,
    prefix: str,
    rank: int | None = None,
    show_match_details: bool = True,
) -> None:
    jid = job["job_id"]
    key_base = f"{prefix}_{jid}"
    with st.container(border=True):
        top_l, top_r = st.columns([4.0, 1.5], vertical_alignment="top")
        with top_l:
            heading = f"**{f'{rank}. ' if rank is not None else ''}{job.get('exact_title', 'Untitled role')}** - {job.get('employer', 'Unknown')}"
            st.markdown(heading)

            badges = st.container(horizontal=True, gap="xxsmall")
            ver_status = str(job.get("verification_status") or "NEEDS_RECHECK")
            badges.badge(ver_status, color=_ver_badge_color(ver_status))
            if show_match_details and job.get("match_score") is not None:
                score = float(job["match_score"])
                badges.badge(
                    f"Resume Match: {score:.0f}% (est.)",
                    color="green" if score >= 65 else ("blue" if score >= 45 else "orange"),
                )
            elig_status = str(job.get("eligibility_status") or "")
            if elig_status:
                badges.badge(elig_status, color=_elig_badge_color(elig_status))

            loc_line = "  |  ".join([
                f"Location: {_fmt_missing(job.get('location'))}",
                f"Country: {_fmt_missing(job.get('country'))}",
                f"Mode: {_fmt_missing(job.get('work_mode'))}",
                f"Type: {_fmt_missing(job.get('employment_type'))}",
            ])
            st.caption(loc_line)

            meta_line = "  |  ".join([
                f"Experience: {_fmt_missing(job.get('experience_text'))}",
                f"Salary/stipend: {_fmt_missing(job.get('salary_text'))}",
                f"Posted: {_fmt_missing(job.get('posted_at'), 'Not available')}",
                f"Last verified: {_fmt_missing(job.get('last_verified_at'), 'Not verified yet')[:19]}",
            ])
            st.caption(meta_line)

            source_name = _fmt_missing(job.get("primary_source"), "Unknown")
            st.caption(f"Source: {source_name}  |  Application status: {ver_status}")

        with top_r:
            app_url = job.get("application_url") or ""
            if app_url.startswith(("http://", "https://")):
                st.link_button(
                    "Apply",
                    url=app_url,
                    icon=":material/open_in_new:",
                    width="stretch",
                )
            canon_url = job.get("canonical_url") or ""
            if canon_url and canon_url != app_url and canon_url.startswith(("http://", "https://")):
                st.link_button(
                    "Source",
                    url=canon_url,
                    icon=":material/link:",
                    width="stretch",
                )

        if show_match_details:
            matched = job.get("matched_skills") or []
            missing_req = job.get("missing_required_skills") or []
            missing_pref = job.get("missing_preferred_skills") or []
            missing_all = job.get("missing_skills") or []
            if matched:
                st.caption("Matched skills: " + ", ".join(matched[:10]))
            if missing_req:
                st.caption("Missing mandatory skills: " + ", ".join(missing_req[:8]))
            elif missing_all:
                st.caption("Missing skills: " + ", ".join(missing_all[:8]))
            if missing_pref:
                st.caption("Missing preferred skills: " + ", ".join(missing_pref[:6]))
            rel_proj = job.get("relevant_projects") or []
            rel_exp = job.get("relevant_experience") or []
            if rel_proj or rel_exp:
                ev_parts = []
                if rel_proj:
                    ev_parts.append("Projects: " + ", ".join(rel_proj))
                if rel_exp:
                    ev_parts.append("Experience: " + ", ".join(rel_exp))
                st.caption("Resume evidence: " + "  |  ".join(ev_parts))
            if job.get("explanation"):
                st.write(job["explanation"])

        ver_ev = job.get("verification_evidence") or {}
        if ver_ev.get("reason"):
            st.caption(f"Verification evidence: {ver_ev['reason']}")

        if show_match_details:
            elig_reasons = (job.get("eligibility") or {}).get("reasons") or []
            if elig_reasons:
                with st.expander("Eligibility breakdown"):
                    for r in elig_reasons:
                        st.markdown(f"- {r}")

        act_row = st.container(horizontal=True, gap="xxsmall")
        if act_row.button("Save", icon=":material/bookmark_add:", key=f"{key_base}_save"):
            try:
                client.save_job(jid, resume_id)
                st.success("Saved job and added to tracker.")
            except Exception as exc:
                st.error(str(exc), icon=":material/error:")
        if act_row.button("Mark applied", icon=":material/check:", key=f"{key_base}_applied"):
            try:
                client.upsert_job_application(
                    job_id=jid, resume_id=resume_id, status="APPLIED"
                )
                st.success("Marked as APPLIED.")
            except Exception as exc:
                st.error(str(exc), icon=":material/error:")
        if act_row.button("Verify now", icon=":material/verified:", key=f"{key_base}_verify"):
            with st.spinner("Checking live vacancy availability..."):
                try:
                    vres = client.verify_job(jid)
                    ver = vres["verification"]
                    # Update cached card state immediately so badge, timestamp, and evidence stay in sync
                    disc = st.session_state.get("last_job_discovery")
                    if isinstance(disc, dict):
                        for bucket in ("top_resume_matches", "top_active_opportunities", "filtered_jobs"):
                            for idx, item in enumerate(disc.get(bucket) or []):
                                if item.get("job_id") == jid:
                                    disc[bucket][idx] = {
                                        **item,
                                        "verification_status": ver["status"],
                                        "last_verified_at": ver["checked_at"],
                                        "verification_evidence": ver["checks"],
                                    }
                        st.session_state["last_job_discovery"] = disc
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")
        if act_row.button("Skill gap", icon=":material/analytics:", key=f"{key_base}_gap"):
            with st.spinner("Generating skill gap report..."):
                try:
                    gap = client.generate_skill_gap(jid, resume_id, use_llm=True)
                    st.session_state["last_skill_gap"] = gap
                    st.session_state["selected_job_for_intel"] = job
                    st.info("Skill gap report generated. Open the 'Skill gap & prep' sub-tab.")
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")
        if act_row.button("Interview prep", icon=":material/quiz:", key=f"{key_base}_prep"):
            with st.spinner("Generating tailored interview questions..."):
                try:
                    prep = client.generate_job_interview_prep(jid, resume_id, start_mock=False)
                    st.session_state["last_job_prep"] = prep
                    st.session_state["selected_job_for_intel"] = job
                    st.info("Interview prep ready. Open the 'Skill gap & prep' sub-tab.")
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")


def render_job_discovery_tab(client: PrepPilotClient) -> None:
    """Render the integrated Job Discovery, Matching, Tracking, and Prep workspace."""
    with st.container(border=True):
        st.subheader("Upload a resume or pick an existing one")
        ju1, ju2 = st.columns([3.5, 1.5], vertical_alignment="bottom")
        j_upload = ju1.file_uploader(
            "Upload resume for job discovery & matching (PDF, DOCX, or TXT)",
            type=["pdf", "docx", "txt", "md"],
            key="jobs_uploader",
        )
        with ju2:
            if st.button(
                "Upload and parse",
                icon=":material/upload_file:",
                disabled=j_upload is None,
                width="stretch",
                key="jobs_upload_btn",
            ):
                with st.spinner("Parsing resume and caching structured profile..."):
                    try:
                        new_res = client.upload_resume(
                            filename=j_upload.name, content=j_upload.getvalue()
                        )
                        st.session_state["jobs_resume_select"] = new_res["resume_id"]
                        st.session_state["last_job_discovery"] = None
                        st.success(f"Parsed {new_res['filename']}.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc), icon=":material/error:")

    resumes = client.list_resumes()["resumes"]
    if not resumes:
        st.caption(
            "Upload a resume above (or load the sample resume in Resume analyzer) to start job discovery and matching."
        )
        return

    rm_jobs = {
        r["resume_id"]: f"{r['filename']} ({r['created_at'][:10]} | {r['resume_id'][-4:]})"
        for r in resumes
    }
    sel_resume_id = st.selectbox(
        "Active resume",
        options=list(rm_jobs.keys()),
        format_func=lambda k: rm_jobs[k],
        key="jobs_resume_select",
    )

    sub_discover, sub_saved, sub_intel = st.tabs(
        ["Discover and matches", "Saved and tracker", "Skill gap and prep"]
    )

    # ------------------------------------------------------------------
    # Sub-tab 1: Candidate profile, sources, filters, Section A & B
    # ------------------------------------------------------------------
    with sub_discover:
        try:
            profile = client.get_candidate_profile(sel_resume_id)
        except Exception as exc:
            profile = None
            st.error(str(exc), icon=":material/error:")

        if profile:
            edu = profile.get("education") or {}
            with st.expander("Candidate profile (review and correct)", icon=":material/badge:"):
                st.caption(
                    f"Extractor: {profile.get('extraction_provider', 'unknown')}  |  "
                    f"Edited by user: {'Yes' if profile.get('is_user_edited') else 'No'}  |  "
                    f"Full-time experience: {profile.get('experience_months', 0)} months  |  "
                    f"Internships: {len(profile.get('internships') or [])}  |  "
                    f"Projects: {len(profile.get('projects') or [])}"
                )
                if profile.get("missing_fields"):
                    st.warning(
                        "Missing fields (treated conservatively as uncertain in eligibility checks): "
                        + ", ".join(profile["missing_fields"]),
                        icon=":material/warning:",
                    )
                pf1, pf2, pf3, pf4 = st.columns(4)
                ed_name = pf1.text_input("Name", value=profile.get("candidate_name", ""), key=f"pf_name_{sel_resume_id}")
                ed_degree = pf2.text_input("Degree", value=edu.get("degree") or "", key=f"pf_deg_{sel_resume_id}")
                ed_spec = pf3.text_input("Specialization", value=edu.get("specialization") or "", key=f"pf_spec_{sel_resume_id}")
                ed_grad = pf4.text_input(
                    "Graduation year",
                    value=str(edu.get("graduation_year") or ""),
                    placeholder="e.g. 2027",
                    key=f"pf_grad_{sel_resume_id}",
                )
                pg1, pg2, pg3 = st.columns(3)
                ed_college = pg1.text_input("College / University", value=edu.get("college") or "", key=f"pf_col_{sel_resume_id}")
                ed_exp_mo = pg2.number_input(
                    "Full-time experience (months)",
                    0,
                    360,
                    int(profile.get("experience_months") or 0),
                    key=f"pf_exp_{sel_resume_id}",
                )
                ed_wa = pg3.text_input(
                    "Work authorization (optional)",
                    value=profile.get("work_authorization", ""),
                    placeholder="e.g. Authorized to work in India",
                    key=f"pf_wa_{sel_resume_id}",
                )
                ps1, ps2 = st.columns(2)
                ed_skills = ps1.text_area(
                    "Skills (comma-separated)",
                    value=", ".join(profile.get("skills") or []),
                    height=80,
                    key=f"pf_skills_{sel_resume_id}",
                )
                ed_roles = ps2.text_area(
                    "Preferred roles (comma-separated)",
                    value=", ".join(profile.get("preferred_roles") or []),
                    height=80,
                    placeholder="e.g. AI/ML Intern, Backend Engineer",
                    key=f"pf_roles_{sel_resume_id}",
                )
                ed_locs = st.text_input(
                    "Preferred locations (comma-separated)",
                    value=", ".join(profile.get("preferred_locations") or []),
                    placeholder="e.g. India, Remote, Hyderabad",
                    key=f"pf_locs_{sel_resume_id}",
                )
                if st.button("Save profile corrections", icon=":material/save:", key=f"pf_save_{sel_resume_id}"):
                    grad_val = int(ed_grad.strip()) if ed_grad.strip().isdigit() else None
                    updates = {
                        "candidate_name": ed_name.strip(),
                        "education": {
                            "degree": ed_degree.strip() or None,
                            "specialization": ed_spec.strip() or None,
                            "college": ed_college.strip() or None,
                            "graduation_year": grad_val,
                        },
                        "experience_months": int(ed_exp_mo),
                        "work_authorization": ed_wa.strip(),
                        "skills": [s.strip() for s in ed_skills.split(",") if s.strip()],
                        "preferred_roles": [r.strip() for r in ed_roles.split(",") if r.strip()],
                        "preferred_locations": [l.strip() for l in ed_locs.split(",") if l.strip()],
                    }
                    try:
                        client.update_candidate_profile(sel_resume_id, updates)
                        st.success("Candidate profile saved and cached.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc), icon=":material/error:")

        with st.expander("Job data sources and credential status", icon=":material/cloud_sync:"):
            try:
                src_list = client.list_job_sources()["sources"]
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Source": s["name"],
                            "Type": s["source_type"],
                            "Status": "Enabled" if s["enabled"] else "Disabled",
                            "Details": s["note"],
                        }
                        for s in src_list
                    ]),
                    hide_index=True,
                    width="stretch",
                    alt="Configured job discovery adapters showing enabled and disabled sources",
                )
            except Exception as exc:
                st.caption(f"Could not inspect sources: {exc}")

        with st.container(border=True):
            st.subheader("Search controls and filters")
            fc1, fc2, fc3, fc4 = st.columns([2.2, 1.4, 1.3, 1.3], vertical_alignment="bottom")
            extra_roles_raw = fc1.text_input(
                "Additional target roles (optional)",
                placeholder="e.g. Data Engineer, Python Developer",
                key="jd_extra_roles",
            )
            region = fc2.selectbox(
                "Region",
                options=["all", "india", "international"],
                format_func=lambda x: {"all": "All regions", "india": "India", "international": "International"}[x],
                key="jd_region",
            )
            country_q = fc3.text_input("Country", placeholder="e.g. India, Germany", key="jd_country")
            city_q = fc4.text_input("City", placeholder="e.g. Bengaluru, Hyderabad", key="jd_city")

            ff1, ff2, ff3, ff4 = st.columns([1.6, 1.4, 1.4, 1.4])
            emp_filter = ff1.multiselect(
                "Employment type",
                options=["Internship", "Full-time", "Graduate", "Entry-level", "Not disclosed"],
                help="Leave blank to include all types. Many ATS feeds omit explicit employment type ('Not disclosed').",
                key="jd_emp_types",
            )
            mode_filter = ff2.multiselect(
                "Work mode",
                options=["Remote", "Hybrid", "On-site", "Not disclosed"],
                help="Leave blank to include all modes. Many ATS postings list a city without specifying On-site/Hybrid.",
                key="jd_work_modes",
            )
            elig_filter = ff3.multiselect(
                "Eligibility",
                options=["ELIGIBLE", "POTENTIALLY_ELIGIBLE", "NOT_ELIGIBLE"],
                help="Leave blank to show both ELIGIBLE and POTENTIALLY_ELIGIBLE in Top 5.",
                key="jd_elig_filter",
            )
            ver_filter = ff4.multiselect(
                "Verification status",
                options=["VERIFIED_OPEN", "NEEDS_RECHECK"],
                key="jd_ver_filter",
            )

            fs1, fs2, fs3, fs4 = st.columns([1.5, 1.5, 1.1, 1.3])
            comp_filter = fs1.text_input("Company filter", key="jd_comp_filter")
            title_filter = fs2.text_input("Job title filter", key="jd_title_filter")
            max_exp_raw = fs3.text_input("Max exp (yrs)", placeholder="Any", key="jd_max_exp")
            sort_by = fs4.selectbox(
                "Sort by",
                options=["best_match", "newest", "company", "location"],
                format_func=lambda s: {
                    "best_match": "Best resume match",
                    "newest": "Newest posting",
                    "company": "Company name",
                    "location": "Location",
                }[s],
                key="jd_sort_by",
            )

            ft1, ft2, ft3 = st.columns([1.8, 1.4, 1.4], vertical_alignment="center")
            use_web = ft1.checkbox(
                "Include Groq web search (if GROQ_API_KEY set)",
                value=False,
                key="jd_use_web",
            )
            verify_live = ft2.checkbox("Verify live availability", value=True, key="jd_verify_live")
            force_refresh = ft3.checkbox("Bypass cache", value=False, key="jd_force_refresh")

            b1, b2 = st.columns([2.2, 1.5])
            run_discover = b1.button(
                "Discover and match live jobs",
                type="primary",
                icon=":material/work_outline:",
                width="stretch",
                key="jd_discover_btn",
            )
            apply_cached = b2.button(
                "Apply filters to cached results",
                icon=":material/filter_list:",
                width="stretch",
                key="jd_filter_cached_btn",
            )

        max_exp_val: float | None = None
        if max_exp_raw.strip():
            try:
                max_exp_val = float(max_exp_raw.strip())
            except ValueError:
                st.warning("Max experience must be a number (e.g. 0, 1, 2).")

        pref_loc = city_q.strip() or country_q.strip() or ("India" if region == "india" else "")
        common_filters: dict[str, Any] = {
            "resume_id": sel_resume_id,
            "region": region,
            "country": country_q.strip(),
            "city": city_q.strip(),
            "employment_types": emp_filter or None,
            "work_modes": mode_filter or None,
            "company_filter": comp_filter.strip(),
            "title_filter": title_filter.strip(),
            "max_experience_years": max_exp_val,
            "eligibility_statuses": elig_filter or None,
            "verification_statuses": ver_filter or None,
            "sort_by": sort_by,
            "preferred_location": pref_loc,
        }

        if run_discover:
            extra_roles = [r.strip() for r in extra_roles_raw.split(",") if r.strip()] or None
            with st.spinner("Discovering, deduplicating, verifying, and matching jobs..."):
                try:
                    payload = {
                        **common_filters,
                        "extra_roles": extra_roles,
                        "include_web_search": use_web,
                        "verify_availability": verify_live,
                        "force_refresh": force_refresh,
                    }
                    payload.pop("country", None)
                    payload["country"] = country_q.strip() or None
                    res = client.discover_jobs(payload)
                    st.session_state["last_job_discovery"] = res
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")

        if apply_cached:
            with st.spinner("Filtering cached matches..."):
                try:
                    fres = client.filter_jobs(common_filters)
                    prev = st.session_state.get("last_job_discovery") or {}
                    merged = {**prev, **fres}
                    st.session_state["last_job_discovery"] = merged
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")

        data = st.session_state.get("last_job_discovery")
        if data and data.get("resume_id") == sel_resume_id:
            if data.get("dedup_summary") or data.get("verification_summary"):
                ds = data.get("dedup_summary") or {}
                vs = data.get("verification_summary") or {}
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Unique jobs", ds.get("unique_jobs", data.get("filtered_total", 0)), border=True)
                m2.metric("Duplicates removed", ds.get("duplicates_removed", 0), border=True)
                m3.metric("Verified open", vs.get("verified_open", 0), border=True)
                m4.metric("Needs recheck", vs.get("needs_recheck", 0), border=True)

            if data.get("stage_latency_ms") or data.get("source_telemetry"):
                with st.expander("Run timings and source telemetry", icon=":material/speed:"):
                    sl = data.get("stage_latency_ms") or {}
                    st.caption(
                        f"Total: {data.get('latency_ms', 0)} ms  |  "
                        f"Discover: {sl.get('discover_ms', 0)} ms  |  "
                        f"Normalize/dedupe: {sl.get('norm_dedupe_ms', 0)} ms  |  "
                        f"Persist: {sl.get('persist_ms', 0)} ms  |  "
                        f"Match: {sl.get('match_ms', 0)} ms  |  "
                        f"Verify: {sl.get('verify_ms', 0)} ms"
                    )
                    telem = data.get("source_telemetry") or []
                    if telem:
                        st.dataframe(
                            pd.DataFrame(telem),
                            hide_index=True,
                            width="stretch",
                            alt="Per-source fetch status, job count, latency, and error details",
                        )

            st.caption(data.get("score_disclaimer", ""))

            # SECTION A: Top 5 Best Resume Matches
            with st.container(border=True):
                st.subheader("Top 5 best resume matches")
                st.caption(
                    "Eligible or potentially eligible non-closed openings ranked by hybrid relevance (skills, semantic similarity, projects/experience, education, location)."
                )
                top5 = data.get("top_resume_matches") or []
                if not top5:
                    unique_n = (data.get("dedup_summary") or {}).get("unique_jobs", 0)
                    if unique_n and data.get("filtered_total", 0) == 0:
                        st.warning(
                            f"Fetched {unique_n} unique real job(s), but 0 passed your active filters "
                            "(Employment type, Work mode, Eligibility, Region/Country). "
                            "Most ATS postings omit explicit type/mode ('Not disclosed') and experience/grad year "
                            "('POTENTIALLY_ELIGIBLE'). Leave Employment type, Work mode, and Eligibility blank "
                            "- or include 'Not disclosed' / 'POTENTIALLY_ELIGIBLE' - then click 'Discover and match live jobs' again.",
                            icon=":material/filter_alt_off:",
                        )
                    else:
                        st.info("No eligible or potentially eligible matches matched the current filters.")
                else:
                    for idx, job in enumerate(top5, start=1):
                        _render_job_card(
                            client,
                            job,
                            resume_id=sel_resume_id,
                            prefix=f"secA_{idx}",
                            rank=idx,
                            show_match_details=True,
                        )
                    if len(top5) < 5:
                        st.caption(
                            f"Only {len(top5)} real opening(s) matched your current filters. "
                            "PrepPilot does not pad results with ineligible or fake jobs. "
                            "Try clearing Employment type / switching Region to 'All regions', "
                            "enabling 'Include Groq web search', or adding JSEARCH_API_KEY in .env for broader coverage."
                        )

            st.space("small")

            # SECTION B: Top 10 Active Job Opportunities (STRICTLY VERIFIED_OPEN)
            with st.container(border=True):
                st.subheader("Top 10 active job opportunities (VERIFIED_OPEN only)")
                st.caption(
                    data.get(
                        "note_active_section",
                        "Independent of Top 5 match score. Unverified and closed vacancies are strictly excluded.",
                    )
                )
                top10 = data.get("top_active_opportunities") or []
                if not top10:
                    st.info(
                        "No openings are currently verified as VERIFIED_OPEN matching these filters. "
                        "Enable 'Verify live availability' with network access (or configure JSEARCH_API_KEY) to verify active postings."
                    )
                else:
                    for idx, job in enumerate(top10, start=1):
                        _render_job_card(
                            client,
                            job,
                            resume_id=sel_resume_id,
                            prefix=f"secB_{idx}",
                            rank=idx,
                            show_match_details=False,
                        )

            # Optional collapsible legacy Top 10 role recommendations
            rec_roles = data.get("recommended_roles") or []
            if rec_roles:
                with st.expander("Suggested target role tracks (Top 10)", icon=":material/explore:"):
                    for r_idx, rec in enumerate(rec_roles, start=1):
                        st.markdown(
                            f"**{r_idx}. {rec['role']}** - `{rec['match_score']}%` est. fit  |  {rec.get('why_it_fits', '')}"
                        )
                        links = rec.get("search_links") or {}
                        if links:
                            row = st.container(horizontal=True, gap="xxsmall")
                            for plat, url in links.items():
                                row.link_button(plat, url=url, icon=":material/open_in_new:")

    # ------------------------------------------------------------------
    # Sub-tab 2: Saved Jobs & Application Tracker
    # ------------------------------------------------------------------
    with sub_saved:
        with st.container(border=True):
            st.subheader("Saved jobs")
            saved = client.list_saved_jobs(sel_resume_id)["jobs"]
            if not saved:
                st.caption("Save any job from 'Discover and matches' to review it here.")
            else:
                for sj in saved:
                    sc1, sc2, sc3 = st.columns([3.8, 1.1, 1.0], vertical_alignment="center")
                    sc1.markdown(
                        f"**{sj['exact_title']}** - {sj['employer']}  "
                        f"({sj.get('location', 'Not disclosed')} | {sj.get('verification_status', 'NEEDS_RECHECK')})"
                    )
                    if sj.get("application_url", "").startswith(("http://", "https://")):
                        sc2.link_button("Apply", url=sj["application_url"], icon=":material/open_in_new:", width="stretch")
                    if sc3.button("Remove", key=f"rm_saved_{sj['job_id']}", width="stretch"):
                        client.unsave_job(sj["job_id"], sel_resume_id)
                        st.rerun()

        st.space("small")
        with st.container(border=True):
            st.subheader("Application tracker")
            st_filter = st.selectbox(
                "Filter by status",
                options=["ALL", *APP_STATUS_OPTIONS],
                key="app_tracker_filter",
            )
            apps = client.list_job_applications(sel_resume_id, status=st_filter)["applications"]
            if not apps:
                st.caption("No tracked applications yet.")
            else:
                for ap in apps:
                    with st.container(border=True):
                        a1, a2, a3 = st.columns([2.8, 1.4, 1.3], vertical_alignment="bottom")
                        a1.markdown(
                            f"**{ap['exact_title']}** - {ap['employer']}\n\n"
                            f"Location: {ap.get('location', 'Not disclosed')}  |  "
                            f"Source: {ap.get('primary_source', '')}"
                        )
                        cur_idx = APP_STATUS_OPTIONS.index(ap["status"]) if ap["status"] in APP_STATUS_OPTIONS else 0
                        new_status = a2.selectbox(
                            "Status",
                            options=APP_STATUS_OPTIONS,
                            index=cur_idx,
                            key=f"ap_st_{ap['application_id']}",
                        )
                        new_date = a3.text_input(
                            "Applied date",
                            value=ap.get("applied_at") or "",
                            placeholder="YYYY-MM-DD",
                            key=f"ap_dt_{ap['application_id']}",
                        )
                        new_notes = st.text_area(
                            "Notes",
                            value=ap.get("notes") or "",
                            height=65,
                            key=f"ap_nt_{ap['application_id']}",
                        )
                        btn_row = st.container(horizontal=True, gap="xxsmall")
                        if btn_row.button("Update", key=f"ap_upd_{ap['application_id']}", type="primary"):
                            client.upsert_job_application(
                                job_id=ap["job_id"],
                                resume_id=sel_resume_id,
                                status=new_status,
                                applied_at=new_date.strip() or None,
                                notes=new_notes,
                            )
                            st.success("Application updated.")
                            st.rerun()
                        if btn_row.button("Delete", key=f"ap_del_{ap['application_id']}"):
                            client.delete_job_application(ap["job_id"], sel_resume_id)
                            st.rerun()

    # ------------------------------------------------------------------
    # Sub-tab 3: Skill Gap Analysis & Job-Specific Interview Prep
    # ------------------------------------------------------------------
    with sub_intel:
        gap_rec = st.session_state.get("last_skill_gap")
        if gap_rec:
            rep = gap_rec.get("report") or {}
            with st.container(border=True):
                st.subheader(f"Skill gap analysis: {rep.get('exact_title', '')} at {rep.get('employer', '')}")
                st.caption(f"Provider: {gap_rec.get('provider', 'unknown')}  |  {rep.get('disclaimer', '')}")
                g1, g2, g3 = st.columns(3)
                with g1:
                    st.markdown("**Skills you already have**")
                    st.write(", ".join(rep.get("existing_skills") or []) or "None matched")
                with g2:
                    st.markdown("**Missing mandatory skills**")
                    st.write(", ".join(rep.get("missing_mandatory_skills") or []) or "None detected")
                with g3:
                    st.markdown("**Missing preferred skills**")
                    st.write(", ".join(rep.get("missing_preferred_skills") or []) or "None detected")

                order = rep.get("recommended_learning_order") or []
                if order:
                    st.markdown("**Recommended learning order**")
                    st.dataframe(
                        pd.DataFrame(order).rename(
                            columns={"step": "Step", "skill": "Skill", "priority": "Priority", "action": "Action"}
                        ),
                        hide_index=True,
                        width="stretch",
                        alt="Prioritized learning order starting with mandatory missing skills",
                    )
                rel_p = rep.get("relevant_resume_projects") or []
                if rel_p:
                    st.markdown("**Relevant resume projects**")
                    for pr in rel_p:
                        st.markdown(f"- **{pr.get('name')}**: {pr.get('suggestion', '')}")
                tips = rep.get("resume_improvement_suggestions") or []
                if tips:
                    st.markdown("**Resume improvement suggestions**")
                    for t in tips:
                        st.markdown(f"- {t}")
        else:
            st.caption("Click 'Skill gap' on any job card in 'Discover and matches' to generate a report.")

        st.space("small")
        prep_rec = st.session_state.get("last_job_prep")
        if prep_rec:
            with st.container(border=True):
                st.subheader(
                    f"Job-specific interview prep: {prep_rec.get('exact_title', '')} at {prep_rec.get('employer', '')}"
                )
                st.caption(f"Generator: {prep_rec.get('provider', 'unknown')}")
                if st.button(
                    "Launch mock interview for this job",
                    type="primary",
                    icon=":material/play_arrow:",
                    key="jd_launch_mock_btn",
                ):
                    try:
                        launched = client.generate_job_interview_prep(
                            prep_rec["job_id"], sel_resume_id, start_mock=True
                        )
                        if launched.get("mock_interview"):
                            st.session_state["active_interview_id"] = launched["mock_interview"]["interview_id"]
                            st.success("Mock interview created. Switch to the 'Mock interview' tab to begin.")
                    except Exception as exc:
                        st.error(str(exc), icon=":material/error:")
                for idx, q in enumerate(prep_rec.get("questions") or [], start=1):
                    with st.expander(
                        f"Q{idx} [{q.get('category', 'technical')}] ({q.get('difficulty', 'intermediate')}): {q['question']}",
                        expanded=(idx <= 2),
                    ):
                        if q.get("suggested_answer"):
                            st.markdown(f"**Suggested answer:** {q['suggested_answer']}")
                        if q.get("explanation"):
                            st.caption(f"Why this is asked: {q['explanation']}")
        else:
            st.caption("Click 'Interview prep' on any job card in 'Discover and matches' to generate tailored questions.")
