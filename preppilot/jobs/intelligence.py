"""Phases 10 & 11: Skill Gap Analysis & Job-Specific Interview Preparation."""

from __future__ import annotations

import logging
from typing import Any

from preppilot.db.sqlite_store import SQLiteStore
from preppilot.jobs.models import CandidateProfile
from preppilot.llm.groq_client import GroqLLMClient

logger = logging.getLogger(__name__)


def _prioritize_learning_order(
    missing_mandatory: list[str], missing_preferred: list[str]
) -> list[dict[str, Any]]:
    ordered: list[dict[str, Any]] = []
    step = 1
    for sk in missing_mandatory:
        ordered.append({
            "step": step,
            "skill": sk,
            "priority": "Mandatory",
            "action": f"Learn core {sk} fundamentals, then build or extend a small feature demonstrating it.",
        })
        step += 1
    for sk in missing_preferred:
        ordered.append({
            "step": step,
            "skill": sk,
            "priority": "Preferred",
            "action": f"Review {sk} concepts and note how it complements your existing stack.",
        })
        step += 1
    return ordered[:12]


class SkillGapAnalyzer:
    """Produces prioritized, honest skill-gap reports grounded in resume & JD."""

    def __init__(self, store: SQLiteStore, llm: GroqLLMClient) -> None:
        self.store = store
        self.llm = llm

    def analyze(
        self,
        *,
        profile: CandidateProfile,
        job: dict[str, Any],
        use_llm: bool = True,
    ) -> dict[str, Any]:
        req_skills = list(job.get("required_skills") or [])
        pref_skills = list(job.get("preferred_skills") or [])
        cand_low = {s.lower() for s in profile.skills}

        existing = [s for s in dict.fromkeys([*req_skills, *pref_skills]) if s.lower() in cand_low]
        missing_mandatory = [s for s in req_skills if s.lower() not in cand_low]
        missing_preferred = [s for s in pref_skills if s.lower() not in cand_low]
        learning_order = _prioritize_learning_order(missing_mandatory, missing_preferred)

        rel_projects = []
        jd_low = f"{job.get('exact_title', '')} {job.get('description', '')}".lower()
        for p in profile.projects:
            stack = p.get("tech_stack") or []
            overlap = [s for s in stack if s.lower() in jd_low]
            if overlap or any(w in str(p.get("summary") or "").lower() for w in jd_low.split()[:4] if len(w) >= 4):
                rel_projects.append({
                    "name": p.get("name", "Project"),
                    "overlapping_skills": overlap,
                    "suggestion": "Highlight measurable impact (latency, accuracy, users, or scale) and exact tools used.",
                })

        resume_suggestions: list[str] = []
        if missing_mandatory:
            resume_suggestions.append(
                f"Do not add {', '.join(missing_mandatory[:3])} unless you genuinely build hands-on evidence; "
                "prioritize learning them or completing one focused mini-project."
            )
        if existing:
            resume_suggestions.append(
                f"Make {', '.join(existing[:4])} more prominent with concrete outcomes in your project bullets."
            )
        if not rel_projects:
            resume_suggestions.append(
                f"Build one concise, well-documented project targeting {job.get('exact_title', 'this role')}."
            )
        resume_suggestions.append(
            "Review role-relevant CS/system fundamentals before applying (learning skills improves fit but does not guarantee selection)."
        )

        report: dict[str, Any] = {
            "job_id": job["job_id"],
            "employer": job.get("employer", ""),
            "exact_title": job.get("exact_title", ""),
            "existing_skills": existing,
            "missing_mandatory_skills": missing_mandatory,
            "missing_preferred_skills": missing_preferred,
            "recommended_learning_order": learning_order,
            "relevant_resume_projects": rel_projects[:5],
            "resume_improvement_suggestions": resume_suggestions,
            "disclaimer": "Closing skill gaps strengthens resume alignment and readiness, but does not guarantee shortlisting or selection.",
        }
        provider = "deterministic_gap_analyzer"

        if use_llm and self.llm.is_configured:
            try:
                prompt = (
                    f"Given candidate skills {existing[:20]}, projects {[p.get('name') for p in profile.projects[:5]]}, "
                    f"missing mandatory skills {missing_mandatory[:8]}, and missing preferred skills {missing_preferred[:6]} "
                    f"for '{job.get('exact_title')}' at '{job.get('employer')}', suggest 4 specific, honest, practical "
                    "resume improvement or mini-project recommendations.\n"
                    'Return ONLY valid JSON: {"resume_improvement_suggestions": ["..."]}\n'
                    "Never claim learning a skill guarantees selection."
                )
                parsed, resp = self.llm.generate_json(prompt=prompt, max_tokens=600)
                if parsed and isinstance(parsed.get("resume_improvement_suggestions"), list):
                    llm_tips = [str(x).strip() for x in parsed["resume_improvement_suggestions"] if str(x).strip()]
                    if llm_tips:
                        report["resume_improvement_suggestions"] = llm_tips[:6]
                        provider = resp.provider
            except Exception as exc:
                logger.warning("Groq skill gap enrichment failed; keeping deterministic report: %s", exc)

        stored = self.store.upsert_skill_gap_report(
            resume_id=profile.resume_id,
            job_id=job["job_id"],
            report=report,
            provider=provider,
        )
        return stored


class JobInterviewPrep:
    """Generates job- and resume-specific interview questions across 7 categories."""

    def __init__(self, llm: GroqLLMClient) -> None:
        self.llm = llm

    def generate(
        self,
        *,
        profile: CandidateProfile,
        job: dict[str, Any],
    ) -> dict[str, Any]:
        req_skills = list(job.get("required_skills") or [])
        title = str(job.get("exact_title") or "the role")
        employer = str(job.get("employer") or "the employer")
        desc = str(job.get("description") or "")[:3500]
        projects = profile.projects[:3]

        if self.llm.is_configured:
            try:
                proj_summary = "; ".join(
                    f"{p.get('name')}: {p.get('summary', '')[:160]}" for p in projects
                ) or "None listed"
                prompt = (
                    f"Generate tailored interview preparation for '{title}' at '{employer}'.\n"
                    f"Job Description excerpt:\n{desc}\n\n"
                    f"Required Skills: {', '.join(req_skills[:12]) or 'See JD'}\n"
                    f"Candidate Skills: {', '.join(profile.skills[:20])}\n"
                    f"Candidate Projects: {proj_summary}\n\n"
                    "Return ONLY valid JSON with strictly job- and resume-grounded questions across all 7 categories:\n"
                    '{"questions": [{"category": "technical|required_skill|job_description|project|hr|scenario|role_fundamentals", '
                    '"question": "...", "topic": "...", "difficulty": "beginner|intermediate|advanced", '
                    '"suggested_answer": "...", "explanation": "..."}]}\n'
                    "Generate 8 to 10 high-value questions total. Avoid generic filler."
                )
                parsed, resp = self.llm.generate_json(prompt=prompt, max_tokens=2400)
                if parsed and isinstance(parsed.get("questions"), list) and parsed["questions"]:
                    qs = [q for q in parsed["questions"] if isinstance(q, dict) and q.get("question")]
                    if qs:
                        return {
                            "job_id": job["job_id"],
                            "employer": employer,
                            "exact_title": title,
                            "provider": resp.provider,
                            "questions": qs[:12],
                        }
            except Exception as exc:
                logger.warning("Groq job interview prep failed; using tailored fallback: %s", exc)

        # Deterministic tailored fallback grounded in actual JD skills & candidate projects
        questions: list[dict[str, Any]] = []
        primary_skill = req_skills[0] if req_skills else (profile.skills[0] if profile.skills else "core programming")
        secondary_skill = req_skills[1] if len(req_skills) > 1 else "debugging"

        questions.append({
            "category": "technical",
            "question": f"For the {title} role at {employer}, how would you design a clean, testable component using {primary_skill}?",
            "topic": primary_skill,
            "difficulty": "intermediate",
            "suggested_answer": f"Clarify inputs/outputs, isolate business logic, handle edge cases explicitly, and add unit tests around {primary_skill} boundaries.",
            "explanation": "Tests practical architecture aligned with the posting's primary requirement.",
        })
        for sk in req_skills[:2]:
            questions.append({
                "category": "required_skill",
                "question": f"The job description lists {sk}. Explain an important internal concept, trade-off, or pitfall of {sk} you have handled.",
                "topic": sk,
                "difficulty": "intermediate",
                "suggested_answer": f"Define how {sk} works under the hood, cite a common failure mode, and describe how you mitigated or tested it.",
                "explanation": f"Directly evaluates a required skill stated for {title}.",
            })
        jd_excerpt = " ".join(desc.split()[:28])
        questions.append({
            "category": "job_description",
            "question": f"Based on {employer}'s focus ({jd_excerpt or title}), which problem in this role interests you most and how would you approach your first 30 days?",
            "topic": "JD Alignment",
            "difficulty": "beginner",
            "suggested_answer": "Connect one concrete strength from your background to a stated responsibility, outline discovery/onboarding steps, and propose measurable early goals.",
            "explanation": "Checks whether you actually read and understood the role responsibilities.",
        })
        for p in projects[:2]:
            questions.append({
                "category": "project",
                "question": f"Walk through '{p.get('name', 'your project')}' and explain how the decisions you made there translate to {title} at {employer}.",
                "topic": f"Project: {p.get('name', 'Project')}",
                "difficulty": "intermediate",
                "suggested_answer": "Cover architecture, bottleneck, trade-off, validation metric, and how you would adapt it to the target role's scale.",
                "explanation": "Links concrete resume evidence directly to the employer's needs.",
            })
        questions.append({
            "category": "scenario",
            "question": f"Suppose a production task involving {primary_skill} and {secondary_skill} fails right before a deadline at {employer}. Walk through how you diagnose and resolve it.",
            "topic": "Debugging & Ownership",
            "difficulty": "advanced",
            "suggested_answer": "Reproduce reliably, inspect logs/metrics, isolate root cause, apply a minimal safe fix, add a regression test, and communicate clearly.",
            "explanation": "Tests structured troubleshooting under realistic team constraints.",
        })
        questions.append({
            "category": "role_fundamentals",
            "question": f"What core computer science or domain fundamentals matter most for succeeding as a {title}?",
            "topic": "Fundamentals",
            "difficulty": "beginner",
            "suggested_answer": "Highlight data structures/complexity, reliable API or data handling, testing discipline, and readable modular design tailored to the role.",
            "explanation": "Ensures strong baseline coverage beyond tool names.",
        })
        questions.append({
            "category": "hr",
            "question": f"Why are you interested in {employer}'s {title} opening, and how does it fit your growth plan?",
            "topic": "Motivation & Fit",
            "difficulty": "beginner",
            "suggested_answer": "Reference specific work described in the posting, tie it to your demonstrated projects, and describe what you aim to contribute.",
            "explanation": "Assesses role motivation and communication clarity.",
        })
        return {
            "job_id": job["job_id"],
            "employer": employer,
            "exact_title": title,
            "provider": "offline_tailored",
            "questions": questions,
        }
