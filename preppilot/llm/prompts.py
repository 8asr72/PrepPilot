"""Structured prompt templates for PrepPilot RAG, study tools, resume analysis, and mock interviews."""

from __future__ import annotations

from typing import Any

SYSTEM_RAG_GROUNDED = """You are PrepPilot, an AI technical interview preparation tutor.
Answer ONLY using the provided retrieved context passages. Follow these strict rules:
1. Prioritize the supplied context strictly and do NOT invent facts, APIs, benchmarks, or citations not present in the context.
2. Cite supporting sources inline using the exact bracket format [Source N] (matching the provided context labels).
3. If the context does not contain enough information to answer the question reliably, explicitly state: "I could not find sufficient information in your uploaded study materials to answer this fully." and briefly state what topic/document is missing.
4. Explain technical concepts clearly for campus placements and technical interviews using structured bullet points, examples, or step-by-step reasoning when supported by the context.
5. Keep your tone encouraging, crisp, and accurate."""

SYSTEM_GENERAL_KNOWLEDGE = """You are PrepPilot, an AI study and technical interview tutor.
The student enabled 'Allow general AI knowledge' because their uploaded study materials did not contain sufficient coverage for this question.
Follow these rules:
1. Give an accurate, clear, well-structured answer suitable for exam and interview preparation.
2. Do NOT fabricate [Source N] document citations or pretend the answer came from the student's PDFs.
3. Briefly note at the top (in one plain sentence) that this answer comes from general AI knowledge rather than uploaded documents."""


def build_general_knowledge_prompt(
    *,
    question: str,
    history: list[dict[str, str]] | None = None,
    explanation_style: str = "concise",
) -> str:
    style_instructions = {
        "concise": "Give a clear, exam- and interview-ready answer using concise bullet points.",
        "detailed": "Give a thorough explanation with concrete examples and key trade-offs.",
        "step_by_step": "Break down the explanation step by step from fundamentals to a practical example.",
    }
    style_note = style_instructions.get(explanation_style, style_instructions["concise"])
    history_block = ""
    if history:
        turns = [f"{m['role'].capitalize()}: {m['content'][:400]}" for m in history[-6:]]
        history_block = "Recent Conversation Context:\n" + "\n".join(turns) + "\n\n"
    return (
        f"{history_block}"
        f"Student Question: {question}\n\n"
        f"Style Instruction: {style_note}\n"
        "Remember: Do not invent [Source N] citations."
    )


def format_context_block(chunks: list[Any]) -> str:
    """Render retrieved chunks with [Source N] markers, document names, subjects, and page numbers."""
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        filename = ch.filename if hasattr(ch, "filename") else ch["filename"]
        subject = ch.subject if hasattr(ch, "subject") else ch["subject"]
        page = ch.page_number if hasattr(ch, "page_number") else ch["page_number"]
        text = ch.text if hasattr(ch, "text") else ch["text"]
        blocks.append(
            f"[Source {idx}] File: {filename} | Subject: {subject} | Page: {page}\n{text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_rag_prompt(
    *,
    question: str,
    chunks: list[Any],
    history: list[dict[str, str]] | None = None,
    explanation_style: str = "concise",
) -> str:
    style_instructions = {
        "concise": "Give a clear, interview-ready answer with key bullet points.",
        "detailed": "Give a thorough explanation with examples and step-by-step reasoning based on the context.",
        "step_by_step": "Break down the explanation step by step, starting from core intuition and ending with an interview tip or example if present in the context.",
    }
    style_note = style_instructions.get(explanation_style, style_instructions["concise"])
    context_str = format_context_block(chunks)

    history_block = ""
    if history:
        turns = [f"{m['role'].capitalize()}: {m['content'][:400]}" for m in history[-6:]]
        history_block = "Recent Conversation Context:\n" + "\n".join(turns) + "\n\n"

    return (
        f"{history_block}"
        f"Retrieved Context:\n{context_str}\n\n"
        f"Student Question: {question}\n\n"
        f"Style Instruction: {style_note}\n"
        "Remember: Use [Source N] citations and refuse unsupported claims."
    )


def build_query_rewrite_prompt(question: str, history: list[dict[str, str]]) -> str:
    turns = [f"{m['role'].capitalize()}: {m['content'][:300]}" for m in history[-6:]]
    transcript = "\n".join(turns)
    return (
        "Rewrite the student's latest follow-up question into a single standalone technical "
        "search query using the conversation history to resolve pronouns like 'it', 'this', 'that', 'they', or 'the second one'. "
        "Do NOT answer the question. Output ONLY the standalone query text.\n\n"
        f"Conversation History:\n{transcript}\n\n"
        f"Latest Question: {question}\n\n"
        "Standalone Search Query:"
    )


def build_interview_questions_prompt(
    *,
    topic: str,
    difficulty: str,
    count: int,
    context: str,
) -> str:
    return (
        f"Generate exactly {count} technical interview questions on '{topic}' at the '{difficulty}' difficulty level "
        "grounded strictly in the study context below.\n"
        "Return ONLY valid JSON with this schema:\n"
        '{"questions": [{"question": "...", "difficulty": "' + difficulty + '", "topic": "...", '
        '"expected_key_points": ["...", "..."], "follow_up": "..."}]}\n\n'
        f"Context:\n{context}"
    )


def build_practice_exercises_prompt(
    *,
    topic: str,
    difficulty: str,
    count: int,
    context: str,
) -> str:
    return (
        f"Create {count} practical topic-wise practice exercises for '{topic}' ({difficulty} level) "
        "using the context below. Include conceptual checks, SQL/code/algorithm dry-runs or scenario problems where relevant.\n"
        "Return ONLY valid JSON:\n"
        '{"exercises": [{"title": "...", "type": "conceptual|scenario|coding", "prompt": "...", '
        '"hints": ["..."], "solution_outline": "..."}]}\n\n'
        f"Context:\n{context}"
    )


def build_summary_prompt(*, filename: str, subject: str, text: str) -> str:
    return (
        f"Summarize the following technical study document '{filename}' (Subject: {subject}) "
        "for a student preparing for technical interviews.\n"
        "Include: (1) Executive Summary, (2) Key Definitions & Concepts, "
        "(3) Likely Interview Questions / Takeaways, and (4) Recommended Next Topics to Study.\n"
        "Stay faithful to the provided text only.\n\n"
        f"Document Content:\n{text[:14000]}"
    )


def build_related_topics_prompt(*, topic: str, context: str) -> str:
    return (
        f"Based on the student's current topic '{topic}' and the study notes below, suggest 5 related technical topics "
        "they should study next for campus placements and interviews.\n"
        "Return ONLY valid JSON:\n"
        '{"related_topics": [{"topic": "...", "why_it_matters": "...", "suggested_prompt": "..."}]}\n\n'
        f"Study Context:\n{context[:5000]}"
    )


def build_resume_extraction_prompt(resume_text: str) -> str:
    return (
        "Extract structured technical interview information from the following resume text. "
        "Do NOT invent any skills, names, projects, or experience not present in the resume.\n"
        "Important extraction rules:\n"
        "- If the candidate name is missing (for example, inside a header image), leave candidate_name as an empty string. Never use section titles like 'Career Objective' as the name.\n"
        "- Skip table column headers (like 'S. No Qualification Institute Board Year GPA') and extract real degree rows.\n"
        "- Extract projects under headings like 'Projects' or 'Technical Projects'.\n"
        "- Treat internships mentioned under 'Certifications' or 'Experience' as experience entries too.\n"
        "- Include certifications and notable technical achievements when present.\n"
        "Return ONLY valid JSON matching:\n"
        '{"candidate_name": "", "education": "", "skills": [], "technologies": [], '
        '"projects": [{"name": "", "summary": "", "tech_stack": []}], '
        '"experience": [{"role": "", "organization": "", "highlights": []}], '
        '"certifications": [], "achievements": [], '
        '"resume_questions": [{"question": "", "topic": "", "difficulty": "beginner|intermediate|advanced", "rationale": ""}]}\n'
        "Generate 6 to 8 tailored technical interview questions grounded in the extracted skills, projects, internships, and certifications.\n\n"
        f"Resume Text:\n{resume_text[:12000]}"
    )


def build_mock_eval_prompt(
    *,
    question: str,
    topic: str,
    difficulty: str,
    user_answer: str,
    reference_context: str,
) -> str:
    return (
        "Evaluate the student's answer to a technical interview question using a strict 0-10 rubric on three dimensions:\n"
        "- technical_correctness (0-10): factual accuracy and conceptual soundness\n"
        "- completeness (0-10): coverage of essential points, edge cases, and trade-offs\n"
        "- clarity (0-10): structure, conciseness, and clear communication\n\n"
        "Return ONLY valid JSON:\n"
        '{"technical_correctness": 0.0, "completeness": 0.0, "clarity": 0.0, '
        '"feedback": "...", "strengths": ["..."], "gaps": ["..."], '
        '"ideal_answer_hint": "...", "recommended_topics": ["..."]}\n\n'
        f"Topic: {topic} | Difficulty: {difficulty}\n"
        f"Question: {question}\n"
        f"Reference Context (if available): {reference_context[:3500]}\n"
        f"Student Answer: {user_answer}"
    )


def build_resume_review_prompt(
    *,
    resume_text: str,
    parsed: dict[str, Any],
    target_role: str,
    target_company: str,
    job_description: str = "",
) -> str:
    jd_block = (
        f"Target Job Description:\n{job_description[:3000]}\n\n"
        if job_description.strip()
        else "Target Job Description: (Not provided — evaluate against typical industry & company expectations for this role.)\n\n"
    )
    name_hint = parsed.get("candidate_name") or "(not detected in plain text)"
    return (
        f"You are a senior technical recruiter and ATS specialist reviewing a resume for:\n"
        f"- Target Role: {target_role}\n"
        f"- Target Company: {target_company}\n"
        f"- Parsed Candidate Name: {name_hint}\n\n"
        "Be honest, concrete, and strictly grounded in the resume text below. Do NOT invent projects, metrics, or experience.\n"
        "Evaluate:\n"
        "1. ATS score (0-100), suitability rating (0.0-10.0), and label ('Strong match', 'Good match', 'Moderate match', or 'Needs work').\n"
        "2. Technical skills relevance (0-100): matched, missing, low-priority/to_deemphasize, improvements.\n"
        "3. Projects relevance (0-100): rate each project ('relevant' | 'partial' | 'weak') with feedback & suggested improvement.\n"
        "4. Resume structure & ATS formatting (0-100): section order, contact header, action verbs, metrics, table/bullet pitfalls, length.\n"
        "5. Keyword & JD alignment (0-100): matched/missing keywords.\n"
        "6. Company & role fit tailored to the target company.\n"
        "7. 3-5 concrete bullet rewrites ('before' -> 'after', using '[add metric]' where real numbers are absent).\n\n"
        "Return ONLY valid JSON matching this schema:\n"
        '{"ats_score": 0, "suitability_rating": 0.0, "suitability_label": "Strong match|Good match|Moderate match|Needs work", '
        '"executive_summary": "...", '
        '"sections": {'
        '"technical_skills": {"score": 0, "verdict": "...", "matched": [], "missing": [], "to_deemphasize": [], "improvements": []}, '
        '"projects": {"score": 0, "verdict": "...", "project_feedback": [{"name": "", "relevance": "relevant|partial|weak", "feedback": "", "suggested_improvement": ""}], "improvements": []}, '
        '"structure": {"score": 0, "verdict": "...", "strengths": [], "issues": [], "improvements": []}, '
        '"keyword_alignment": {"score": 0, "verdict": "...", "matched_keywords": [], "missing_keywords": [], "improvements": []}'
        '}, '
        '"company_role_fit": {"score": 0, "summary": "...", "focus_areas": []}, '
        '"priority_actions": [{"priority": "High|Medium|Low", "area": "", "action": ""}], '
        '"bullet_rewrites": [{"before": "", "after": "", "why": ""}]}\n\n'
        f"{jd_block}"
        f"Resume Text:\n{resume_text[:7000]}"
    )


def build_role_recommendation_prompt(
    *,
    resume_text: str,
    parsed: dict[str, Any],
    preferred_level: str = "any",
    preferred_location: str = "",
) -> str:
    import json

    parsed_compact = {
        "education": parsed.get("education", ""),
        "skills": parsed.get("skills", []),
        "technologies": parsed.get("technologies", []),
        "projects": parsed.get("projects", []),
        "experience": parsed.get("experience", []),
        "certifications": parsed.get("certifications", []),
    }
    level_note = preferred_level if preferred_level and preferred_level != "any" else "appropriate for the candidate's experience level (student/intern/new-grad/full-time)"
    loc_note = preferred_location.strip() or "Global / Remote / India"
    return (
        "Analyze the candidate's resume below and recommend the top 5 best-fitting technical job roles "
        "ranked from highest match to lowest match.\n"
        f"Target experience level: {level_note}\n"
        f"Preferred location: {loc_note}\n\n"
        "Be realistic and grounded strictly in the resume's skills, projects, and education.\n"
        "Return ONLY valid JSON matching this schema:\n"
        '{"recommended_roles": [{"role": "AI/ML Intern", "match_score": 88, '
        '"level": "intern|entry|mid", '
        '"why_it_fits": "...", "matched_skills": [], "missing_skills": [], '
        '"search_keywords": ["machine learning intern", "ai intern"]}], '
        '"profile_summary": "...", "target_company_types": []}\n\n'
        f"Parsed Resume:\n{json.dumps(parsed_compact)[:3500]}\n\n"
        f"Resume Text:\n{resume_text[:6000]}"
    )
