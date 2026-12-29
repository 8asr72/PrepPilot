"""Clean, structured Streamlit frontend for PrepPilot."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.api_client import PrepPilotClient  # noqa: E402
from frontend.search_bar import read_component_field, study_search_bar  # noqa: E402

st.set_page_config(
    page_title="PrepPilot - Technical interview preparation",
    page_icon=":material/rocket_launch:",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_API_URL = os.getenv("PREPPILOT_API_URL", "http://127.0.0.1:8000")
DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]
RETRIEVAL_MODE_LABELS = {
    "hybrid_rrf_rerank": "Hybrid + reranker (FAISS, BM25, RRF, Cross-Encoder)",
    "hybrid_rrf": "Hybrid (FAISS, BM25, RRF)",
    "vector_only": "Vector only (FAISS cosine)",
    "bm25_only": "Keyword only (BM25)",
}
SHORT_MODE_LABELS = {
    "hybrid_rrf_rerank": "Hybrid + rerank",
    "hybrid_rrf": "Hybrid RRF",
    "vector_only": "Vector only",
    "bm25_only": "BM25 only",
}
DIFFICULTY_LEVELS = ["beginner", "intermediate", "advanced"]
EXPLANATION_STYLES = {
    "concise": "Concise",
    "detailed": "Detailed",
    "step_by_step": "Step by step",
}


def init_state() -> None:
    st.session_state.setdefault("api_url", DEFAULT_API_URL)
    st.session_state.setdefault("active_session_id", None)
    st.session_state.setdefault("active_interview_id", None)
    st.session_state.setdefault("groq_models", list(DEFAULT_GROQ_MODELS))
    st.session_state.setdefault("last_summary", None)
    st.session_state.setdefault("last_chunks_doc_id", None)
    st.session_state.setdefault("chat_clear_seq", 0)
    st.session_state.setdefault("chat_needs_app_rerun", False)
    st.session_state.setdefault("pending_chat_prompt", None)
    st.session_state.setdefault("last_ingest_feedback", None)
    st.session_state.setdefault("last_job_matches", None)
    st.session_state.setdefault("last_resume_review", None)


def _handle_study_chat_submit() -> None:
    submitted = read_component_field(
        st.session_state.get("study_search_bar"), "submitted"
    )
    text = str(submitted or "").strip()
    if text:
        st.session_state["pending_chat_prompt"] = text
        st.session_state["chat_clear_seq"] = st.session_state.get("chat_clear_seq", 0) + 1
        st.session_state["chat_needs_app_rerun"] = True


def get_client() -> PrepPilotClient:
    return PrepPilotClient(st.session_state["api_url"])


def page_header(title: str, subtitle: str) -> None:
    with st.container(gap=None):
         st.title(title)
         st.caption(subtitle)
    


def render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"Supporting sources ({len(citations)})", icon=":material/menu_book:"):
        score_rows = []
        for idx, c in enumerate(citations, start=1):
            score_rows.append(
                {
                    "Source": f"Source {idx}",
                    "File": c.get("filename", ""),
                    "Subject": c.get("subject", ""),
                    "Page": c.get("page_number"),
                    "Final": c.get("final_score"),
                    "Vector": c.get("vector_score"),
                    "BM25": c.get("bm25_score"),
                    "RRF": c.get("rrf_score"),
                    "Rerank": c.get("rerank_score"),
                }
            )
        st.dataframe(
            pd.DataFrame(score_rows),
            hide_index=True,
            width="stretch",
            alt="Retrieval scores and source metadata for the cited passages",
        )
        for idx, c in enumerate(citations, start=1):
            with st.container(border=True):
                st.markdown(
                    f"**Source {idx} - {c.get('filename', '')}** "
                    f"({c.get('subject', '')}, page {c.get('page_number', '-')})"
                )
                st.caption(c.get("snippet", ""))


def render_mode_badge(label: str, ok: bool) -> None:
    color = "green" if ok else "orange"
    icon = ":material/check_circle:" if ok else ":material/warning:"
    st.badge(label, color=color, icon=icon)


def render_brand_logo() -> str:
    is_dark = (st.context.theme.type or "dark") != "light"
    if is_dark:
        bg_start, bg_end = "#4F46E5", "#7C3AED"
        prep_color = "#F1F5F9"
        word_start, word_end = "#818CF8", "#C4B5FD"
    else:
        bg_start, bg_end = "#3730A3", "#6D28D9"
        prep_color = "#0F172A"
        word_start, word_end = "#3730A3", "#6D28D9"

    anim_css = (
        ".pp-rocket{animation:pp-fly 5s cubic-bezier(.45,.05,.35,1) infinite;}"
        ".pp-flame{animation:pp-flicker .22s ease-in-out infinite alternate;}"
        ".pp-streak{animation:pp-streak 3.4s ease-in-out infinite;}"
        ".pp-star{animation:pp-twinkle 2.2s ease-in-out infinite alternate;}"
        ".pp-star2{animation:pp-twinkle 2.2s ease-in-out .9s infinite alternate;}"
        "@keyframes pp-fly{"
        "0%{transform:translate(0px,0px);opacity:1;}"
        "18%{transform:translate(0px,-1.6px);opacity:1;}"
        "36%{transform:translate(0px,0px);opacity:1;}"
        "44%{transform:translate(0px,2.2px);opacity:1;}"
        "66%{transform:translate(0px,-34px);opacity:1;}"
        "67%{transform:translate(0px,-36px);opacity:0;}"
        "68%{transform:translate(0px,36px);opacity:0;}"
        "70%{transform:translate(0px,32px);opacity:1;}"
        "92%,100%{transform:translate(0px,0px);opacity:1;}"
        "}"
        "@keyframes pp-flicker{"
        "0%{transform:translate(0px,0px) scale(0.92,0.82);opacity:.85;}"
        "100%{transform:translate(0px,0px) scale(1.08,1.18);opacity:1;}"
        "}"
        "@keyframes pp-streak{"
        "0%,40%,85%,100%{opacity:0;transform:translate(0px,0px);}"
        "52%{opacity:.75;transform:translate(0px,2px);}"
        "66%{opacity:0;transform:translate(0px,10px);}"
        "}"
        "@keyframes pp-twinkle{"
        "0%{opacity:.25;}100%{opacity:.95;}"
        "}"
        "@media (prefers-reduced-motion:reduce){"
        ".pp-rocket,.pp-flame,.pp-streak,.pp-star,.pp-star2{animation:none;}"
        "}"
    )

    badge_body = (
        '<clipPath id="ppClip"><rect x="1" y="1" width="34" height="34" rx="10"/></clipPath>'
        '<rect x="1" y="1" width="34" height="34" rx="10" fill="url(#ppBg)"/>'
        '<g clip-path="url(#ppClip)">'
        '<circle class="pp-star" cx="9" cy="10" r="1.15" fill="#E0E7FF"/>'
        '<circle class="pp-star2" cx="27.5" cy="26.5" r="1" fill="#C7D2FE"/>'
        '<g transform="translate(18,18) rotate(45)">'
        '<g class="pp-streak" stroke="#E0E7FF" stroke-linecap="round" stroke-width="1.2">'
        '<line x1="-5" y1="8" x2="-5" y2="16"/>'
        '<line x1="5" y1="9" x2="5" y2="17"/>'
        '</g>'
        '<g class="pp-rocket">'
        '<g transform="translate(0,6)">'
        '<g class="pp-flame">'
        '<path d="M-2.2 0 L2.2 0 L0 6.2 Z" fill="#FBBF24"/>'
        '<path d="M-1.0 0 L1.0 0 L0 3.6 Z" fill="#FFFFFF"/>'
        '</g>'
        '</g>'
        '<path d="M-4 0.5 L-7.2 4.8 L-4 4.4 Z" fill="#C7D2FE"/>'
        '<path d="M4 0.5 L7.2 4.8 L4 4.4 Z" fill="#C7D2FE"/>'
        '<path d="M-2.2 4.2 L2.2 4.2 L1.8 5.8 L-1.8 5.8 Z" fill="#E0E7FF"/>'
        '<path d="M0 -9.5 C3.4 -6.2 4.2 -1.2 4 4.2 L-4 4.2 C-4.2 -1.2 -3.4 -6.2 0 -9.5 Z" fill="#FFFFFF"/>'
        f'<circle cx="0" cy="-2" r="1.75" fill="{bg_start}"/>'
        '</g>'
        '</g>'
        '</g>'
    )

    icon_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36">'
        f'<style>{anim_css}</style>'
        '<defs><linearGradient id="ppBg" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'<stop offset="0%" stop-color="{bg_start}"/>'
        f'<stop offset="100%" stop-color="{bg_end}"/>'
        '</linearGradient></defs>'
        f'{badge_body}'
        '</svg>'
    )

    full_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="178" height="36" viewBox="0 0 178 36">'
        f'<style>{anim_css}</style>'
        '<defs><linearGradient id="ppBg" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'<stop offset="0%" stop-color="{bg_start}"/>'
        f'<stop offset="100%" stop-color="{bg_end}"/>'
        '</linearGradient>'
        '<linearGradient id="ppWord" x1="0%" y1="0%" x2="100%" y2="0%">'
        f'<stop offset="0%" stop-color="{word_start}"/>'
        f'<stop offset="100%" stop-color="{word_end}"/>'
        '</linearGradient></defs>'
        f'{badge_body}'
        '<text x="45" y="25" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" '
        'font-size="22" letter-spacing="-0.6">'
        f'<tspan font-weight="700" fill="{prep_color}">Prep</tspan>'
        '<tspan font-weight="800" fill="url(#ppWord)">Pilot</tspan>'
        '</text>'
        '</svg>'
    )

    st.logo(icon_svg, size="medium", icon_image=icon_svg)
    return full_svg


init_state()
BRAND_LOGO_SVG = render_brand_logo()

# ------------------------------------------------------------------------------
# Sidebar: brand, navigation, compact system status, settings drawer
# ------------------------------------------------------------------------------
with st.sidebar:
    st.space("xsmall")
    st.image(BRAND_LOGO_SVG, width=185, alt="PrepPilot")
    st.caption("A PLACEMENT PREPARATION PLATFORM")

    nav_options = [
        "Study chat",
        "Knowledge base",
        "Study lab",
        "Resume and mock interview",
        "Retrieval inspector",
        "Evaluation",
        "Overview",
    ]
    nav_icons = {
        "Overview": ":material/dashboard:",
        "Study chat": ":material/chat:",
        "Knowledge base": ":material/library_books:",
        "Study lab": ":material/quiz:",
        "Retrieval inspector": ":material/compare_arrows:",
        "Resume and mock interview": ":material/assignment_ind:",
        "Evaluation": ":material/analytics:",
    }
    page = st.radio(
        "Navigation",
        options=nav_options,
        format_func=lambda opt: f"{nav_icons[opt]}  {opt}",
        label_visibility="collapsed",
        key="nav_page",
    )

    st.space("small")
    client = get_client()
    health: dict[str, Any] | None = None
    health_error: str | None = None
    try:
        health = client.health()
    except Exception as exc:
        health_error = str(exc)

    with st.container(border=True):
        st.caption("System status")
        if health is None:
            render_mode_badge("Backend unreachable", False)
            st.caption(f"URL: `{st.session_state['api_url']}`")
        else:
            llm_info = health["llm"]
            emb_info = health["embedder"]
            rr_info = health["reranker"]

            if llm_info["configured"]:
                render_mode_badge(f"LLM: {llm_info['model']}", True)
            else:
                render_mode_badge("LLM: offline extractive", False)

            render_mode_badge(
                f"Embeddings: {emb_info['backend']}",
                not emb_info.get("is_fallback"),
            )
            render_mode_badge(
                f"Reranker: {rr_info['backend']}",
                not rr_info.get("is_fallback"),
            )
            st.caption(
                f"{health['documents_count']} documents  |  {health['chunks_indexed']} chunks indexed"
            )

    with st.expander("Settings", icon=":material/settings:"):
        api_input = st.text_input(
            "Backend API URL",
            value=st.session_state["api_url"],
            key="settings_api_url",
        )
        g_key = st.text_input(
            "Groq API key",
            type="password",
            placeholder="gsk_...",
            key="settings_groq_key",
        )

        available_models = list(st.session_state["groq_models"] or DEFAULT_GROQ_MODELS)
        current_model = (
            health["llm"].get("model") if health else available_models[0]
        ) or available_models[0]
        if current_model not in available_models:
            available_models.insert(0, current_model)

        g_model = st.selectbox(
            "Groq model",
            options=available_models,
            index=available_models.index(current_model),
            key="settings_groq_model",
        )
        custom_model = st.text_input(
            "Custom model ID (optional)",
            value="",
            placeholder="openai/gpt-oss-120b",
            key="settings_custom_model",
        )
        chosen_model = custom_model.strip() or g_model

        current_vision = (
            health["llm"].get("vision_model") if health else "qwen/qwen3.8-27b"
        ) or "qwen/qwen3.8-27b"
        vision_model = st.text_input(
            "Groq vision model (scans/images)",
            value=current_vision,
            placeholder="qwen/qwen3.8-27b",
            key="settings_vision_model",
        )

        if st.button("Apply settings", type="primary", width="stretch", key="apply_settings_btn"):
            st.session_state["api_url"] = api_input.strip() or DEFAULT_API_URL
            active_client = get_client()
            try:
                active_client.update_config(
                    groq_api_key=g_key if g_key else None,
                    groq_model=chosen_model,
                    groq_vision_model=vision_model.strip() or None,
                )
                models_resp = active_client.list_groq_models()
                st.session_state["groq_models"] = models_resp.get("models", DEFAULT_GROQ_MODELS)
                st.success(f"Settings saved (models: {models_resp.get('source', 'defaults')}).")
                st.rerun()
            except Exception as exc:
                st.error(str(exc), icon=":material/error:")

        if st.button("Refresh model list", width="stretch", key="refresh_models_btn"):
            try:
                models_resp = get_client().list_groq_models()
                st.session_state["groq_models"] = models_resp.get("models", DEFAULT_GROQ_MODELS)
                if models_resp.get("error"):
                    st.warning(models_resp["error"], icon=":material/warning:")
                else:
                    st.success(f"Loaded {len(st.session_state['groq_models'])} models.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc), icon=":material/error:")

        if health and st.button(
            "Load sample documents",
            width="stretch",
            icon=":material/download:",
            key="seed_samples_btn",
        ):
            with st.spinner("Indexing sample PDFs across 7 subjects..."):
                try:
                    res = client.seed_samples()
                    added = res.get("seeded_count", 0)
                    if added:
                        st.success(f"Added {added} sample documents.")
                    else:
                        st.info("All 7 sample documents are already indexed.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")

if health is None:
    st.error(
        f"Cannot connect to the FastAPI backend at `{st.session_state['api_url']}`. "
        f"Start it with `.\\.venv\\Scripts\\uvicorn.exe preppilot.api.main:app --host 127.0.0.1 --port 8000`.\n\n"
        f"Details: `{health_error}`",
        title="Backend unavailable",
        icon=":material/error:",
    )
    st.stop()

if health["embedder"].get("is_fallback") and health["embedder"].get("fallback_reason"):
    st.warning(
        health["embedder"]["fallback_reason"],
        title="Embedding fallback active",
        icon=":material/warning:",
    )

subjects: list[str] = list(
    health.get("subjects", ["DBMS", "OS", "CN", "DSA", "Java", "Python", "SQL", "General"])
)

# ------------------------------------------------------------------------------
# Overview
# ------------------------------------------------------------------------------
if page == "Overview":
    page_header(
        "Overview",
        "Centralized status for your knowledge base, mock interview readiness, and retrieval benchmarks.",
    )

    docs_payload = client.list_documents()
    progress = client.mock_progress()
    eval_runs = client.list_evaluation_runs()["runs"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Documents indexed", len(docs_payload["documents"]), border=True, height="stretch")
    k2.metric("Indexed chunks", docs_payload["total_chunks"], border=True, height="stretch")
    k3.metric("Completed mock interviews", progress["completed_interviews"], border=True, height="stretch")
    k4.metric(
        "Average mock score",
        f"{progress['average_overall_score']:.1f} / 10",
        border=True,
        height="stretch",
    )

    st.space("small")
    left, right = st.columns(2, gap="medium")

    with left:
        with st.container(border=True, height="stretch"):
            st.subheader("Subject coverage")
            stats = docs_payload.get("subject_stats", [])
            if stats:
                df_stats = pd.DataFrame(stats)
                st.bar_chart(
                    df_stats.set_index("subject")[["chunk_count"]],
                    height=260,
                    alt="Number of indexed chunks across uploaded subjects",
                )
                st.dataframe(
                    df_stats.rename(
                        columns={
                            "subject": "Subject",
                            "doc_count": "Documents",
                            "page_count": "Pages",
                            "chunk_count": "Chunks",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                    alt="Document, page, and chunk totals grouped by subject",
                )
            else:
                st.caption(
                    "No study documents indexed yet. Open Settings in the sidebar to load sample "
                    "documents, or upload files in Knowledge base."
                )

    with right:
        with st.container(border=True, height="stretch"):
            st.subheader("Mock interview weak areas")
            weak = progress.get("recurring_weak_areas", [])
            if weak:
                df_weak = pd.DataFrame(weak).rename(
                    columns={"topic": "Topic", "count": "Occurrences"}
                )
                st.dataframe(
                    df_weak,
                    hide_index=True,
                    width="stretch",
                    alt="Recurring weak topics flagged across completed mock interviews",
                )
            else:
                st.caption("Complete a mock interview to track weak areas and recommendations.")

            if eval_runs:
                st.space("small")
                latest = eval_runs[0]
                st.subheader(f"Latest benchmark: {latest['name']}")
                rows = [
                    {
                        "Mode": SHORT_MODE_LABELS.get(mode, mode),
                        "Precision@K": vals["precision_at_k"],
                        "Recall@K": vals["recall_at_k"],
                        "MRR": vals["mrr"],
                        "Avg ms": vals["latency"]["avg_ms"],
                    }
                    for mode, vals in latest["summary"].items()
                ]
                st.dataframe(
                    pd.DataFrame(rows),
                    hide_index=True,
                    width="stretch",
                    alt="Latest retrieval benchmark comparing precision, recall, MRR, and latency",
                )

# ------------------------------------------------------------------------------
# Study chat (RAG)
# ------------------------------------------------------------------------------
elif page == "Study chat":
    page_header(
        "Study chat",
        "Ask source-grounded technical questions with conversation memory and exact document citations.",
    )

    sessions_data = client.list_sessions()["sessions"]
    session_options = {
        s["session_id"]: f"{s['title']} ({s['message_count']} msgs)"
        for s in sessions_data
    }
    active_session = st.session_state["active_session_id"]
    if active_session not in session_options:
        active_session = sessions_data[0]["session_id"] if sessions_data else None
        st.session_state["active_session_id"] = active_session

    with st.container(border=True):
        c_sess, c_opts, c_ai, c_new, c_del = st.columns(
            [3.2, 1.9, 1.4, 1.2, 1.0], vertical_alignment="bottom"
        )
        with c_sess:
            if session_options:
                keys = list(session_options.keys())
                idx = keys.index(active_session) if active_session in keys else 0
                selected_id = st.selectbox(
                    "Conversation session",
                    options=keys,
                    index=idx,
                    format_func=lambda k: session_options[k],
                    key="chat_session_select",
                )
                st.session_state["active_session_id"] = selected_id
            else:
                selected_id = None
                st.text_input(
                    "Conversation session",
                    value="No sessions yet - ask a question below",
                    disabled=True,
                    key="chat_session_empty",
                )
        with c_opts:
            with st.popover("Retrieval options", icon=":material/tune:", width="stretch"):
                chat_subject = st.selectbox("Subject filter", ["All"] + subjects, key="chat_subject")
                chat_mode = st.selectbox(
                    "Retrieval pipeline",
                    options=list(RETRIEVAL_MODE_LABELS.keys()),
                    format_func=lambda m: RETRIEVAL_MODE_LABELS[m],
                    key="chat_mode",
                )
                chat_style = st.segmented_control(
                    "Explanation style",
                    options=list(EXPLANATION_STYLES.keys()),
                    default="concise",
                    format_func=lambda s: EXPLANATION_STYLES[s],
                    key="chat_style",
                ) or "concise"
                chat_top_k = st.number_input("Top-K passages", 1, 12, 5, key="chat_top_k")
        with c_ai:
            allow_general = st.toggle(
                "General AI",
                value=False,
                help="Check uploaded notes first; use Groq general knowledge if notes do not cover the topic.",
                key="chat_allow_general",
            )
        with c_new:
            if st.button("New chat", icon=":material/add:", width="stretch", key="new_chat_btn"):
                try:
                    created = client.create_session(title="New study session")
                    st.session_state["active_session_id"] = created["session_id"]
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")
        with c_del:
            if st.button(
                "Delete",
                icon=":material/delete:",
                width="stretch",
                disabled=selected_id is None,
                key="del_chat_btn",
            ):
                try:
                    client.delete_session(selected_id)  # type: ignore[arg-type]
                    st.session_state["active_session_id"] = None
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")

    st.caption(
        f"Active configuration: {SHORT_MODE_LABELS.get(chat_mode, chat_mode)}  |  "
        f"Subject: {chat_subject}  |  Style: {EXPLANATION_STYLES.get(chat_style, chat_style)}  |  "
        f"Top-K: {int(chat_top_k)}  |  "
        f"Source policy: {'Notes first + general AI fallback' if allow_general else 'Notes only'}"
    )

    if selected_id:
        messages = client.get_session_messages(selected_id)["messages"]
        prev_user_q = ""
        for m in messages:
            if m["role"] == "user":
                prev_user_q = m["content"]
            with st.chat_message(m["role"]):
                if m["role"] == "assistant":
                    rm = m.get("retrieval_meta", {})
                    s_mode = rm.get("source_mode")
                    if s_mode == "general_ai":
                        st.badge(
                            "General AI knowledge - not from uploaded notes",
                            color="blue",
                            icon=":material/public:",
                        )
                    elif s_mode == "notes_missing":
                        st.badge(
                            "Not found in uploaded notes",
                            color="orange",
                            icon=":material/warning:",
                        )
                    elif s_mode == "notes":
                        st.badge(
                            "Grounded in notes",
                            color="green",
                            icon=":material/check_circle:",
                        )
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    rm = m.get("retrieval_meta", {})
                    lat = rm.get("latency_ms", {})
                    rw = rm.get("rewritten_query")
                    parts = []
                    if rm.get("mode"):
                        parts.append(f"Pipeline: {SHORT_MODE_LABELS.get(rm['mode'], rm['mode'])}")
                    if rm.get("provider"):
                        parts.append(f"Generator: {rm['provider']}")
                    if lat.get("end_to_end_ms") is not None:
                        parts.append(f"Latency: {lat['end_to_end_ms']} ms")
                    if rw and rw != prev_user_q:
                        parts.append(f"Search query: {rw}")
                    if parts:
                        st.caption("  |  ".join(parts))
                    render_citations(m.get("citations", []))
    else:
        with st.container(border=True):
            st.caption(
                "Type a question below to see history and predicted suggestions. Click a suggestion "
                "to fill the box so you can edit it before sending."
            )

    # Process any submitted prompt BEFORE mounting the bottom search bar fragment
    # so the fragment can never trigger an infinite st.rerun(scope="app") loop.
    prompt = st.session_state.get("pending_chat_prompt")
    st.session_state["pending_chat_prompt"] = None
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages and generating answer..."):
                try:
                    reply = client.ask(
                        question=prompt,
                        session_id=selected_id,
                        subject=chat_subject,
                        mode=chat_mode,
                        top_k=int(chat_top_k),
                        explanation_style=chat_style,
                        allow_general_knowledge=allow_general,
                    )
                    st.session_state["active_session_id"] = reply["session_id"]
                    st.markdown(reply["answer"])
                    render_citations(reply.get("citations", []))
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")

    @st.fragment
    def render_study_search_bar() -> None:
        if st.session_state.get("chat_needs_app_rerun"):
            st.session_state["chat_needs_app_rerun"] = False
            st.rerun(scope="app")

        raw_query = read_component_field(
            st.session_state.get("study_search_bar"), "query"
        )
        cleaned_q = str(raw_query or "").strip()
        suggestions: list[dict[str, Any]] = []
        sug_error = ""
        if len(cleaned_q) >= 2:
            try:
                sug_resp = get_client().get_suggestions(query=cleaned_q, limit=3)
                suggestions = sug_resp.get("suggestions", [])
            except Exception as exc:
                sug_error = str(exc)

        study_search_bar(
            placeholder="Type a question, e.g. explain python",
            suggestions=suggestions,
            error=sug_error,
            clear_seq=st.session_state.get("chat_clear_seq", 0),
            key="study_search_bar",
            on_submitted_change=_handle_study_chat_submit,
        )

    with st.bottom:
        render_study_search_bar()

# ------------------------------------------------------------------------------
# Knowledge base
# ------------------------------------------------------------------------------
elif page == "Knowledge base":
    page_header(
        "Knowledge base",
        "Upload, chunk, index, inspect, summarize, and manage your technical study materials.",
    )

    with st.container(border=True):
        st.subheader("Upload document")
        u1, u2 = st.columns([2, 1])
        uploaded = u1.file_uploader(
            "Study file (PDF, Office, images, audio/video, ZIP, or data files)",
            type=[
                "pdf", "docx", "txt", "md", "csv", "tsv", "json", "html", "htm",
                "pptx", "xlsx", "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff",
                "mp3", "wav", "m4a", "ogg", "flac", "webm", "mp4", "zip",
            ],
            key="kb_uploader",
        )
        st.caption(
            "Typed PDFs (including password-protected), Office docs/slides/sheets, and data files "
            "extract locally. Scanned/handwritten PDFs, photos, and embedded Office images use the "
            "configured Groq vision model. Audio/video files (up to 25 MB) use Groq Whisper. "
            "ZIP bundles unpack supported files safely (up to 25 files, 50 MB uncompressed)."
        )
        doc_subject = u2.selectbox("Subject", subjects, key="kb_subject")
        pdf_password = u2.text_input(
            "PDF password (only if encrypted)",
            type="password",
            key="kb_pdf_password",
        )

        c1, c2, c3, c4 = st.columns([1.4, 1, 1.4, 1.2], vertical_alignment="bottom")
        strategy = c1.segmented_control(
            "Chunking strategy",
            options=["recursive", "fixed"],
            default="recursive",
            format_func=lambda s: s.capitalize(),
            key="kb_strategy",
        ) or "recursive"
        chunk_size = c2.number_input("Chunk size (chars)", 200, 3000, 1000, 50, key="kb_chunk_size")
        chunk_overlap = c3.slider(
            "Chunk overlap (chars)",
            0,
            min(400, int(chunk_size) - 50),
            150,
            10,
            key="kb_chunk_overlap",
        )
        with c4:
            ingest_clicked = st.button(
                "Ingest document",
                type="primary",
                icon=":material/upload_file:",
                disabled=uploaded is None,
                width="stretch",
                key="kb_ingest_btn",
            )

        if ingest_clicked and uploaded is not None:
            with st.spinner("Extracting text, chunking, embedding, and updating indexes..."):
                try:
                    res = client.upload_document(
                        filename=uploaded.name,
                        content=uploaded.getvalue(),
                        subject=doc_subject,
                        chunking_strategy=strategy,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                        pdf_password=pdf_password,
                    )
                    if res.get("deduplicated"):
                        st.session_state["last_ingest_feedback"] = {
                            "level": "warning",
                            "message": f"Already indexed as `{res['doc_id']}`; duplicate upload skipped.",
                            "errors": [],
                        }
                    else:
                        summary = res.get("extraction_summary") or {}
                        detail_parts = []
                        if summary.get("text_pages"):
                            detail_parts.append(f"{summary['text_pages']} text")
                        if summary.get("vision_pages"):
                            detail_parts.append(f"{summary['vision_pages']} vision/OCR")
                        if summary.get("hybrid_pages"):
                            detail_parts.append(f"{summary['hybrid_pages']} mixed text+vision")
                        if summary.get("audio_pages"):
                            detail_parts.append(f"{summary['audio_pages']} audio/Whisper")
                        extra = f" | Extraction: {', '.join(detail_parts)}" if detail_parts else ""
                        st.session_state["last_ingest_feedback"] = {
                            "level": "success",
                            "message": (
                                f"Indexed **{res['filename']}** ({res['page_count']} pages, "
                                f"{res['chunk_count']} chunks using {res['chunking_strategy']} chunking{extra})."
                            ),
                            "errors": list(summary.get("vision_errors") or []),
                        }
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")

        fb = st.session_state.get("last_ingest_feedback")
        if fb:
            if fb["level"] == "success":
                st.success(fb["message"], icon=":material/check_circle:")
            else:
                st.warning(fb["message"], icon=":material/warning:")
            if fb.get("errors"):
                st.warning(
                    "Some pages could not be transcribed via vision: "
                    + "; ".join(fb["errors"][:3]),
                    icon=":material/warning:",
                )

    st.space("small")
    with st.container(border=True):
        h1, h2 = st.columns([3, 1.5], vertical_alignment="bottom")
        h1.subheader("Indexed library")
        subj_filter = h2.selectbox(
            "Filter by subject",
            ["All"] + subjects,
            key="kb_filter_subject",
        )
        library = client.list_documents(subject=subj_filter)["documents"]

        if not library:
            st.caption("No documents match the current filter.")
        else:
            df_lib = pd.DataFrame(
                [
                    {
                        "ID": d["doc_id"],
                        "File": d["filename"],
                        "Subject": d["subject"],
                        "Pages": d["page_count"],
                        "Chunks": d["chunk_count"],
                        "Strategy": d["chunking_strategy"],
                        "Size / overlap": f"{d['chunk_size']} / {d['chunk_overlap']}",
                    }
                    for d in library
                ]
            )
            st.dataframe(
                df_lib,
                hide_index=True,
                width="stretch",
                alt="Indexed study documents with subject tags, page counts, and chunking settings",
            )

            doc_map = {d["doc_id"]: f"{d['filename']} ({d['subject']})" for d in library}
            a1, a2, a3, a4 = st.columns([3, 1.2, 1.2, 1.1], vertical_alignment="bottom")
            selected_doc = a1.selectbox(
                "Selected document",
                options=list(doc_map.keys()),
                format_func=lambda k: doc_map[k],
                key="kb_selected_doc",
            )
            if a2.button("Summarize", icon=":material/summarize:", width="stretch", key="kb_sum_btn"):
                with st.spinner("Generating document summary..."):
                    try:
                        st.session_state["last_summary"] = client.summarize_document(selected_doc)
                        st.session_state["last_chunks_doc_id"] = None
                    except Exception as exc:
                        st.error(str(exc), icon=":material/error:")
            if a3.button("Inspect chunks", icon=":material/view_list:", width="stretch", key="kb_chunks_btn"):
                st.session_state["last_chunks_doc_id"] = selected_doc
                st.session_state["last_summary"] = None
            if a4.button("Delete", icon=":material/delete:", width="stretch", key="kb_del_btn"):
                try:
                    client.delete_document(selected_doc)
                    st.session_state["last_summary"] = None
                    st.session_state["last_chunks_doc_id"] = None
                    st.success("Document deleted and retrieval indexes rebuilt.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")

    summary_payload = st.session_state.get("last_summary")
    if summary_payload:
        with st.container(border=True):
            st.subheader(f"Summary: {summary_payload['filename']}")
            st.caption(
                f"Subject: {summary_payload['subject']}  |  Pages: {summary_payload['page_count']}  |  "
                f"Generator: {summary_payload['provider']}"
            )
            st.markdown(summary_payload["summary"])

    chunks_doc_id = st.session_state.get("last_chunks_doc_id")
    if chunks_doc_id:
        try:
            payload = client.get_document_chunks(chunks_doc_id)
            chunks = payload["chunks"]
            with st.container(border=True):
                st.subheader(f"Chunks: {payload['document']['filename']}")
                st.caption(f"Showing first {min(len(chunks), 12)} of {len(chunks)} indexed chunks.")
                for ch in chunks[:12]:
                    with st.expander(
                        f"Chunk {ch['chunk_index']} - page {ch['page_number']} ({ch['char_count']} chars)"
                    ):
                        st.write(ch["text"])
        except Exception:
            st.session_state["last_chunks_doc_id"] = None

# ------------------------------------------------------------------------------
# Study lab
# ------------------------------------------------------------------------------
elif page == "Study lab":
    page_header(
        "Study lab",
        "Generate interview questions, topic-wise practice exercises, and recommended next topics.",
    )

    tab_q, tab_ex, tab_rel = st.tabs(
        ["Interview questions", "Practice exercises", "Related topics"]
    )

    with tab_q:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([3, 1.5, 1.6, 1], vertical_alignment="bottom")
            q_topic = c1.text_input("Topic", value="ACID transactions and normalization", key="q_topic")
            q_subj = c2.selectbox("Subject", ["All"] + subjects, key="q_subj")
            q_diff = c3.selectbox(
                "Difficulty",
                DIFFICULTY_LEVELS,
                index=1,
                format_func=lambda d: d.capitalize(),
                key="q_diff",
            )
            q_count = c4.number_input("Count", 1, 10, 5, key="q_count")
            gen_q = st.button("Generate questions", type="primary", icon=":material/auto_awesome:", key="gen_q_btn")

        if gen_q:
            with st.spinner("Retrieving context and generating questions..."):
                try:
                    res = client.generate_questions(
                        topic=q_topic,
                        difficulty=q_diff,
                        count=int(q_count),
                        subject=q_subj,
                    )
                    st.caption(f"Generator: {res.get('provider', 'unknown')}")
                    for i, q in enumerate(res.get("questions", []), start=1):
                        with st.expander(
                            f"Q{i} ({q.get('difficulty', q_diff).capitalize()}): {q['question']}",
                            expanded=(i <= 2),
                        ):
                            st.markdown("**Expected key points**")
                            for pt in q.get("expected_key_points", []):
                                st.markdown(f"- {pt}")
                            if q.get("follow_up"):
                                st.caption(f"Follow-up: {q['follow_up']}")
                    render_citations(res.get("citations", []))
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")

    with tab_ex:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([3, 1.5, 1.6, 1], vertical_alignment="bottom")
            ex_topic = c1.text_input("Topic", value="SQL window functions and joins", key="ex_topic")
            ex_subj = c2.selectbox("Subject", ["All"] + subjects, key="ex_subj")
            ex_diff = c3.selectbox(
                "Difficulty",
                DIFFICULTY_LEVELS,
                index=1,
                format_func=lambda d: d.capitalize(),
                key="ex_diff",
            )
            ex_count = c4.number_input("Count", 1, 6, 3, key="ex_count")
            gen_ex = st.button("Generate exercises", type="primary", icon=":material/edit_note:", key="gen_ex_btn")

        if gen_ex:
            with st.spinner("Creating topic-wise practice exercises..."):
                try:
                    res = client.generate_exercises(
                        topic=ex_topic,
                        difficulty=ex_diff,
                        count=int(ex_count),
                        subject=ex_subj,
                    )
                    st.caption(f"Generator: {res.get('provider', 'unknown')}")
                    for ex in res.get("exercises", []):
                        with st.container(border=True):
                            st.markdown(f"**{ex['title']}**  ")
                            st.badge(ex.get("type", "conceptual").capitalize(), color="blue")
                            st.write(ex["prompt"])
                            hints = ex.get("hints", [])
                            if hints:
                                st.caption("Hints: " + " | ".join(hints))
                            with st.expander("Solution outline"):
                                st.write(ex.get("solution_outline", ""))
                    render_citations(res.get("citations", []))
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")

    with tab_rel:
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 1.8, 1.5], vertical_alignment="bottom")
            r_topic = c1.text_input("Current topic", value="Java HashMap", key="r_topic")
            r_subj = c2.selectbox("Subject", ["All"] + subjects, key="r_subj")
            gen_rel = c3.button("Recommend topics", type="primary", width="stretch", key="gen_rel_btn")

        if gen_rel:
            try:
                res = client.related_topics(topic=r_topic, subject=r_subj)
                for item in res.get("related_topics", []):
                    with st.container(border=True):
                        st.markdown(f"**{item['topic']}**")
                        st.write(item.get("why_it_matters", ""))
                        st.caption(f"Suggested prompt: {item.get('suggested_prompt', '')}")
            except Exception as exc:
                st.error(str(exc), icon=":material/error:")

# ------------------------------------------------------------------------------
# Retrieval inspector
# ------------------------------------------------------------------------------
elif page == "Retrieval inspector":
    page_header(
        "Retrieval inspector",
        "Compare dense vector search, BM25 keyword search, Reciprocal Rank Fusion, and Cross-Encoder reranking.",
    )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([4, 1.5, 1, 1.6], vertical_alignment="bottom")
        query = c1.text_input(
            "Test query",
            value="How does Java HashMap prevent O(n) collision lookup using red-black trees?",
            key="insp_query",
        )
        r_subj = c2.selectbox("Subject", ["All"] + subjects, key="insp_subj")
        r_topk = c3.number_input("Top-K", 1, 10, 4, key="insp_k")
        run_cmp = c4.button(
            "Compare stages",
            type="primary",
            icon=":material/compare_arrows:",
            width="stretch",
            key="insp_run_btn",
        )

    if run_cmp:
        modes = ["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_rerank"]
        lat_rows: list[dict[str, Any]] = []
        try:
            grid = st.grid(2, gap="medium")
            for mode in modes:
                resp = client.search(query=query, mode=mode, top_k=int(r_topk), subject=r_subj)
                meta = resp["meta"]
                lat = meta["latency_ms"]
                lat_rows.append({"Mode": SHORT_MODE_LABELS[mode], **lat})
                with grid.cell():
                    with st.container(border=True, height="stretch"):
                        st.subheader(SHORT_MODE_LABELS[mode])
                        st.caption(
                            f"Total latency: {lat['total_ms']} ms  |  Passages: {meta['result_count']}"
                        )
                        for r_i, hit in enumerate(resp["results"], start=1):
                            st.markdown(
                                f"**{r_i}. {hit['filename']}** "
                                f"({hit['subject']}, p. {hit['page_number']}) - score `{hit['final_score']}`"
                            )
                            st.caption(hit["snippet"][:180])

            st.space("small")
            with st.container(border=True):
                st.subheader("Stage latency breakdown (ms)")
                df_lat = pd.DataFrame(lat_rows)
                st.dataframe(
                    df_lat,
                    hide_index=True,
                    width="stretch",
                    alt="Per-stage latency in milliseconds across all four retrieval pipelines",
                )
        except Exception as exc:
            st.error(str(exc), icon=":material/error:")

# ------------------------------------------------------------------------------
# Resume and mock interview
# ------------------------------------------------------------------------------
elif page == "Resume and mock interview":
    page_header(
        "Resume and mock interview",
        "Analyze resumes, generate tailored technical questions, practice with rubric scoring, and track progress.",
    )

    tab_res, tab_review, tab_jobs, tab_mock, tab_prog = st.tabs(
        [
            "Resume analyzer",
            "ATS review & improvements",
            "Role match & live jobs",
            "Mock interview",
            "Progress",
        ]
    )

    with tab_res:
        with st.container(border=True):
            rc1, rc2, rc3 = st.columns([3.5, 1.3, 1.3], vertical_alignment="bottom")
            r_file = rc1.file_uploader(
                "Resume file (PDF, DOCX, TXT, or MD)",
                type=["pdf", "docx", "txt", "md"],
                key="res_uploader",
            )
            with rc2:
                if st.button(
                    "Analyze resume",
                    type="primary",
                    disabled=r_file is None,
                    width="stretch",
                    key="res_analyze_btn",
                ):
                    with st.spinner("Extracting skills, projects, experience, and tailored questions..."):
                        try:
                            res = client.upload_resume(filename=r_file.name, content=r_file.getvalue())
                            st.success(f"Analyzed {res['filename']}.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc), icon=":material/error:")
            with rc3:
                if st.button("Load sample", width="stretch", key="res_seed_btn"):
                    try:
                        client.seed_sample_resume()
                        st.success("Loaded sample resume.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc), icon=":material/error:")

        resumes = client.list_resumes()["resumes"]
        if not resumes:
            st.caption("Upload a resume or load the sample resume to inspect extracted details.")
        else:
            r_map = {r["resume_id"]: r["filename"] for r in resumes}
            rs1, rs2, rs3 = st.columns([3.6, 1.3, 1.1], vertical_alignment="bottom")
            sel_res_id = rs1.selectbox(
                "Analyzed resumes",
                options=list(r_map.keys()),
                format_func=lambda k: r_map[k],
                key="res_select",
            )
            with rs2:
                if st.button(
                    "Re-analyze",
                    icon=":material/refresh:",
                    width="stretch",
                    key="res_reanalyze_btn",
                ):
                    with st.spinner("Re-analyzing resume with current parser and LLM..."):
                        try:
                            client.reanalyze_resume(sel_res_id)
                            st.success("Resume re-analyzed.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc), icon=":material/error:")
            with rs3:
                if st.button(
                    "Delete",
                    icon=":material/delete:",
                    width="stretch",
                    key="res_delete_btn",
                ):
                    try:
                        client.delete_resume(sel_res_id)
                        st.success("Resume deleted.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc), icon=":material/error:")

            cur = next(r for r in resumes if r["resume_id"] == sel_res_id)
            parsed = cur["parsed"]
            ext_provider = parsed.get("extraction_provider", "unknown")
            if ext_provider == "offline_heuristic":
                err_detail = parsed.get("extraction_error")
                msg = (
                    f"Groq extraction failed ({err_detail}). Showing local fallback extraction."
                    if err_detail
                    else "Extracted using local fallback parser. Click Re-analyze after configuring Groq API for richer LLM analysis."
                )
                st.warning(msg, icon=":material/warning:")

            with st.container(border=True):
                st.subheader(parsed.get("candidate_name") or cur["filename"])
                st.caption(
                    f"Education: {parsed.get('education') or 'Not specified'}  |  "
                    f"Extractor: {ext_provider}"
                )
                p1, p2 = st.columns(2)
                with p1:
                    st.markdown("**Technologies**")
                    techs = parsed.get("technologies", [])
                    st.write(", ".join(techs) if techs else "None detected")
                    st.markdown("**Core skills**")
                    skills = parsed.get("skills", [])
                    st.write(", ".join(skills) if skills else "None detected")
                with p2:
                    st.markdown("**Projects**")
                    projects = parsed.get("projects", [])
                    if projects:
                        for pr in projects:
                            summary = pr.get("summary", "")
                            st.markdown(
                                f"- **{pr.get('name', 'Project')}**"
                                + (f": {summary}" if summary else "")
                            )
                    else:
                        st.caption("None detected")
                    st.markdown("**Experience and internships**")
                    exp = parsed.get("experience", [])
                    if exp:
                        for ex in exp:
                            org = f" - {ex['organization']}" if ex.get("organization") else ""
                            st.markdown(f"- **{ex.get('role', 'Role')}**{org}")
                    else:
                        st.caption("None detected")

                certs = parsed.get("certifications", [])
                achs = parsed.get("achievements", [])
                if certs or achs:
                    st.space("small")
                    e1, e2 = st.columns(2)
                    with e1:
                        st.markdown("**Certifications**")
                        if certs:
                            for ct in certs:
                                st.markdown(f"- {ct}")
                        else:
                            st.caption("None detected")
                    with e2:
                        st.markdown("**Achievements**")
                        if achs:
                            for ac in achs:
                                st.markdown(f"- {ac}")
                        else:
                            st.caption("None detected")

            with st.container(border=True):
                st.subheader("Tailored interview questions")
                for idx, q in enumerate(cur.get("generated_questions", []), start=1):
                    st.markdown(
                        f"**{idx}.** {q['question']}  "
                        f"`{q.get('topic', 'Resume')}` - `{q.get('difficulty', 'intermediate')}`"
                    )

    with tab_review:
        try:
            opts = client.get_resume_options()
            role_options = list(opts.get("roles") or []) + ["Custom role..."]
            company_options = list(opts.get("companies") or []) + ["Custom company..."]
        except Exception:
            role_options = [
                "AI/ML Intern",
                "Machine Learning Engineer",
                "Generative AI / LLM Engineer",
                "Software Development Engineer (SDE)",
                "Software Developer",
                "Backend Engineer",
                "Full-Stack Developer",
                "Frontend Developer",
                "Data Scientist",
                "Data Analyst",
                "Cloud / DevOps Engineer",
                "QA / SDET",
                "Custom role...",
            ]
            company_options = [
                "General / Any company",
                "Apple",
                "Chubb",
                "Google",
                "Microsoft",
                "Amazon",
                "NVIDIA",
                "Meta",
                "Adobe",
                "Oracle",
                "Goldman Sachs",
                "JPMorgan Chase",
                "Custom company...",
            ]

        with st.container(border=True):
            st.subheader("Upload a resume or pick an existing one")
            ru1, ru2 = st.columns([3.5, 1.5], vertical_alignment="bottom")
            rev_upload = ru1.file_uploader(
                "Upload another resume to review (PDF, DOCX, TXT, or MD)",
                type=["pdf", "docx", "txt", "md"],
                key="rev_uploader",
            )
            with ru2:
                if st.button(
                    "Upload and select",
                    icon=":material/upload_file:",
                    disabled=rev_upload is None,
                    width="stretch",
                    key="rev_upload_btn",
                ):
                    with st.spinner("Parsing uploaded resume..."):
                        try:
                            new_rev_res = client.upload_resume(
                                filename=rev_upload.name, content=rev_upload.getvalue()
                            )
                            st.session_state["rev_resume_select"] = new_rev_res["resume_id"]
                            st.success(f"Uploaded and selected {new_rev_res['filename']}.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc), icon=":material/error:")

        resumes_rev = client.list_resumes()["resumes"]
        if not resumes_rev:
            st.info(
                "Upload a resume above (or load the sample resume in Resume analyzer) before running an ATS review.",
                icon=":material/info:",
            )
        else:
            rm_rev = {
                r["resume_id"]: f"{r['filename']} ({r['created_at'][:10]} · {r['resume_id'][-4:]})"
                for r in resumes_rev
            }
            with st.container(border=True):
                st.subheader("Target role and company")
                rv1, rv2, rv3 = st.columns([1.8, 1.5, 1.5], vertical_alignment="bottom")
                rev_resume_id = rv1.selectbox(
                    "Resume to review",
                    options=list(rm_rev.keys()),
                    format_func=lambda k: rm_rev[k],
                    key="rev_resume_select",
                )
                picked_role = rv2.selectbox(
                    "Target job role",
                    options=role_options,
                    key="rev_role_select",
                )
                picked_company = rv3.selectbox(
                    "Target company",
                    options=company_options,
                    key="rev_company_select",
                )

                cu1, cu2 = st.columns(2)
                custom_role = ""
                custom_company = ""
                if picked_role == "Custom role...":
                    custom_role = cu1.text_input(
                        "Enter custom job role",
                        placeholder="e.g. Applied Scientist Intern",
                        key="rev_custom_role",
                    )
                if picked_company == "Custom company...":
                    custom_company = cu2.text_input(
                        "Enter custom company",
                        placeholder="e.g. Qualcomm",
                        key="rev_custom_company",
                    )

                final_role = (custom_role.strip() if picked_role == "Custom role..." else picked_role)
                final_company = (
                    custom_company.strip() if picked_company == "Custom company..." else picked_company
                )

                jd_text = st.text_area(
                    "Job description (optional, recommended for exact ATS keyword matching)",
                    height=110,
                    placeholder="Paste the job posting requirements or responsibilities here...",
                    key="rev_jd_text",
                )
                run_rev_btn = st.button(
                    "Review resume and score ATS",
                    type="primary",
                    icon=":material/fact_check:",
                    disabled=not final_role or not final_company,
                    key="rev_run_btn",
                )
                st.caption(
                    "Click 'Review resume and score ATS' after changing the role, company, or resume to generate a new review."
                )

            if run_rev_btn:
                with st.spinner(f"Reviewing resume for {final_role} at {final_company}..."):
                    try:
                        created_rev = client.review_resume(
                            resume_id=rev_resume_id,
                            target_role=final_role,
                            target_company=final_company,
                            job_description=jd_text,
                        )
                        st.session_state["last_resume_review"] = created_rev
                        st.session_state["rev_history_select"] = created_rev["review_id"]
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc), icon=":material/error:")

            saved_reviews = client.list_resume_reviews(rev_resume_id)["reviews"]
            if saved_reviews:
                rev_map = {
                    rv["review_id"]: (
                        f"{rv['target_role']} at {rv['target_company']} "
                        f"({int(round(rv['ats_score']))}/100, {rv['created_at'][:10]})"
                    )
                    for rv in saved_reviews
                }
                if st.session_state.get("rev_history_select") not in rev_map:
                    st.session_state.pop("rev_history_select", None)
                sr1, sr2 = st.columns([4, 1], vertical_alignment="bottom")
                sel_rev_id = sr1.selectbox(
                    "Saved reviews for this resume",
                    options=list(rev_map.keys()),
                    format_func=lambda k: rev_map[k],
                    key="rev_history_select",
                )
                with sr2:
                    if st.button(
                        "Delete review",
                        icon=":material/delete:",
                        width="stretch",
                        key="rev_delete_btn",
                    ):
                        try:
                            client.delete_resume_review(sel_rev_id)
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc), icon=":material/error:")

                active_rev = next(rv for rv in saved_reviews if rv["review_id"] == sel_rev_id)
                if (
                    final_role
                    and final_company
                    and (
                        active_rev["target_role"] != final_role
                        or active_rev["target_company"] != final_company
                    )
                ):
                    st.info(
                        f"Showing saved review for **{active_rev['target_role']} at {active_rev['target_company']}**. "
                        f"Click **Review resume and score ATS** above to evaluate for **{final_role} at {final_company}**.",
                        icon=":material/info:",
                    )
                body = active_rev["review"]
                secs = body.get("sections", {})
                skills_sec = secs.get("technical_skills", {})
                proj_sec = secs.get("projects", {})
                struct_sec = secs.get("structure", {})
                kw_sec = secs.get("keyword_alignment", {})
                fit_sec = body.get("company_role_fit", {})

                if body.get("review_provider") == "offline_ats":
                    err_txt = body.get("review_error")
                    if err_txt:
                        msg = (
                            f"Groq review unavailable ({err_txt}). "
                            "Showing deterministic local ATS analysis. Try switching to another Groq model in Sidebar Settings (e.g. `openai/gpt-oss-20b` or `llama-3.1-8b-instant`) or retry after the quota resets."
                        )
                    else:
                        msg = "Showing deterministic local ATS analysis. Configure GROQ_API_KEY in Sidebar Settings for deeper AI feedback."
                    st.warning(msg, icon=":material/warning:")

                with st.container(border=True):
                    st.subheader(f"{active_rev['target_role']} at {active_rev['target_company']}")
                    rev_model_note = f" ({body['review_model']})" if body.get("review_model") else ""
                    st.caption(
                        f"Reviewer: {body.get('review_provider', 'unknown')}{rev_model_note}  |  "
                        f"Status: {active_rev['suitability_label']}"
                    )
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("ATS score", f"{int(round(active_rev['ats_score']))} / 100", border=True, height="stretch")
                    m2.metric(
                        "Suitability rating",
                        f"{active_rev['suitability_rating']:.1f} / 10",
                        border=True,
                        height="stretch",
                    )
                    m3.metric("Skills relevance", f"{skills_sec.get('score', 0)} / 100", border=True, height="stretch")
                    m4.metric("Projects relevance", f"{proj_sec.get('score', 0)} / 100", border=True, height="stretch")
                    st.progress(
                        max(0.0, min(1.0, float(active_rev["ats_score"]) / 100.0)),
                        text=f"Overall ATS suitability: {active_rev['suitability_label']} ({int(round(active_rev['ats_score']))}%)",
                    )
                    st.markdown(body.get("executive_summary", ""))

                sc_left, sc_right = st.columns(2, gap="medium")
                with sc_left:
                    with st.container(border=True, height="stretch"):
                        st.subheader(f"Technical skills ({skills_sec.get('score', 0)}/100)")
                        st.write(skills_sec.get("verdict", ""))
                        if skills_sec.get("matched"):
                            st.markdown("**Matched:** " + ", ".join(skills_sec["matched"]))
                        if skills_sec.get("missing"):
                            st.markdown("**Missing or worth building:** " + ", ".join(skills_sec["missing"]))
                        if skills_sec.get("to_deemphasize"):
                            st.caption("Lower priority for this role: " + ", ".join(skills_sec["to_deemphasize"]))
                        for tip in skills_sec.get("improvements", []):
                            st.markdown(f"- {tip}")

                with sc_right:
                    with st.container(border=True, height="stretch"):
                        st.subheader(f"Resume structure and ATS ({struct_sec.get('score', 0)}/100)")
                        st.write(struct_sec.get("verdict", ""))
                        for ok_item in struct_sec.get("strengths", []):
                            st.markdown(f"- :green[Good:] {ok_item}")
                        for issue in struct_sec.get("issues", []):
                            st.markdown(f"- :orange[Fix:] {issue}")
                        for tip in struct_sec.get("improvements", []):
                            st.caption(f"Suggestion: {tip}")

                with st.container(border=True):
                    st.subheader(f"Projects relevance ({proj_sec.get('score', 0)}/100)")
                    st.write(proj_sec.get("verdict", ""))
                    for pf in proj_sec.get("project_feedback", []):
                        rel = str(pf.get("relevance", "partial")).lower()
                        badge_color = "green" if rel == "relevant" else ("orange" if rel == "partial" else "red")
                        with st.container(border=True):
                            st.markdown(f"**{pf.get('name', 'Project')}**")
                            st.badge(f"Relevance: {rel.capitalize()}", color=badge_color)
                            st.write(pf.get("feedback", ""))
                            if pf.get("suggested_improvement"):
                                st.caption(f"Improvement: {pf['suggested_improvement']}")
                    for tip in proj_sec.get("improvements", []):
                        st.markdown(f"- {tip}")

                k_left, k_right = st.columns(2, gap="medium")
                with k_left:
                    with st.container(border=True, height="stretch"):
                        st.subheader(f"Keyword and JD alignment ({kw_sec.get('score', 0)}/100)")
                        st.write(kw_sec.get("verdict", ""))
                        if kw_sec.get("matched_keywords"):
                            st.markdown("**Found:** " + ", ".join(kw_sec["matched_keywords"]))
                        if kw_sec.get("missing_keywords"):
                            st.markdown("**Add naturally (if true):** " + ", ".join(kw_sec["missing_keywords"]))
                        for tip in kw_sec.get("improvements", []):
                            st.caption(tip)
                with k_right:
                    with st.container(border=True, height="stretch"):
                        st.subheader(f"Company fit: {active_rev['target_company']} ({fit_sec.get('score', 0)}/100)")
                        st.write(fit_sec.get("summary", ""))
                        for focus in fit_sec.get("focus_areas", []):
                            st.markdown(f"- {focus}")

                actions = body.get("priority_actions", [])
                if actions:
                    with st.container(border=True):
                        st.subheader("Prioritized action plan")
                        st.dataframe(
                            pd.DataFrame(actions).rename(
                                columns={"priority": "Priority", "area": "Area", "action": "Recommended change"}
                            ),
                            hide_index=True,
                            width="stretch",
                            alt="Prioritized resume improvements grouped by priority and section",
                        )

                rewrites = body.get("bullet_rewrites", [])
                if rewrites:
                    with st.container(border=True):
                        st.subheader("Suggested bullet rewrites")
                        for rw in rewrites:
                            with st.container(border=True):
                                st.caption("Before")
                                st.write(rw.get("before", ""))
                                st.caption("After")
                                st.markdown(f"**{rw.get('after', '')}**")
                                if rw.get("why"):
                                    st.caption(f"Why: {rw['why']}")

    with tab_jobs:
        with st.container(border=True):
            st.subheader("Upload a resume or pick an existing one")
            ju1, ju2 = st.columns([3.5, 1.5], vertical_alignment="bottom")
            j_upload = ju1.file_uploader(
                "Upload resume to match roles and live jobs (PDF, DOCX, TXT, or MD)",
                type=["pdf", "docx", "txt", "md"],
                key="jobs_uploader",
            )
            with ju2:
                if st.button(
                    "Upload and analyze",
                    icon=":material/upload_file:",
                    disabled=j_upload is None,
                    width="stretch",
                    key="jobs_upload_btn",
                ):
                    with st.spinner("Parsing resume for role matching..."):
                        try:
                            new_res = client.upload_resume(
                                filename=j_upload.name, content=j_upload.getvalue()
                            )
                            st.session_state["jobs_resume_select"] = new_res["resume_id"]
                            st.session_state["last_job_matches"] = None
                            st.success(f"Uploaded and analyzed {new_res['filename']}.")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc), icon=":material/error:")

        resumes_jobs = client.list_resumes()["resumes"]
        if not resumes_jobs:
            st.caption("Upload a resume above (or load the sample resume in Resume analyzer) to discover suitable roles and live job openings.")
        else:
            rm_jobs = {
                r["resume_id"]: f"{r['filename']} ({r['created_at'][:10]} · {r['resume_id'][-4:]})"
                for r in resumes_jobs
            }
            with st.container(border=True):
                jc1, jc2, jc3, jc4 = st.columns([2.2, 1.3, 1.6, 1.7], vertical_alignment="bottom")
                job_resume_id = jc1.selectbox(
                    "Resume",
                    options=list(rm_jobs.keys()),
                    format_func=lambda k: rm_jobs[k],
                    key="jobs_resume_select",
                )
                pref_level = jc2.selectbox(
                    "Level",
                    options=["any", "intern", "entry", "mid"],
                    format_func=lambda lv: {
                        "any": "Auto-detect",
                        "intern": "Intern / Student",
                        "entry": "Fresher / Entry-level",
                        "mid": "Mid-level",
                    }[lv],
                    key="jobs_level",
                )
                pref_loc = jc3.text_input(
                    "Preferred location",
                    value="India",
                    placeholder="e.g. India, Remote, Hyderabad, Bengaluru",
                    key="jobs_location",
                )
                target_comp_raw = jc4.text_input(
                    "Target companies (optional)",
                    placeholder="e.g. Apple, Chubb, Google",
                    key="jobs_target_companies",
                )
                jf1, jf2 = st.columns([2.0, 2.2], vertical_alignment="bottom")
                min_match = jf1.slider(
                    "Minimum relevance (%)",
                    20,
                    80,
                    30,
                    5,
                    key="jobs_min_match",
                )
                use_web = jf2.toggle(
                    "Live web search (Glassdoor, LinkedIn, Naukri, company sites)",
                    value=True,
                    help="Runs focused Groq browser_search queries across Glassdoor, LinkedIn, Naukri, Internshala, and official career sites (verified URLs only).",
                    key="jobs_use_web",
                )
                find_jobs_btn = st.button(
                    "Get Top 10 job profiles and active applications",
                    type="primary",
                    icon=":material/work_outline:",
                    width="stretch",
                    key="jobs_find_btn",
                )

            if find_jobs_btn:
                target_list = [c.strip() for c in target_comp_raw.split(",") if c.strip()] or None
                with st.spinner("Ranking Top 10 job profiles and searching Glassdoor, web, and ATS boards..."):
                    try:
                        match_res = client.match_resume_jobs(
                            resume_id=job_resume_id,
                            preferred_level=pref_level,
                            preferred_location=pref_loc,
                            target_companies=target_list,
                            include_web_search=use_web,
                            max_age_days=0,
                            min_match_score=int(min_match),
                            limit=24,
                        )
                        st.session_state["last_job_matches"] = match_res
                    except Exception as exc:
                        st.error(str(exc), icon=":material/error:")

            job_data = st.session_state.get("last_job_matches")
            if job_data and job_data.get("resume_id") == job_resume_id:
                with st.container(border=True):
                    st.subheader("Top 10 matching job profiles")
                    st.caption(
                        f"Level: {job_data.get('inferred_level', 'entry')}  |  "
                        f"Scanned {job_data.get('live_jobs_total_scanned', 0)} active listings from "
                        f"{len(job_data.get('active_sources', []))} source(s)"
                    )
                    st.markdown(job_data.get("profile_summary", ""))

                    for rank_idx, rec in enumerate(job_data.get("recommended_roles", []), start=1):
                        with st.container(border=True):
                            rl, rr = st.columns([4, 1], vertical_alignment="center")
                            rl.markdown(f"**{rank_idx}. {rec['role']}**")
                            rr.badge(
                                f"{rec['match_score']}% match",
                                color="green" if rec["match_score"] >= 65 else ("blue" if rec["match_score"] >= 45 else "orange"),
                            )
                            st.progress(
                                max(0.0, min(1.0, float(rec["match_score"]) / 100.0)),
                                text=f"Level: {str(rec.get('level', 'entry')).capitalize()}  |  {rec.get('why_it_fits', '')}",
                            )
                            if rec.get("matched_skills"):
                                st.caption("Matched skills: " + ", ".join(rec["matched_skills"]))
                            if rec.get("missing_skills"):
                                st.caption("Skills to strengthen: " + ", ".join(rec["missing_skills"]))
                            role_links = rec.get("search_links") or {}
                            if role_links:
                                link_row = st.container(horizontal=True, gap="xxsmall")
                                for plat, p_url in role_links.items():
                                    link_row.link_button(
                                        plat,
                                        url=p_url,
                                        icon=":material/open_in_new:",
                                    )

                live_jobs = job_data.get("live_jobs", [])
                fa = job_data.get("filters_applied", {})
                with st.container(border=True):
                    st.subheader("Active matching job applications")
                    st.caption(
                        f"Filters: Level = {fa.get('level', 'auto')}  |  "
                        f"Location = {fa.get('location', 'Any')}  |  "
                        f"Min match = {fa.get('min_match_score', 30)}%"
                    )
                    if not live_jobs:
                        st.info(
                            "No direct ATS/web postings passed the relevance filter right now. "
                            "Use the direct **Glassdoor / LinkedIn / Naukri / Internshala** buttons on each of the Top 10 job profiles above "
                            "(or ensure `GROQ_API_KEY` is configured and **Live web search** is enabled).",
                            icon=":material/info:",
                        )
                    else:
                        role_filter_opts = ["All matched roles"] + sorted(
                            {j["matched_role"] for j in live_jobs}
                        )
                        role_filter = st.selectbox(
                            "Filter openings by role",
                            options=role_filter_opts,
                            key="jobs_role_filter",
                        )
                        shown_jobs = (
                            live_jobs
                            if role_filter == "All matched roles"
                            else [j for j in live_jobs if j["matched_role"] == role_filter]
                        )
                        for j in shown_jobs:
                            with st.container(border=True):
                                jl, jr = st.columns([4.2, 1.3], vertical_alignment="center")
                                with jl:
                                    st.markdown(f"**{j['title']}** - {j['company']}")
                                    meta_parts = [j.get("location") or "See posting", f"Role: {j['matched_role']}"]
                                    if j.get("posted_at"):
                                        meta_parts.append(f"Updated: {j['posted_at']}")
                                    st.caption("  |  ".join(meta_parts))
                                    b_row = st.container(horizontal=True, gap="xxsmall")
                                    b_row.badge(
                                        j.get("status", "Active"),
                                        color="green",
                                        icon=":material/check_circle:",
                                    )
                                    b_row.badge(
                                        f"{j['match_score']}% match",
                                        color="green" if j["match_score"] >= 65 else "blue",
                                    )
                                    src_label = "Direct ATS application" if j.get("source_type") == "live_ats" else "Verified web search"
                                    st.caption(f"Source: {j.get('source', '')} ({src_label})")
                                    if j.get("matched_skills"):
                                        st.caption("Matched resume skills: " + ", ".join(j["matched_skills"]))
                                with jr:
                                    st.link_button(
                                        "Apply",
                                        url=j["url"],
                                        icon=":material/open_in_new:",
                                        width="stretch",
                                    )

                portal_links = job_data.get("portal_search_links", [])
                if portal_links:
                    with st.container(border=True):
                        st.subheader("Search directly on live job boards and company portals")
                        st.caption(
                            "Pre-filled search links across Glassdoor, LinkedIn, Naukri, Internshala, and company portals (Apple, Chubb, Google, Microsoft, Amazon, NVIDIA, etc.)."
                        )
                        company_links = [lk for lk in portal_links if lk["platform"].endswith("Careers")]
                        board_links = [lk for lk in portal_links if not lk["platform"].endswith("Careers")]

                        if company_links:
                            st.markdown("**Company career portals**")
                            c_cols = st.columns(2)
                            for i, lk in enumerate(company_links):
                                c_cols[i % 2].link_button(
                                    lk["label"],
                                    url=lk["url"],
                                    icon=":material/open_in_new:",
                                    width="stretch",
                                )
                        if board_links:
                            st.space("small")
                            st.markdown("**Job boards**")
                            b_cols = st.columns(2)
                            for i, lk in enumerate(board_links):
                                b_cols[i % 2].link_button(
                                    lk["label"],
                                    url=lk["url"],
                                    icon=":material/open_in_new:",
                                    width="stretch",
                                )

    with tab_mock:
        resumes = client.list_resumes()["resumes"]
        with st.container(border=True):
            mc1, mc2, mc3, mc4, mc5 = st.columns([1.4, 1.8, 1.4, 1, 1.5], vertical_alignment="bottom")
            m_mode = mc1.selectbox(
                "Mode",
                ["subject", "resume"],
                format_func=lambda m: m.capitalize(),
                key="mock_mode",
            )
            m_subject = None
            m_resume_id = None
            if m_mode == "subject":
                m_subject = mc2.selectbox("Subject", subjects, key="mock_subject")
            elif resumes:
                rm = {r["resume_id"]: r["filename"] for r in resumes}
                m_resume_id = mc2.selectbox(
                    "Resume",
                    options=list(rm.keys()),
                    format_func=lambda k: rm[k],
                    key="mock_resume",
                )
            else:
                mc2.text_input("Resume", value="No resume available", disabled=True, key="mock_no_res")

            m_diff = mc3.selectbox(
                "Difficulty",
                DIFFICULTY_LEVELS,
                index=1,
                format_func=lambda d: d.capitalize(),
                key="mock_diff",
            )
            m_count = mc4.number_input("Questions", 1, 8, 3, key="mock_count")
            with mc5:
                if st.button(
                    "Start session",
                    type="primary",
                    disabled=(m_mode == "resume" and not m_resume_id),
                    width="stretch",
                    key="mock_start_btn",
                ):
                    try:
                        interview = client.start_mock_interview(
                            mode=m_mode,
                            subject=m_subject,
                            resume_id=m_resume_id,
                            difficulty=m_diff,
                            num_questions=int(m_count),
                        )
                        st.session_state["active_interview_id"] = interview["interview_id"]
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc), icon=":material/error:")

        active_iid = st.session_state["active_interview_id"]
        if active_iid:
            try:
                iv = client.get_mock_interview(active_iid)
            except Exception:
                iv = None
                st.session_state["active_interview_id"] = None

            if iv:
                st.space("small")
                st.caption(
                    f"Session `{iv['interview_id']}`  |  Mode: {iv['mode']}  |  Status: {iv['status']}"
                )
                for turn in iv["turns"]:
                    status_text = (
                        f"Score {turn['overall_score']}/10"
                        if turn["overall_score"] is not None
                        else "Pending"
                    )
                    with st.expander(
                        f"Question {turn['question_index'] + 1} - {turn['topic']} "
                        f"({turn['difficulty']})  |  {status_text}",
                        expanded=(turn["user_answer"] is None),
                    ):
                        st.markdown(f"**{turn['question_text']}**")
                        if turn["user_answer"] is None:
                            ans = st.text_area(
                                "Your answer",
                                key=f"ans_{turn['turn_id']}",
                                height=130,
                                placeholder="Structure: definition, mechanism, example, and trade-offs.",
                            )
                            if st.button(
                                "Submit and evaluate",
                                type="primary",
                                key=f"sub_{turn['turn_id']}",
                            ):
                                if ans.strip():
                                    with st.spinner("Evaluating answer..."):
                                        try:
                                            client.submit_mock_answer(
                                                interview_id=iv["interview_id"],
                                                turn_id=turn["turn_id"],
                                                user_answer=ans,
                                            )
                                            st.rerun()
                                        except Exception as exc:
                                            st.error(str(exc), icon=":material/error:")
                                else:
                                    st.warning("Enter an answer before submitting.")
                        else:
                            st.write(f"**Your answer:** {turn['user_answer']}")
                            s1, s2, s3, s4 = st.columns(4)
                            s1.metric("Overall", f"{turn['overall_score']}/10", border=True)
                            s2.metric("Correctness", f"{turn['correctness_score']}/10", border=True)
                            s3.metric("Completeness", f"{turn['completeness_score']}/10", border=True)
                            s4.metric("Clarity", f"{turn['clarity_score']}/10", border=True)
                            st.write(turn["feedback"])
                            if turn.get("strengths"):
                                st.success("Strengths: " + " | ".join(turn["strengths"]))
                            if turn.get("gaps"):
                                st.warning("Gaps: " + " | ".join(turn["gaps"]))
                            if turn.get("ideal_answer_hint"):
                                st.caption(f"Ideal answer outline: {turn['ideal_answer_hint']}")

                if iv["status"] == "completed":
                    with st.container(border=True):
                        st.success(
                            f"Overall score: {iv['overall_score']}/10 "
                            f"(Correctness {iv['correctness_avg']}, "
                            f"Completeness {iv['completeness_avg']}, "
                            f"Clarity {iv['clarity_avg']})",
                            title="Interview completed",
                            icon=":material/check_circle:",
                        )
                        if iv.get("weak_areas"):
                            st.warning("Weak areas: " + ", ".join(iv["weak_areas"]))
                        st.markdown("**Recommended next steps**")
                        for rec in iv.get("recommendations", []):
                            st.markdown(f"- {rec}")

    with tab_prog:
        prog = client.mock_progress()
        p1, p2, p3 = st.columns(3)
        p1.metric("Total sessions", prog["total_interviews"], border=True, height="stretch")
        p2.metric("Completed sessions", prog["completed_interviews"], border=True, height="stretch")
        p3.metric("Average score", f"{prog['average_overall_score']} / 10", border=True, height="stretch")

        if prog["trend"]:
            df_trend = pd.DataFrame(prog["trend"])
            with st.container(border=True):
                st.subheader("Score progression over time")
                st.line_chart(
                    df_trend.set_index("created_at")[
                        ["overall_score", "correctness_avg", "completeness_avg", "clarity_avg"]
                    ],
                    height=260,
                    alt="Mock interview scores across sessions for overall, correctness, completeness, and clarity",
                )
                st.dataframe(
                    df_trend,
                    hide_index=True,
                    width="stretch",
                    alt="Completed mock interview history with rubric average scores",
                )
        else:
            st.caption("No completed mock interviews recorded yet.")

# ------------------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------------------
elif page == "Evaluation":
    page_header(
        "Evaluation",
        "Benchmark Precision@K, Recall@K, MRR, latency, faithfulness, and answer relevancy across retrieval modes.",
    )

    with st.container(border=True):
        c1, c2 = st.columns([3.5, 1], vertical_alignment="bottom")
        run_name = c1.text_input("Benchmark name", value="Vector vs hybrid comparison", key="eval_name")
        eval_k = c2.number_input("Top-K", 1, 10, 5, key="eval_k")
        selected_modes = st.pills(
            "Retrieval modes to compare",
            options=["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_rerank"],
            default=["vector_only", "bm25_only", "hybrid_rrf", "hybrid_rrf_rerank"],
            selection_mode="multi",
            format_func=lambda m: SHORT_MODE_LABELS[m],
            key="eval_modes",
        )
        o1, o2, o3 = st.columns([2, 2.5, 1.3], vertical_alignment="bottom")
        inc_rag = o1.checkbox("Include faithfulness and answer relevancy", value=True, key="eval_inc_rag")
        use_ragas = o2.checkbox(
            "Use RAGAS library (requires requirements-eval.txt and GROQ_API_KEY)",
            value=False,
            key="eval_use_ragas",
        )
        run_eval_btn = o3.button(
            "Run benchmark",
            type="primary",
            icon=":material/play_arrow:",
            disabled=not selected_modes,
            width="stretch",
            key="eval_run_btn",
        )

        if run_eval_btn:
            with st.spinner("Running retrieval and generation benchmark..."):
                try:
                    res = client.run_evaluation(
                        name=run_name,
                        top_k=int(eval_k),
                        modes=list(selected_modes),
                        include_rag_quality=inc_rag,
                        use_ragas=use_ragas,
                    )
                    st.success(f"Completed evaluation run `{res['run_id']}`.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc), icon=":material/error:")

    runs = client.list_evaluation_runs()["runs"]
    if not runs:
        st.caption("No benchmark runs saved yet. Click Run benchmark above to create your first comparison.")
    else:
        run_map = {
            r["run_id"]: f"{r['name']} (Top-{r['top_k']}) - {r['created_at'][:19]}"
            for r in runs
        }
        sel_run_id = st.selectbox(
            "Saved benchmark runs",
            list(run_map.keys()),
            format_func=lambda k: run_map[k],
            key="eval_run_select",
        )
        run = next(r for r in runs if r["run_id"] == sel_run_id)

        rows = [
            {
                "Mode": SHORT_MODE_LABELS.get(mode, mode),
                "Cases": vals["evaluated_cases"],
                "Precision@K": vals["precision_at_k"],
                "Recall@K": vals["recall_at_k"],
                "MRR": vals["mrr"],
                "Faithfulness": vals.get("faithfulness"),
                "Answer relevancy": vals.get("answer_relevancy"),
                "Avg latency (ms)": vals["latency"]["avg_ms"],
                "P95 latency (ms)": vals["latency"]["p95_ms"],
            }
            for mode, vals in run["summary"].items()
        ]
        df_sum = pd.DataFrame(rows)
        with st.container(border=True):
            st.subheader("Summary metrics")
            st.dataframe(
                df_sum,
                hide_index=True,
                width="stretch",
                alt="Benchmark summary metrics comparing retrieval modes on accuracy, faithfulness, and latency",
            )

        ch1, ch2 = st.columns(2, gap="medium")
        with ch1:
            with st.container(border=True, height="stretch"):
                st.subheader("Retrieval quality")
                st.bar_chart(
                    df_sum.set_index("Mode")[["Precision@K", "Recall@K", "MRR"]],
                    height=260,
                    alt="Precision@K, Recall@K, and MRR comparison across retrieval modes",
                )
        with ch2:
            with st.container(border=True, height="stretch"):
                st.subheader("Latency comparison (ms)")
                st.bar_chart(
                    df_sum.set_index("Mode")[["Avg latency (ms)", "P95 latency (ms)"]],
                    height=260,
                    alt="Average and P95 retrieval latency in milliseconds across retrieval modes",
                )

        with st.expander("Per-query results", icon=":material/table_rows:"):
            st.dataframe(
                pd.DataFrame(run["details"]),
                hide_index=True,
                width="stretch",
                alt="Per-query retrieval and quality metrics from the selected benchmark run",
            )
