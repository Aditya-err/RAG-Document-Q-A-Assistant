"""
app.py — Document Intelligence
Modern dark SaaS Streamlit interface for the RAG Document Q&A pipeline.
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import requests as _req
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

st.set_page_config(
    page_title="Document Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

if not st.session_state.get("_env_loaded"):
    load_dotenv(os.path.join(APP_DIR, ".env"))
    st.session_state["_env_loaded"] = True

from pipeline_client import RAGPipelineClient

_THEMES = {
    "dark": {
        "bg": "#0B0F14",
        "sb": "#10161F",
        "card": "#151C26",
        "surf": "#1B2430",
        "surf_h": "#222D3D",
        "bdr": "#263244",
        "txt": "#F1F5F9",
        "txt2": "#94A3B8",
        "txt3": "#64748B",
        "green": "#10B981",
        "cyan": "#38BDF8",
        "shadow": "0 1px 2px rgba(0, 0, 0, 0.28)",
    },
    "light": {
        "bg": "#F5F4F0",
        "sb": "#EAE8E1",
        "card": "#FFFFFF",
        "surf": "#EFECE6",
        "surf_h": "#E4E0D6",
        "bdr": "#D8D3C7",
        "txt": "#1F2937",
        "txt2": "#4B5563",
        "txt3": "#6B7280",
        "green": "#10B981",
        "cyan": "#0284C7",
        "shadow": "0 1px 2px rgba(15, 23, 42, 0.06)",
    },
}

_qp_theme = st.query_params.get("theme", "dark")
_initial_theme = _qp_theme if _qp_theme in _THEMES else "dark"

# ── Session state ─────────────────────────────────────────────────────────────
_DEFAULTS = {
    "chat_history": [],
    "messages": [],
    "view": "chat",
    "_pending_msg": None,
    "api_key": os.environ.get("OPENROUTER_API_KEY") or os.environ.get("ANTHROPIC_API_KEY", ""),
    "llm_provider": "openrouter",
    "llm_model": "meta-llama/llama-3.1-8b-instruct",
    "top_k": 4,
    "similarity_threshold": 0.15,
    "temperature": 0.2,
    "chunk_size": 1000,
    "chunk_overlap": 150,
    "applied_chunk_size": 1000,
    "applied_chunk_overlap": 150,
    "dev_mode": False,
    "theme": _initial_theme,
    "conversations": {},
    "active_conv_id": None,
    "conv_counter": 0,
    "last_trace": None,
    "confirm_clear_kb": False,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

if st.query_params.get("theme") != st.session_state.theme:
    st.query_params["theme"] = st.session_state.theme


# ── Pipeline singleton ────────────────────────────────────────────────────────
def get_pipeline() -> RAGPipelineClient:
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = RAGPipelineClient("http://localhost:8000")
    p = st.session_state.rag_pipeline
    p.set_api_key(st.session_state.api_key or "")
    p.config.llm_provider = st.session_state.llm_provider
    p.config.llm_model = st.session_state.llm_model
    p.config.top_k = st.session_state.top_k
    p.config.similarity_threshold = st.session_state.similarity_threshold
    p.config.temperature = st.session_state.temperature
    p.config.chunk_size = st.session_state.chunk_size
    p.config.chunk_overlap = st.session_state.chunk_overlap
    return p


@st.cache_data(ttl=30)
def cached_list_documents():
    return get_pipeline().list_documents()


@st.cache_data(ttl=30)
def cached_stats() -> dict:
    return get_pipeline().stats()


@st.cache_data(ttl=30)
def check_health() -> bool:
    return get_pipeline().check_health()


def _invalidate_kb_caches() -> None:
    """Clear cached document/stats/health data after KB mutations."""
    cached_list_documents.clear()
    cached_stats.clear()
    check_health.clear()


# ── Conversation helpers ──────────────────────────────────────────────────────
def _new_conv():
    st.session_state.conv_counter += 1
    cid = f"c{st.session_state.conv_counter}"
    st.session_state.conversations[cid] = {
        "title": "New chat",
        "messages": [],
        "chat_history": [],
        "ts": datetime.now().isoformat(),
    }
    st.session_state.active_conv_id = cid
    st.session_state.messages = []
    st.session_state.chat_history = []
    st.session_state.last_trace = None
    st.session_state.view = "chat"


def _save():
    cid = st.session_state.active_conv_id
    if cid and cid in st.session_state.conversations:
        conv = st.session_state.conversations[cid]
        conv["messages"] = list(st.session_state.messages)
        conv["chat_history"] = list(st.session_state.chat_history)
        if conv["title"] == "New chat" and st.session_state.messages:
            for m in st.session_state.messages:
                if m["role"] == "user":
                    conv["title"] = m["content"][:32] + ("…" if len(m["content"]) > 32 else "")
                    break
        conv["ts"] = datetime.now().isoformat()


def _load(cid):
    _save()
    c = st.session_state.conversations[cid]
    st.session_state.active_conv_id = cid
    st.session_state.messages = list(c["messages"])
    st.session_state.chat_history = list(c["chat_history"])
    st.session_state.view = "chat"


def _del(cid):
    st.session_state.conversations.pop(cid, None)
    if st.session_state.active_conv_id == cid:
        st.session_state.active_conv_id = None
        st.session_state.messages = []
        st.session_state.chat_history = []


def _trace_to_dict(trace) -> dict:
    """Convert FullTrace dataclass into a plain dict for session storage."""
    if not trace:
        return {}
    rt = trace.retrieval_trace
    gt = trace.generation_trace
    return {
        "query": trace.query,
        "context_text": trace.context_text,
        "time_query_embedding": trace.time_query_embedding,
        "time_retrieval": trace.time_retrieval,
        "time_context_building": trace.time_context_building,
        "time_llm_generation": trace.time_llm_generation,
        "time_total": trace.time_total,
        "retrieval": {
            "top_k_requested": rt.top_k_requested,
            "num_results_returned": rt.num_results_returned,
            "num_candidates_in_store": rt.num_candidates_in_store,
            "query_embedding_dim": rt.query_embedding_dim,
            "query_embedding_norm": rt.query_embedding_norm,
        } if rt else {},
        "generation": {
            "provider": getattr(gt, "provider", ""),
            "model": gt.model,
            "temperature": gt.temperature,
            "max_tokens": gt.max_tokens,
            "num_history_turns": gt.num_history_turns,
            "context_char_count": gt.context_char_count,
        } if gt else {},
    }


def render_rag_trace(trace_data: dict, sources: list, msg_key: str) -> None:
    """Render the Developer Mode RAG Trace panel for one assistant message."""
    if not trace_data:
        return

    with st.expander("🛠️ RAG Trace (Developer Mode)", expanded=False):
        st.markdown("**⏱️ Pipeline Timings (ms)**")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Embedding", f"{trace_data.get('time_query_embedding', 0.0) * 1000:.1f} ms")
        c2.metric("Retrieval", f"{trace_data.get('time_retrieval', 0.0) * 1000:.1f} ms")
        c3.metric("Context", f"{trace_data.get('time_context_building', 0.0) * 1000:.1f} ms")
        c4.metric("LLM Gen", f"{trace_data.get('time_llm_generation', 0.0) * 1000:.1f} ms")
        c5.metric("Total", f"{trace_data.get('time_total', 0.0) * 1000:.1f} ms")

        rt = trace_data.get("retrieval", {})
        if rt:
            st.markdown("**🔍 Retrieval Summary**")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Requested Top-K", rt.get("top_k_requested", 0))
            r2.metric("Chunks Retrieved", rt.get("num_results_returned", 0))
            r3.metric("Store Candidates", rt.get("num_candidates_in_store", 0))
            r4.metric("Embedding Dim", rt.get("query_embedding_dim", 0))

        with st.expander(f"📦 Retrieved Chunks ({len(sources)})", expanded=False):
            if not sources:
                st.caption("No chunks met the similarity threshold.")
            else:
                for i, s in enumerate(sources, start=1):
                    doc_name = s.get("document_name", "Unknown")
                    page = s.get("page_number")
                    page_label = f"Page {page}" if page is not None else "No page"
                    score = s.get("score", 0.0)
                    st.markdown(f"**#{i} · `{doc_name}`** ({page_label}) — Similarity: `{score:.4f}`")
                    st.text_area(
                        f"Chunk {i}",
                        value=s.get("text", ""),
                        height=110,
                        disabled=True,
                        label_visibility="collapsed",
                        key=f"trace_chk_{msg_key}_{i}",
                    )

        ctx_text = trace_data.get("context_text", "")
        with st.expander(f"📄 Context Inspector ({len(ctx_text):,} chars)", expanded=False):
            if ctx_text:
                st.code(ctx_text, language="text")
            else:
                st.caption("Empty context (no relevant chunks were passed to the LLM).")

        gt = trace_data.get("generation", {})
        if gt:
            st.markdown("**🤖 Generation Details**")
            g1, g2, g3, g4 = st.columns(4)
            g1.caption(f"**Provider:** `{gt.get('provider') or 'n/a'}`")
            g2.caption(f"**Model:** `{gt.get('model') or 'n/a'}`")
            g3.caption(f"**Temperature:** `{gt.get('temperature', 0.0)}`")
            g4.caption(f"**History Turns:** `{gt.get('num_history_turns', 0)}`")


def _render_sources(sources: list) -> None:
    """Render clean, expandable source citations with page numbers and similarity scores."""
    if not sources:
        return
    with st.expander(f"📚 Sources · {len(sources)}", expanded=False):
        for s in sources:
            doc_name = s.get("document_name", "Unknown")
            page = s.get("page_number")
            pg = f" · p.{page}" if page is not None else ""
            score = s.get("score")
            score_badge = (
                f'<span class="score-badge">sim {score:.3f}</span>'
                if score is not None
                else ""
            )
            snippet = s.get("text", "")[:280].replace("<", "&lt;").replace(">", "&gt;")
            ellipsis = "…" if len(s.get("text", "")) > 280 else ""
            st.markdown(
                f'<div class="src-card">'
                f'<div class="src-doc">📄 {doc_name}{pg} {score_badge}</div>'
                f'<div class="src-txt">{snippet}{ellipsis}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def _render_copy_button(text: str, theme: dict) -> None:
    """Render an inline Copy button with a genuine browser user gesture."""
    safe_js_text = json.dumps(text)
    txt2 = theme["txt2"]
    txt = theme["txt"]
    surf = theme["surf"]
    green = theme["green"]
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <body style="margin:0;padding:0;overflow:hidden;background:transparent;display:flex;align-items:center;height:30px;">
        <button id="cp-btn" type="button" title="Copy response" style="
            background:transparent;border:none;border-radius:6px;height:28px;padding:0 8px;
            color:{txt2};cursor:pointer;font-family:Inter,sans-serif;font-size:13px;
            display:inline-flex;align-items:center;gap:4px;transition:background .15s,color .15s;">
            📋 <span>Copy</span>
        </button>
        <script>
        const btn = document.getElementById('cp-btn');
        const text = {safe_js_text};
        btn.addEventListener('mouseenter', () => {{ btn.style.background = '{surf}'; btn.style.color = '{txt}'; }});
        btn.addEventListener('mouseleave', () => {{ btn.style.background = 'transparent'; if (!btn.dataset.state) btn.style.color = '{txt2}'; }});
        function fallbackCopy(t) {{
            const ta = document.createElement('textarea');
            ta.value = t;
            ta.setAttribute('readonly', '');
            ta.style.position = 'fixed';
            ta.style.opacity = '0';
            document.body.appendChild(ta);
            ta.select();
            let ok = false;
            try {{ ok = document.execCommand('copy'); }} catch (e) {{ ok = false; }}
            document.body.removeChild(ta);
            return ok;
        }}
        function showResult(ok) {{
            btn.dataset.state = ok ? 'ok' : 'err';
            btn.style.color = ok ? '{green}' : '#EF4444';
            btn.innerHTML = ok ? '✓ <span>Copied</span>' : '✗ <span>Failed</span>';
            setTimeout(() => {{
                delete btn.dataset.state;
                btn.style.color = '{txt2}';
                btn.innerHTML = '📋 <span>Copy</span>';
            }}, 1800);
        }}
        btn.addEventListener('click', async () => {{
            if (navigator.clipboard && navigator.clipboard.writeText) {{
                try {{
                    await navigator.clipboard.writeText(text);
                    showResult(true);
                    return;
                }} catch (e) {{}}
            }}
            showResult(fallbackCopy(text));
        }});
        </script>
        </body>
        </html>
        """,
        height=30,
    )


def _regenerate_from_index(assistant_idx: int) -> None:
    """Trim conversation back to the user prompt before `assistant_idx` and re-queue it."""
    if assistant_idx <= 0 or assistant_idx >= len(st.session_state.messages):
        return
    prev_user_idx = assistant_idx - 1
    if st.session_state.messages[prev_user_idx].get("role") != "user":
        return
    prompt = st.session_state.messages[prev_user_idx]["content"]
    st.session_state.messages = st.session_state.messages[:prev_user_idx]
    st.session_state.chat_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
    ]
    _save()
    st.session_state._pending_msg = prompt
    st.rerun()


@st.fragment
def _render_message_actions(msg_idx: int) -> None:
    """Aligned Like / Dislike / Regenerate / Copy actions for an assistant message."""
    if msg_idx < 0 or msg_idx >= len(st.session_state.messages):
        return
    msg = st.session_state.messages[msg_idx]
    mid = msg.get("id", str(msg_idx))
    fb = msg.get("feedback")
    theme = _THEMES[st.session_state.theme]

    a1, a2, a3, a4, _ = st.columns([0.07, 0.07, 0.07, 0.16, 0.63], vertical_alignment="center")
    with a1:
        if st.button(
            "👍" if fb == "like" else "👍🏻",
            key=f"lk_{mid}",
            type="tertiary",
            help="Helpful",
        ):
            msg["feedback"] = None if fb == "like" else "like"
            _save()
            st.toast("Marked helpful" if msg["feedback"] == "like" else "Feedback cleared")
            st.rerun(scope="fragment")
    with a2:
        if st.button(
            "👎" if fb == "dislike" else "👎🏻",
            key=f"dl_{mid}",
            type="tertiary",
            help="Not helpful",
        ):
            msg["feedback"] = None if fb == "dislike" else "dislike"
            _save()
            st.toast("Feedback recorded" if msg["feedback"] == "dislike" else "Feedback cleared")
            st.rerun(scope="fragment")
    with a3:
        if st.button("🔄", key=f"rg_{mid}", type="tertiary", help="Regenerate answer"):
            _regenerate_from_index(msg_idx)
    with a4:
        _render_copy_button(msg.get("content", ""), theme)


def _handle_uploads(uploads) -> None:
    """Ingest uploaded files and refresh cached document list."""
    if not uploads:
        return
    pipe = get_pipeline()
    with st.spinner("Indexing documents…"):
        errs = []
        uploaded_ok = 0
        for f in uploads:
            res = pipe.ingest_file(f.getvalue(), f.name)
            if res.success:
                uploaded_ok += 1
            else:
                errs.append(f"{f.name} ({res.error})" if res.error else f.name)
    if uploaded_ok > 0:
        _invalidate_kb_caches()
        st.toast(f"Added {uploaded_ok} document(s) to Document Library!", icon="📄")
    if errs:
        st.error("Failed: " + ", ".join(errs))
    else:
        st.success(f"Indexed {uploaded_ok} document(s) into Document Library!")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CSS — Dynamic Light / Dark AI SaaS Theme
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
_T = _THEMES[st.session_state.theme]
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
    --bg:     {_T["bg"]};
    --sb:     {_T["sb"]};
    --card:   {_T["card"]};
    --surf:   {_T["surf"]};
    --surf-h: {_T["surf_h"]};
    --bdr:    {_T["bdr"]};
    --txt:    {_T["txt"]};
    --txt2:   {_T["txt2"]};
    --txt3:   {_T["txt3"]};
    --green:  {_T["green"]};
    --cyan:   {_T["cyan"]};
    --shadow: {_T["shadow"]};
}}

#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stToolbarActions"] {{ display:none !important; }}
[data-testid="stHeader"] {{
    background:transparent !important;
    z-index:999 !important;
}}
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"] {{
    visibility:visible !important;
    opacity:1 !important;
    color:var(--txt) !important;
}}
[data-testid="stExpandSidebarButton"] button,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button {{
    color:var(--txt) !important;
    background:var(--card) !important;
    border:1px solid var(--bdr) !important;
    border-radius:8px !important;
}}
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="collapsedControl"] svg {{
    fill:var(--txt) !important;
    color:var(--txt) !important;
}}

[data-testid="stSidebar"] {{
    background:var(--sb) !important;
    border-right:1px solid var(--bdr) !important;
}}
[data-testid="stSidebarContent"] {{
    padding:16px 12px !important;
    overflow-x:hidden !important;
}}

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stBottom"], [data-testid="stBottom"] > div {{
    background:var(--bg) !important;
    color:var(--txt) !important;
    font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif !important;
}}

p, span, label, h1, h2, h3, h4, li {{
    color:var(--txt);
}}
[data-testid="stCaptionContainer"] p,
[data-testid="stMetricLabel"] p {{
    color:var(--txt2) !important;
}}
[data-testid="stMetricValue"] {{
    color:var(--txt) !important;
}}

.main .block-container {{
    max-width:860px !important;
    margin:0 auto !important;
    padding:1.75rem 1.25rem 3rem 1.25rem !important;
}}

hr {{
    border-color:var(--bdr) !important;
    margin:14px 0 !important;
}}

/* ── Chat messages, composer & buttons ── */
[data-testid="stChatMessage"] {{
    background:transparent !important;
    border:none !important;
    padding:0.85rem 0 !important;
}}
[data-testid="stChatMessageAvatarUser"] {{ background:var(--surf) !important; border:1px solid var(--bdr) !important; color:var(--txt) !important; }}
[data-testid="stChatMessageAvatarAssistant"] {{ background:var(--green) !important; color:#FFFFFF !important; }}

[data-testid="stChatInput"],
[data-testid="stChatInput"] > div {{
    background:var(--card) !important;
    border-color:var(--bdr) !important;
    color:var(--txt) !important;
    border-radius:14px !important;
}}
[data-testid="stChatInput"] textarea {{
    color:var(--txt) !important;
    background:transparent !important;
}}
[data-testid="stChatInput"] textarea::placeholder {{
    color:var(--txt3) !important;
}}
[data-testid="stChatInput"] button {{
    color:var(--txt2) !important;
    background:transparent !important;
}}
[data-testid="stChatInput"] button:hover {{
    color:var(--txt) !important;
    background:var(--surf) !important;
}}

[data-testid="stChatMessage"] .stButton > button {{
    background:transparent !important;
    border:none !important;
    padding:4px 6px !important;
    margin:0 !important;
    box-shadow:none !important;
    min-height:28px !important;
    height:28px !important;
    width:auto !important;
    color:var(--txt2) !important;
    border-radius:6px !important;
}}
[data-testid="stChatMessage"] .stButton > button:hover {{
    background:var(--surf) !important;
    color:var(--txt) !important;
}}

/* ── Main-area buttons, forms, alerts, code ── */
.main .stButton > button[kind="secondary"],
.main [data-testid="stBaseButton-secondary"] {{
    background:var(--card) !important;
    border:1px solid var(--bdr) !important;
    color:var(--txt) !important;
    border-radius:8px !important;
}}
.main .stButton > button[kind="secondary"]:hover,
.main [data-testid="stBaseButton-secondary"]:hover {{
    background:var(--surf) !important;
    border-color:var(--green) !important;
}}
.main .stButton > button[kind="primary"],
.main [data-testid="stFormSubmitButton"] > button {{
    background:var(--green) !important;
    border:1px solid var(--green) !important;
    color:#FFFFFF !important;
    border-radius:8px !important;
}}
[data-testid="stForm"] {{
    background:var(--card) !important;
    border:1px solid var(--bdr) !important;
    border-radius:12px !important;
    padding:18px !important;
    box-shadow:var(--shadow) !important;
}}
[data-testid="stAlert"] {{
    background:var(--card) !important;
    border:1px solid var(--bdr) !important;
    color:var(--txt) !important;
    border-radius:10px !important;
}}
[data-testid="stCode"], pre, code {{
    background:var(--surf) !important;
    color:var(--txt) !important;
    border-color:var(--bdr) !important;
}}

/* ── Sidebar navigation & buttons ── */
[data-testid="stSidebar"] .stButton > button {{
    background:transparent !important;
    border:1px solid transparent !important;
    color:var(--txt2) !important;
    font-size:13.5px !important;
    font-weight:500 !important;
    text-align:left !important;
    padding:8px 10px !important;
    border-radius:8px !important;
    width:100% !important;
    transition:background .15s ease, color .15s ease, border-color .15s ease !important;
    box-shadow:none !important;
    height:auto !important;
    white-space:nowrap !important;
    overflow:hidden !important;
    text-overflow:ellipsis !important;
}}
[data-testid="stSidebar"] .stButton > button:hover {{
    background:var(--surf) !important;
    color:var(--txt) !important;
}}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
    background:var(--card) !important;
    color:var(--txt) !important;
    border:1px solid var(--bdr) !important;
    border-left:3px solid var(--green) !important;
    box-shadow:var(--shadow) !important;
}}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
    background:var(--surf) !important;
    border-color:var(--bdr) !important;
    border-left-color:var(--green) !important;
}}

/* ── Inputs, selectboxes, file uploaders, popovers, cards, expanders ── */
.stTextInput input,
.stTextArea textarea,
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="select"] > div {{
    background:var(--card) !important;
    border-color:var(--bdr) !important;
    color:var(--txt) !important;
    border-radius:10px !important;
}}
[data-baseweb="input"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] svg {{
    color:var(--txt) !important;
    fill:var(--txt2) !important;
}}
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"],
[data-testid="stPopoverBody"] {{
    background:var(--card) !important;
    border:1px solid var(--bdr) !important;
    color:var(--txt) !important;
}}
[role="option"] {{
    background:var(--card) !important;
    color:var(--txt) !important;
}}
[role="option"]:hover,
[role="option"][aria-selected="true"] {{
    background:var(--surf) !important;
    color:var(--txt) !important;
}}
.stTextInput input:focus {{
    border-color:var(--cyan) !important;
    box-shadow:0 0 0 1px rgba(56,189,248,0.25) !important;
}}
[data-testid="stFileUploader"],
[data-testid="stFileUploaderDropzone"] {{
    background:var(--card) !important;
    border:1px dashed var(--bdr) !important;
    border-radius:10px !important;
    color:var(--txt) !important;
}}
[data-testid="stFileUploaderDropzone"] {{
    padding:12px !important;
}}
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderFile"] {{
    color:var(--txt2) !important;
}}
[data-testid="stExpander"] {{
    background:var(--card) !important;
    border:1px solid var(--bdr) !important;
    border-radius:10px !important;
    margin-top:6px !important;
    box-shadow:var(--shadow) !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary svg {{ color:var(--txt2) !important; fill:var(--txt2) !important; font-size:13px !important; }}

.sug-wrap > div > button {{
    background:var(--card) !important;
    border:1px solid var(--bdr) !important;
    border-radius:12px !important;
    padding:16px 18px !important;
    min-height:92px !important;
    text-align:left !important;
    transition:border-color .15s ease, background .15s ease !important;
    box-shadow:var(--shadow) !important;
    width:100% !important;
    color:var(--txt) !important;
}}
.sug-wrap > div > button:hover {{
    border-color:var(--green) !important;
    background:var(--surf) !important;
}}

/* ── Sidebar custom components ── */
.sb-brand {{
    display:flex;
    align-items:center;
    gap:10px;
    padding:4px 4px 14px 4px;
    border-bottom:1px solid var(--bdr);
    margin-bottom:12px;
}}
.sb-logo {{
    width:32px;
    height:32px;
    border-radius:8px;
    background:var(--green);
    color:#FFFFFF;
    display:flex;
    align-items:center;
    justify-content:center;
    font-weight:700;
    font-size:13px;
    flex-shrink:0;
}}
.sb-title {{ font-size:14px; font-weight:600; color:var(--txt); line-height:1.2; }}
.sb-sub   {{ font-size:11px; color:var(--txt2); margin-top:2px; }}

.sb-status {{
    display:flex;
    align-items:center;
    gap:8px;
    padding:7px 10px;
    border-radius:8px;
    background:var(--card);
    border:1px solid var(--bdr);
    font-size:12px;
    font-weight:500;
    color:var(--txt);
    margin:6px 0 4px 0;
}}
.dot-on  {{ width:8px; height:8px; border-radius:50%; background:var(--green); flex-shrink:0; }}
.dot-off {{ width:8px; height:8px; border-radius:50%; background:#EF4444; flex-shrink:0; }}

.sb-card {{
    padding:10px 12px;
    border-radius:10px;
    background:var(--card);
    border:1px solid var(--bdr);
    margin-bottom:8px;
    box-shadow:var(--shadow);
}}
.sb-card-label {{
    font-size:10.5px;
    font-weight:600;
    letter-spacing:.05em;
    text-transform:uppercase;
    color:var(--txt3);
    margin-bottom:4px;
}}
.sb-card-value {{ font-size:12.5px; font-weight:600; color:var(--txt); }}
.sb-card-meta  {{ font-size:11.5px; color:var(--txt2); margin-top:3px; word-break:break-word; }}
.sb-model-code {{
    font-size:11px;
    color:var(--cyan);
    background:var(--surf);
    padding:1px 5px;
    border-radius:4px;
}}

.sec-label {{
    font-size:10.5px;
    font-weight:600;
    letter-spacing:.06em;
    text-transform:uppercase;
    color:var(--txt3);
    padding:14px 4px 6px;
    display:block;
}}
.src-card {{
    border-left:2px solid var(--green);
    padding:4px 0 4px 12px;
    margin-bottom:12px;
}}
.src-doc {{
    font-weight:600;
    font-size:13px;
    color:var(--txt);
    margin-bottom:4px;
    display:flex;
    align-items:center;
    gap:8px;
    flex-wrap:wrap;
}}
.score-badge {{
    font-size:11px;
    font-weight:600;
    color:var(--green);
    background:rgba(16,185,129,0.14);
    border:1px solid rgba(16,185,129,0.3);
    border-radius:999px;
    padding:1px 8px;
}}
.src-txt {{ font-size:13px; color:var(--txt2); line-height:1.5; }}
.doc-row {{
    background:var(--card);
    border:1px solid var(--bdr);
    border-radius:10px;
    padding:10px 14px;
    margin-bottom:8px;
    box-shadow:var(--shadow);
}}
.fmt-badge {{
    font-size:11px;
    font-weight:600;
    color:var(--cyan);
    background:var(--surf);
    border:1px solid var(--bdr);
    border-radius:6px;
    padding:2px 7px;
    margin-left:6px;
}}

@media (max-width: 768px) {{
    .main .block-container {{ padding:1rem 0.75rem 2.5rem 0.75rem !important; }}
}}
</style>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SIDEBAR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with st.sidebar:
    st.markdown(
        '<div class="sb-brand">'
        '<div class="sb-logo">DI</div>'
        '<div>'
        '<div class="sb-title">Document Intelligence</div>'
        '<div class="sb-sub">RAG Workspace</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    active_view = st.session_state.view
    if st.button(
        "New chat",
        icon=":material/add_comment:",
        key="new_chat_btn",
        use_container_width=True,
        type="primary" if active_view == "chat" else "secondary",
    ):
        _save()
        _new_conv()
        st.rerun()

    if st.button(
        "Library",
        icon=":material/library_books:",
        key="nav_lib",
        use_container_width=True,
        type="primary" if active_view == "documents" else "secondary",
    ):
        _save()
        st.session_state.view = "documents"
        st.rerun()

    if st.button(
        "Settings",
        icon=":material/tune:",
        key="nav_set",
        use_container_width=True,
        type="primary" if active_view == "settings" else "secondary",
    ):
        _save()
        st.session_state.view = "settings"
        st.rerun()

    if check_health():
        st.markdown(
            '<div class="sb-status"><span class="dot-on"></span>Backend Connected</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sb-status"><span class="dot-off"></span>Backend Offline</div>',
            unsafe_allow_html=True,
        )

    recents = {cid: c for cid, c in st.session_state.conversations.items() if c.get("messages")}
    if recents:
        st.markdown('<span class="sec-label">Recent Chats</span>', unsafe_allow_html=True)
        for cid, conv in sorted(recents.items(), key=lambda x: x[1].get("ts", ""), reverse=True)[:15]:
            ca, cb = st.columns([7, 1])
            with ca:
                if st.button(conv["title"], key=f"r_{cid}", use_container_width=True):
                    _load(cid)
                    st.rerun()
            with cb:
                with st.popover("⋮", use_container_width=True):
                    if st.button("Delete", key=f"d_{cid}", use_container_width=True):
                        _del(cid)
                        st.rerun()

    st.markdown("---")

    p = get_pipeline()
    workspace_slot = st.empty()

    def _render_workspace_card() -> None:
        try:
            stats = cached_stats()
            nd, nc = stats.get("total_documents", 0), stats.get("total_chunks", 0)
            kb_text = f"{nd} document{'s' if nd != 1 else ''} · {nc:,} chunks" if nc > 0 else "No documents indexed"
            workspace_slot.markdown(
                f'<div class="sb-card">'
                f'<div class="sb-card-label">Workspace</div>'
                f'<div class="sb-card-value">{kb_text}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        except Exception:
            pass

    _render_workspace_card()

    provider_labels = {"openrouter": "OpenRouter", "claude": "Anthropic Claude", "ollama": "Local Ollama"}
    st.markdown(
        f'<div class="sb-card">'
        f'<div class="sb-card-label">Active Model</div>'
        f'<div class="sb-card-value">{provider_labels.get(p.config.llm_provider, p.config.llm_provider)}</div>'
        f'<div class="sb-card-meta"><code class="sb-model-code">{p.config.llm_model}</code></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.session_state.dev_mode = st.toggle(
        "Developer Mode",
        value=st.session_state.dev_mode,
        key="sidebar_dev_mode",
        help="Show RAG Trace (timings, retrieved chunks, context, and generation details) under each answer.",
    )

    is_light = st.toggle(
        "Light Mode",
        value=(st.session_state.theme == "light"),
        key="sidebar_theme_toggle",
        help="Switch between Dark Mode and Claude-inspired warm Light Mode.",
    )
    new_theme = "light" if is_light else "dark"
    if new_theme != st.session_state.theme:
        st.session_state.theme = new_theme
        st.query_params["theme"] = new_theme
        st.rerun()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# VIEWS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if st.session_state.view == "chat":

    # ── HOME (empty state) ────────────────────────────────────────────────────
    if not st.session_state.messages and not st.session_state._pending_msg:
        st.markdown(
            '<div style="text-align:center;padding:70px 0 32px;">'
            '<h1 style="font-size:28px;font-weight:600;color:var(--txt);margin:0;">'
            "What's on the agenda today?"
            '</h1>'
            '<p style="color:var(--txt2);font-size:14px;margin-top:8px;">'
            "Upload documents and ask grounded questions with source citations."
            '</p></div>',
            unsafe_allow_html=True,
        )
        SUGS = [
            ("📝", "Summarize document", "Summarize the main points of the uploaded documents."),
            ("📖", "Explain key concepts", "Explain the key concepts from the documents in simple terms."),
            ("🔍", "Find information", "What are the most important facts mentioned in the documents?"),
            ("❓", "Ask about docs", "Answer my questions using the uploaded documents."),
        ]
        _, mid, _ = st.columns([1, 4, 1])
        with mid:
            sc1, sc2 = st.columns(2)
            for i, (icon, label, query) in enumerate(SUGS):
                col = sc1 if i % 2 == 0 else sc2
                with col:
                    st.markdown('<div class="sug-wrap">', unsafe_allow_html=True)
                    if st.button(f"**{icon}  {label}**\n\n{query}", key=f"sug_{i}", use_container_width=True):
                        if not st.session_state.active_conv_id:
                            _new_conv()
                        st.session_state._pending_msg = query
                        st.rerun()
                    st.markdown("</div>", unsafe_allow_html=True)

    # ── ACTIVE CHAT ───────────────────────────────────────────────────────────
    else:
        for idx, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant"):
                    st.markdown(msg["content"])
                    if msg.get("timing"):
                        st.caption(msg["timing"])
                    sources = msg.get("sources", [])
                    _render_sources(sources)
                    mid = msg.get("id", str(idx))
                    if st.session_state.dev_mode and msg.get("trace"):
                        render_rag_trace(msg["trace"], sources, msg_key=mid)
                    _render_message_actions(idx)

    def _process_user_query(prompt: str) -> None:
        """Process a single user query inline without redundant trailing reruns."""
        prompt = prompt.strip()
        if not prompt:
            return
        if not st.session_state.active_conv_id:
            _new_conv()

        pipeline = get_pipeline()
        prior_history = list(st.session_state.chat_history)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            docs_list = cached_list_documents()
            if not docs_list:
                ans = "⚠️ No documents indexed yet. Use **📎 Upload** or **Library** to upload documents."
                st.markdown(ans)
                st.session_state.messages.append({"role": "assistant", "content": ans, "sources": []})
            else:
                try:
                    with st.status("Generating response...", expanded=True) as status:
                        st.write("Searching knowledge base...")
                        result = pipeline.ask(query=prompt, chat_history=prior_history)
                        status.update(label="Response generated", state="complete", expanded=False)

                    st.markdown(result.answer)

                    tr = result.trace
                    timing_str = (
                        f"⏱️ **{tr.time_total:.2f}s** "
                        f"(Emb: {tr.time_query_embedding * 1000:.0f}ms | "
                        f"Ret: {tr.time_retrieval * 1000:.0f}ms | "
                        f"Ctx: {tr.time_context_building * 1000:.0f}ms | "
                        f"LLM: {tr.time_llm_generation:.2f}s)"
                    )
                    st.caption(timing_str)

                    srcs = [
                        {
                            "source": s.source,
                            "document_name": s.document_name,
                            "page_number": s.page_number,
                            "text": s.text,
                            "score": s.score,
                        }
                        for s in result.sources
                    ]
                    trace_dict = _trace_to_dict(result.trace)
                    msg_id = f"m{int(time.time() * 1000)}"
                    st.session_state.messages.append({
                        "id": msg_id,
                        "role": "assistant",
                        "content": result.answer,
                        "sources": srcs,
                        "feedback": None,
                        "timing": timing_str,
                        "trace": trace_dict,
                    })
                    st.session_state.last_trace = result.trace

                    _render_sources(srcs)
                    if st.session_state.dev_mode and trace_dict:
                        render_rag_trace(trace_dict, srcs, msg_key=msg_id)
                    _render_message_actions(len(st.session_state.messages) - 1)
                except Exception as e:
                    ans = f"⚠️ **Error:** {e}"
                    st.error(ans)
                    st.session_state.messages.append({"role": "assistant", "content": ans, "sources": []})

        st.session_state.chat_history.append({"role": "user", "content": prompt})
        st.session_state.chat_history.append({"role": "assistant", "content": st.session_state.messages[-1]["content"]})
        _save()

    # ── Process pending query (from suggestion cards or Regenerate) ───────────
    if st.session_state._pending_msg:
        pending_prompt = st.session_state._pending_msg
        st.session_state._pending_msg = None
        _process_user_query(pending_prompt)

    # Native responsive chat composer with built-in '+' file attachment support
    user_input = st.chat_input(
        "Ask anything about your documents…",
        accept_file="multiple",
        file_type=["pdf", "docx", "txt", "md"],
    )
    if user_input:
        attached_files = getattr(user_input, "files", None) or []
        prompt_text = getattr(user_input, "text", user_input) or ""
        has_text = isinstance(prompt_text, str) and bool(prompt_text.strip())
        if attached_files:
            _handle_uploads(attached_files)
            _render_workspace_card()
            if not has_text:
                st.rerun()
        if has_text:
            _process_user_query(prompt_text)


# ── LIBRARY ───────────────────────────────────────────────────────────────────
elif st.session_state.view == "documents":
    st.markdown('<h2 style="font-size:24px;font-weight:600;margin-bottom:6px;">Document Library</h2>', unsafe_allow_html=True)
    st.caption("Upload PDF, DOCX, TXT, or Markdown files. Re-uploading a file with the same name replaces its old chunks.")

    p = get_pipeline()

    with st.expander("➕ Upload Documents", expanded=True):
        lib_uploads = st.file_uploader(
            "Choose files",
            accept_multiple_files=True,
            type=["pdf", "docx", "txt", "md"],
            key="lib_uploader",
        )
        if st.button("Upload & Index", type="primary", disabled=not lib_uploads, key="lib_upload_btn"):
            _handle_uploads(lib_uploads)
            st.rerun()

    stats = cached_stats()
    docs = cached_list_documents()
    chunks_per_doc = stats.get("chunks_per_document", {})

    st.markdown("---")
    h_col1, h_col2 = st.columns([0.7, 0.3])
    with h_col1:
        st.markdown(f"**Indexed Documents ({len(docs)})** · `{stats.get('total_chunks', 0):,}` total chunks")
    with h_col2:
        if docs and not st.session_state.confirm_clear_kb:
            if st.button("🗑️ Clear Library", use_container_width=True, key="clear_lib_req"):
                st.session_state.confirm_clear_kb = True
                st.rerun()

    if st.session_state.confirm_clear_kb:
        st.warning("Are you sure you want to remove all documents from the knowledge base?")
        c_yes, c_no, _ = st.columns([0.22, 0.22, 0.56])
        with c_yes:
            if st.button("Yes, clear all", type="primary", use_container_width=True, key="clear_lib_yes"):
                p.clear_knowledge_base()
                _invalidate_kb_caches()
                st.session_state.confirm_clear_kb = False
                st.rerun()
        with c_no:
            if st.button("Cancel", use_container_width=True, key="clear_lib_no"):
                st.session_state.confirm_clear_kb = False
                st.rerun()

    if docs:
        for d in docs:
            ext = Path(d).suffix.upper().lstrip(".") or "FILE"
            n_chunks = chunks_per_doc.get(d, 0)
            col_info, col_del = st.columns([0.85, 0.15])
            with col_info:
                st.markdown(
                    f'<div class="doc-row">📄 <b>{d}</b>'
                    f'<span class="fmt-badge">{ext}</span>'
                    f'<span style="color:var(--txt2);font-size:12px;margin-left:10px;">{n_chunks} chunk{"s" if n_chunks != 1 else ""}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with col_del:
                if st.button("Delete", key=f"del_doc_{d}", use_container_width=True):
                    p.remove_document(d)
                    _invalidate_kb_caches()
                    st.rerun()
    else:
        st.info("No documents indexed yet. Upload files above to get started.")


# ── SETTINGS ─────────────────────────────────────────────────────────────────
elif st.session_state.view == "settings":
    st.markdown('<h2 style="font-size:24px;font-weight:600;margin-bottom:8px;">Settings</h2>', unsafe_allow_html=True)

    providers = ["openrouter", "claude", "ollama"]
    provider_names = {
        "openrouter": "OpenRouter (Cloud — Llama, Gemini, GPT, etc.)",
        "claude": "Anthropic Claude (Cloud)",
        "ollama": "Ollama (Local & Private)",
    }
    default_models = {
        "openrouter": "meta-llama/llama-3.1-8b-instruct",
        "claude": "claude-3-5-sonnet-latest",
        "ollama": "qwen2:0.5b",
    }

    current_idx = providers.index(st.session_state.llm_provider) if st.session_state.llm_provider in providers else 0

    with st.form("settings_form"):
        st.markdown("#### 🧠 LLM Provider & Model")
        selected_provider = st.selectbox(
            "Provider",
            options=providers,
            index=current_idx,
            format_func=lambda k: provider_names[k],
        )
        model_input = st.text_input(
            "Model Name",
            value=st.session_state.llm_model,
            help=(
                "Examples: meta-llama/llama-3.1-8b-instruct (OpenRouter), "
                "claude-3-5-sonnet-latest (Claude), qwen2:0.5b (Ollama)."
            ),
        )
        api_key_input = st.text_input(
            "API Key (OpenRouter sk-or-... / Anthropic sk-ant-...; not needed for Ollama)",
            value=st.session_state.api_key,
            type="password",
            help="Stored only in your current browser session (or loaded from .env on the backend).",
        )

        st.markdown("---")
        st.markdown("#### 🎛️ Retrieval & Generation Parameters")
        top_k_val = st.slider(
            "Top-K Chunks",
            min_value=1,
            max_value=30,
            value=int(st.session_state.top_k),
            help="How many of the most relevant document chunks to retrieve and pass to the AI (1–30).",
        )
        sim_val = st.slider(
            "Similarity Threshold",
            min_value=0.0,
            max_value=0.8,
            value=float(st.session_state.similarity_threshold),
            step=0.05,
            help="Minimum cosine similarity score (0.0–0.8) required for a chunk to be included. Higher = stricter matching.",
        )
        temp_val = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.temperature),
            step=0.05,
            help="Controls randomness: 0.0–0.2 is best for factual Q&A; higher values make answers more creative.",
        )

        st.markdown("---")
        st.markdown("#### ✂️ Document Chunking (Characters)")
        chunk_size_val = st.slider(
            "Chunk Size (characters)",
            min_value=200,
            max_value=3000,
            value=int(st.session_state.chunk_size),
            step=100,
            help="Maximum number of characters per chunk. Smaller = finer lookup; larger = more surrounding context.",
        )
        chunk_overlap_val = st.slider(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=600,
            value=int(st.session_state.chunk_overlap),
            step=50,
            help="Characters carried over between adjacent chunks so sentences aren't cut off at boundaries.",
        )

        submitted = st.form_submit_button("Apply Settings", type="primary")
        if submitted:
            if chunk_overlap_val >= chunk_size_val:
                st.error("Chunk Overlap must be smaller than Chunk Size.")
            else:
                prev_provider = st.session_state.llm_provider
                cleaned_model = model_input.strip()
                if selected_provider != prev_provider and (
                    not cleaned_model or cleaned_model == default_models.get(prev_provider)
                ):
                    cleaned_model = default_models[selected_provider]

                st.session_state.llm_provider = selected_provider
                st.session_state.llm_model = cleaned_model or default_models[selected_provider]
                st.session_state.api_key = api_key_input.strip()
                st.session_state.top_k = top_k_val
                st.session_state.similarity_threshold = sim_val
                st.session_state.temperature = temp_val
                st.session_state.chunk_size = chunk_size_val
                st.session_state.chunk_overlap = chunk_overlap_val
                st.session_state["_settings_saved"] = True
                st.rerun()

    if st.session_state.pop("_settings_saved", False):
        st.success(f"Settings applied! Active provider: **{st.session_state.llm_provider}** (`{st.session_state.llm_model}`).")

    chunk_changed = (
        st.session_state.chunk_size != st.session_state.applied_chunk_size
        or st.session_state.chunk_overlap != st.session_state.applied_chunk_overlap
    )
    if chunk_changed:
        st.info(
            f"Chunk settings changed to **{st.session_state.chunk_size}** chars "
            f"(overlap **{st.session_state.chunk_overlap}**). "
            "Existing documents still use the previous chunking until you re-index."
        )
    if st.button(
        "🔄 Re-index Library with Current Chunk Settings",
        disabled=not cached_list_documents(),
        key="reindex_lib_btn",
        help="Re-chunks and re-embeds all stored documents using the current Chunk Size and Chunk Overlap.",
    ):
        pipe = get_pipeline()
        with st.spinner("Re-indexing documents…"):
            res = pipe.reindex(st.session_state.chunk_size, st.session_state.chunk_overlap)
        if res.get("success"):
            st.session_state.applied_chunk_size = st.session_state.chunk_size
            st.session_state.applied_chunk_overlap = st.session_state.chunk_overlap
            _invalidate_kb_caches()
            st.success(
                f"Re-indexed {res.get('documents_reindexed', 0)} document(s) into "
                f"{res.get('total_chunks', 0)} chunks!"
            )
        else:
            st.error(f"Re-indexing failed (previous index preserved): {res.get('error')}")

    st.markdown("---")
    st.caption(
        f"Developer Mode is currently **{'ON' if st.session_state.dev_mode else 'OFF'}** "
        "(toggleable anytime from the sidebar)."
    )
