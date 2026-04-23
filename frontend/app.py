"""
Contexture vs Vanilla RAG — Modern Streamlit Frontend
Premium glassmorphic dark UI with side-by-side comparison.
"""

import streamlit as st
import requests
from streamlit_option_menu import option_menu

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Contexture vs Vanilla RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS — Glassmorphic Dark Theme ─────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ─── Base ─────────────────────────────────────────────── */
    .stApp {
        background: #08090d;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    #MainMenu, footer { visibility: hidden; }

    /* ─── Hero header ──────────────────────────────────────── */
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #818cf8 0%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.03em;
        margin: 0 0 4px 0;
    }
    .hero-subtitle {
        font-size: 0.88rem;
        color: #6b7280;
        margin-bottom: 1.2rem;
        font-weight: 400;
    }

    /* ─── Glass cards ──────────────────────────────────────── */
    .glass-card {
        background: rgba(255,255,255,0.03);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 16px;
        transition: border-color 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(255,255,255,0.12);
    }

    /* ─── Answer cards ─────────────────────────────────────── */
    .answer-card-vanilla {
        background: rgba(99, 102, 241, 0.04);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 12px;
        padding: 20px 24px;
        margin: 8px 0 16px 0;
        color: #e5e7eb;
        line-height: 1.7;
        font-size: 0.9rem;
    }
    .answer-card-graph {
        background: rgba(16, 185, 129, 0.04);
        border: 1px solid rgba(16, 185, 129, 0.15);
        border-radius: 12px;
        padding: 20px 24px;
        margin: 8px 0 16px 0;
        color: #e5e7eb;
        line-height: 1.7;
        font-size: 0.9rem;
    }
    .answer-card-single {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 20px 24px;
        margin: 8px 0 16px 0;
        color: #e5e7eb;
        line-height: 1.7;
        font-size: 0.9rem;
    }

    /* ─── Column headers ───────────────────────────────────── */
    .col-header-vanilla {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #818cf8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        padding: 10px 16px;
        background: rgba(99, 102, 241, 0.06);
        border: 1px solid rgba(99, 102, 241, 0.12);
        border-radius: 10px 10px 0 0;
        margin-bottom: 0;
    }
    .col-header-graph {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #34d399;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        padding: 10px 16px;
        background: rgba(16, 185, 129, 0.06);
        border: 1px solid rgba(16, 185, 129, 0.12);
        border-radius: 10px 10px 0 0;
        margin-bottom: 0;
    }

    /* ─── Metric cards ─────────────────────────────────────── */
    .metric-row {
        display: flex;
        gap: 12px;
        margin: 12px 0 20px 0;
    }
    .metric-card {
        flex: 1;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-value {
        font-size: 1.2rem;
        font-weight: 700;
        color: #e5e7eb;
    }
    .metric-label {
        font-size: 0.68rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 2px;
    }

    /* ─── Entity badges ────────────────────────────────────── */
    .entity-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.10);
        color: #6ee7b7;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 500;
        margin: 2px 3px;
        border: 1px solid rgba(16, 185, 129, 0.20);
        transition: background 0.2s;
    }
    .entity-badge:hover {
        background: rgba(16, 185, 129, 0.18);
    }

    /* ─── Term badge ───────────────────────────────────────── */
    .term-badge {
        display: inline-block;
        background: rgba(251, 191, 36, 0.10);
        color: #fcd34d;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 500;
        margin: 2px 3px;
        border: 1px solid rgba(251, 191, 36, 0.20);
    }

    /* ─── Query type badge ─────────────────────────────────── */
    .qtype-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.10);
        color: #a5b4fc;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 500;
        margin: 2px 3px;
        border: 1px solid rgba(99, 102, 241, 0.20);
    }

    /* ─── Chunk cards ──────────────────────────────────────── */
    .chunk-card {
        background: rgba(255,255,255,0.02);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 8px;
        padding: 14px 16px;
        margin: 8px 0;
        font-size: 0.8rem;
        color: #9ca3af;
        white-space: pre-wrap;
        word-wrap: break-word;
        line-height: 1.6;
    }
    .chunk-header {
        font-size: 0.7rem;
        font-weight: 600;
        color: #4b5563;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 6px;
        display: flex;
        justify-content: space-between;
    }
    .chunk-score {
        color: #818cf8;
        font-weight: 600;
    }

    /* ─── Upload card ──────────────────────────────────────── */
    .upload-info {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 14px 16px;
        margin: 8px 0;
        font-size: 0.82rem;
        color: #d1d5db;
        line-height: 1.7;
    }
    .upload-stat {
        display: flex;
        justify-content: space-between;
        padding: 4px 0;
        border-bottom: 1px solid rgba(255,255,255,0.04);
    }
    .upload-stat:last-child { border-bottom: none; }
    .upload-stat-label { color: #6b7280; font-size: 0.78rem; }
    .upload-stat-value { color: #e5e7eb; font-weight: 600; font-size: 0.78rem; }

    /* ─── Sidebar styling ──────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: #0c0d12;
        border-right: 1px solid rgba(255,255,255,0.04);
    }
    section[data-testid="stSidebar"] .stButton button {
        background: linear-gradient(135deg, #6366f1 0%, #818cf8 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.82rem;
        padding: 10px 20px;
        transition: all 0.3s ease;
        box-shadow: 0 2px 8px rgba(99, 102, 241, 0.25);
    }
    section[data-testid="stSidebar"] .stButton button:hover {
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.35);
        transform: translateY(-1px);
    }

    /* ─── Divider ──────────────────────────────────────────── */
    hr {
        border: none;
        height: 1px;
        background: rgba(255,255,255,0.05);
        margin: 1rem 0;
    }

    /* ─── Option Menu Override ─────────────────────────────── */
    .nav-link {
        font-size: 0.84rem !important;
        font-weight: 500 !important;
    }
    .nav-link-selected {
        font-weight: 600 !important;
    }

    /* ─── Chat input ───────────────────────────────────────── */
    .stChatInput textarea {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 12px !important;
        color: #e5e7eb !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stChatInput textarea:focus {
        border-color: rgba(99, 102, 241, 0.4) !important;
        box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.1) !important;
    }

    /* ─── Expander ─────────────────────────────────────────── */
    .streamlit-expanderHeader {
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        color: #6b7280 !important;
        background: transparent !important;
    }

    /* ─── Pipeline info badge row ──────────────────────────── */
    .pipeline-info {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
        margin: 8px 0 12px 0;
    }
    .pipeline-label {
        font-size: 0.7rem;
        color: #4b5563;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════

def render_metrics_row(data):
    """Render a horizontal row of metric cards for Contexture pipeline info."""
    kg = data.get("kg", data)  # works for both compare and single mode
    entities = kg.get("entities_found", [])
    qtype = kg.get("query_type", "n/a")
    term = kg.get("term_filter", None)
    kg_chunks = kg.get("chunks", [])
    vanilla_chunks = data.get("vanilla", {}).get("chunks", []) if "vanilla" in data else []

    cols = st.columns(4)
    with cols[0]:
        v_count = len(vanilla_chunks) if vanilla_chunks else len(kg_chunks)
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{v_count}</div>
            <div class="metric-label">Chunks Retrieved</div>
        </div>""", unsafe_allow_html=True)
    with cols[1]:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value">{len(entities)}</div>
            <div class="metric-label">Entities Matched</div>
        </div>""", unsafe_allow_html=True)
    with cols[2]:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color: #a5b4fc;">{qtype}</div>
            <div class="metric-label">Query Type</div>
        </div>""", unsafe_allow_html=True)
    with cols[3]:
        term_display = term if term else "—"
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color: #fcd34d;">{term_display}</div>
            <div class="metric-label">Term Filter</div>
        </div>""", unsafe_allow_html=True)


def render_chunk_list(chunks, mode="vanilla"):
    """Render a list of chunks with scores in an expander."""
    if not chunks:
        return
    with st.expander(f"📄 Retrieved Chunks ({len(chunks)})"):
        for i, chunk in enumerate(chunks):
            # Score display
            score_parts = []
            if isinstance(chunk.get("distance"), (int, float)):
                score_parts.append(f"distance: {chunk['distance']:.4f}")
            if isinstance(chunk.get("similarity"), (int, float)):
                score_parts.append(f"score: {chunk['similarity']:.4f}")

            entities = chunk.get("matched_entities", [])
            if entities:
                score_parts.append(f"entities: {', '.join(entities)}")

            score_str = " · ".join(score_parts) if score_parts else ""

            st.markdown(f"""<div class="chunk-card">
                <div class="chunk-header">
                    <span>CHUNK {i+1}</span>
                    <span class="chunk-score">{score_str}</span>
                </div>
                {chunk.get('text', '')[:600]}
            </div>""", unsafe_allow_html=True)


def render_compare(data):
    """Render side-by-side comparison of Vanilla RAG vs Contexture."""
    # Metrics row
    render_metrics_row(data)

    col1, col2 = st.columns(2, gap="medium")

    # ── VANILLA column ──
    with col1:
        st.markdown(
            '<div class="col-header-vanilla">🔍 Vanilla RAG</div>',
            unsafe_allow_html=True,
        )
        vanilla_answer = data.get("vanilla", {}).get("answer", "No answer")
        st.markdown(
            f'<div class="answer-card-vanilla">{vanilla_answer}</div>',
            unsafe_allow_html=True,
        )
        render_chunk_list(data.get("vanilla", {}).get("chunks", []), "vanilla")

    # ── CONTEXTURE column ──
    with col2:
        st.markdown(
            '<div class="col-header-graph">⚡ Contexture</div>',
            unsafe_allow_html=True,
        )
        kg = data.get("kg", {})

        # Entity + term badges
        badge_parts = []
        if kg.get("entities_found"):
            badges = " ".join(
                f'<span class="entity-badge">{e}</span>' for e in kg["entities_found"]
            )
            badge_parts.append(badges)
        if kg.get("term_filter"):
            badge_parts.append(f'<span class="term-badge">term: {kg["term_filter"]}</span>')
        if kg.get("query_type"):
            badge_parts.append(f'<span class="qtype-badge">{kg["query_type"]}</span>')

        if badge_parts:
            st.markdown(
                f'<div class="pipeline-info">{" ".join(badge_parts)}</div>',
                unsafe_allow_html=True,
            )

        kg_answer = kg.get("answer", "No answer")
        st.markdown(
            f'<div class="answer-card-graph">{kg_answer}</div>',
            unsafe_allow_html=True,
        )
        render_chunk_list(kg.get("chunks", []), "graph")


def render_single(data, mode):
    """Render a single-mode answer."""
    if mode == "kg":
        # Show pipeline metadata
        badge_parts = []
        if data.get("entities_found"):
            badges = " ".join(
                f'<span class="entity-badge">{e}</span>' for e in data["entities_found"]
            )
            badge_parts.append(badges)
        if data.get("term_filter"):
            badge_parts.append(f'<span class="term-badge">term: {data["term_filter"]}</span>')
        if data.get("query_type"):
            badge_parts.append(f'<span class="qtype-badge">{data["query_type"]}</span>')
        if badge_parts:
            st.markdown(
                f'<div class="pipeline-info">{" ".join(badge_parts)}</div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        f'<div class="answer-card-single">{data.get("answer", "No answer")}</div>',
        unsafe_allow_html=True,
    )
    render_chunk_list(data.get("chunks", []), mode)


# ══════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = []


# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("#### 📁 Upload Document")
    st.caption("Previous data is auto-cleared on new upload")

    uploaded_file = st.file_uploader(
        "Select a file",
        type=["txt", "pdf", "docx", "csv"],
        help="Supported: TXT, PDF, DOCX, CSV",
        label_visibility="collapsed",
    )

    if uploaded_file:
        if st.button("⚡ Process File", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.uploaded_docs = []
            with st.status("Processing...", expanded=True) as status:
                st.write("Clearing previous data and uploading...")
                try:
                    response = requests.post(
                        f"{API_BASE}/api/upload",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                        timeout=600,
                    )
                    if response.status_code == 200:
                        data = response.json()
                        status.update(label="✅ Processing complete", state="complete")
                        st.markdown(f"""<div class="upload-info">
                            <div class="upload-stat">
                                <span class="upload-stat-label">File</span>
                                <span class="upload-stat-value">{data['filename']}</span>
                            </div>
                            <div class="upload-stat">
                                <span class="upload-stat-label">Type</span>
                                <span class="upload-stat-value">{data['file_type'].upper()}</span>
                            </div>
                            <div class="upload-stat">
                                <span class="upload-stat-label">Chunks</span>
                                <span class="upload-stat-value">{data['num_chunks']}</span>
                            </div>
                            <div class="upload-stat">
                                <span class="upload-stat-label">Entities</span>
                                <span class="upload-stat-value">{data['num_entities']}</span>
                            </div>
                            <div class="upload-stat">
                                <span class="upload-stat-label">Relations</span>
                                <span class="upload-stat-value">{data.get('num_relationships', 0)}</span>
                            </div>
                        </div>""", unsafe_allow_html=True)
                        st.session_state.uploaded_docs = [data]
                    else:
                        status.update(label="❌ Error", state="error")
                        detail = "Upload failed"
                        try:
                            detail = response.json().get("detail", detail)
                        except Exception:
                            pass
                        st.error(detail)
                except requests.exceptions.ConnectionError:
                    status.update(label="❌ Connection Error", state="error")
                    st.error("Cannot connect to backend. Is the API running?")
                except Exception as e:
                    status.update(label="❌ Error", state="error")
                    st.error(f"Error: {str(e)}")

    # Show active document
    if st.session_state.uploaded_docs:
        st.markdown("---")
        st.markdown("#### 📄 Active Document")
        for doc in st.session_state.uploaded_docs:
            st.markdown(f"""<div class="upload-info">
                <div class="upload-stat">
                    <span class="upload-stat-label">File</span>
                    <span class="upload-stat-value">{doc['filename']}</span>
                </div>
                <div class="upload-stat">
                    <span class="upload-stat-label">Chunks</span>
                    <span class="upload-stat-value">{doc['num_chunks']}</span>
                </div>
                <div class="upload-stat">
                    <span class="upload-stat-label">Entities</span>
                    <span class="upload-stat-value">{doc['num_entities']}</span>
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    if st.button("🗑️ Clear All Data", use_container_width=True):
        try:
            requests.post(f"{API_BASE}/api/clear", timeout=30)
            st.session_state.chat_history = []
            st.session_state.uploaded_docs = []
            st.success("All data cleared")
            st.rerun()
        except Exception as e:
            st.error(f"Clear failed: {e}")

    st.markdown("---")
    st.caption("🔗 [Neo4j Browser](http://localhost:7474) — Explore the graph")


# ══════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ══════════════════════════════════════════════════════════════════════════

# Hero header
st.markdown('<div class="hero-title">Contexture vs Vanilla RAG</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Compare basic vector retrieval against knowledge graph-guided retrieval with adaptive scoring</div>',
    unsafe_allow_html=True,
)

# Navigation
mode_selection = option_menu(
    menu_title=None,
    options=["Compare", "Vanilla RAG", "Contexture"],
    icons=["columns-gap", "search", "diagram-3"],
    default_index=0,
    orientation="horizontal",
    styles={
        "container": {
            "padding": "4px",
            "background": "rgba(255,255,255,0.02)",
            "border": "1px solid rgba(255,255,255,0.05)",
            "border-radius": "12px",
            "margin-bottom": "16px",
        },
        "icon": {"color": "#6b7280", "font-size": "14px"},
        "nav-link": {
            "font-size": "0.84rem",
            "font-weight": "500",
            "color": "#6b7280",
            "border-radius": "8px",
            "padding": "8px 20px",
            "margin": "0 2px",
            "--hover-color": "rgba(255,255,255,0.04)",
        },
        "nav-link-selected": {
            "background": "linear-gradient(135deg, rgba(99,102,241,0.15), rgba(16,185,129,0.10))",
            "color": "#e5e7eb",
            "font-weight": "600",
            "border": "1px solid rgba(99,102,241,0.2)",
        },
    },
)

# Map selection to API mode
MODE_MAP = {"Compare": "compare", "Vanilla RAG": "vanilla", "Contexture": "kg"}
mode = MODE_MAP[mode_selection]

st.markdown("---")

# ── Chat History ──────────────────────────────────────────────────────────
for entry in st.session_state.chat_history:
    if entry["role"] == "user":
        st.chat_message("user").write(entry["content"])
    elif entry["role"] == "assistant":
        if entry.get("display_type") == "compare":
            render_compare(entry.get("data", {}))
        elif entry.get("display_type") == "single":
            render_single(entry.get("data", {}), entry.get("mode", "vanilla"))
        else:
            st.chat_message("assistant").write(entry.get("content", ""))


# ── Chat Input ────────────────────────────────────────────────────────────
question = st.chat_input("Ask a question about your uploaded documents")

if question:
    st.chat_message("user").write(question)
    st.session_state.chat_history.append({"role": "user", "content": question})

    with st.spinner("Processing..."):
        try:
            response = requests.post(
                f"{API_BASE}/api/ask",
                json={"question": question, "mode": mode},
                timeout=300,
            )
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to backend. Is the API server running?")
            st.stop()
        except Exception as e:
            st.error(f"Request failed: {str(e)}")
            st.stop()

    if response.status_code != 200:
        detail = "Unknown error"
        try:
            detail = response.json().get("detail", detail)
        except Exception:
            pass
        st.error(detail)
    else:
        data = response.json()

        if mode == "compare":
            render_compare(data)
            st.session_state.chat_history.append({
                "role": "assistant",
                "display_type": "compare",
                "content": "",
                "data": data,
            })
        else:
            render_single(data, mode)
            st.session_state.chat_history.append({
                "role": "assistant",
                "display_type": "single",
                "content": data.get("answer", ""),
                "data": data,
                "mode": mode,
            })
