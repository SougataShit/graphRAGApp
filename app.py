"""
app.py — Streamlit Frontend for Retail Customer Review Sentiment Agent
Run with: streamlit run app.py
"""

import json
import time
import random
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from collections import Counter

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Retail Review Sentiment Agent",
    page_icon="🛍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --bg:       #0C0E14;
    --surface:  #13161F;
    --card:     #1A1E2C;
    --border:   #252A3A;
    --accent:   #F0522A;
    --amber:    #F5A623;
    --green:    #2ECC6D;
    --blue:     #4A90D9;
    --red:      #E74C3C;
    --text:     #E2E8F5;
    --muted:    #5A6480;
    --pos-clr:  #2ECC6D;
    --neg-clr:  #E74C3C;
    --neu-clr:  #A0AEC0;
    --mix-clr:  #F5A623;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    font-family: 'DM Sans', sans-serif;
    color: var(--text);
}
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* ── Typography ── */
h1, h2, h3 { font-family: 'Syne', sans-serif; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }

/* ── Header ── */
.app-header {
    background: linear-gradient(135deg, #1A0E0A 0%, #2A1208 50%, #0C0E14 100%);
    border-bottom: 2px solid var(--accent);
    padding: 20px 32px;
    margin: -1rem -1rem 2rem -1rem;
    display: flex;
    align-items: center;
    gap: 16px;
}
.header-title {
    font-family: 'Syne', sans-serif;
    font-size: 20px;
    font-weight: 800;
    color: #fff;
    letter-spacing: 1px;
}
.header-sub {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 3px;
}
.pulse-dot {
    width: 8px; height: 8px;
    background: var(--green);
    border-radius: 50%;
    box-shadow: 0 0 10px var(--green);
    display: inline-block;
    animation: blink 2s infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }

/* ── Metric Cards ── */
.metric-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
}
.metric-card.accent::before { background: var(--accent); }
.metric-card.green::before  { background: var(--green); }
.metric-card.amber::before  { background: var(--amber); }
.metric-card.blue::before   { background: var(--blue); }
.metric-val {
    font-family: 'Syne', sans-serif;
    font-size: 28px;
    font-weight: 800;
    color: var(--text);
    line-height: 1;
}
.metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-top: 6px;
}
.metric-sub {
    font-size: 12px;
    color: var(--muted);
    margin-top: 4px;
}

/* ── Sentiment Badge ── */
.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 1px;
}
.badge-pos { background: rgba(46,204,109,0.15); color: var(--green); border: 1px solid var(--green); }
.badge-neg { background: rgba(231,76,60,0.15);  color: var(--red);   border: 1px solid var(--red); }
.badge-neu { background: rgba(160,174,192,0.1); color: var(--neu-clr); border: 1px solid var(--neu-clr); }
.badge-mix { background: rgba(245,166,35,0.15); color: var(--amber); border: 1px solid var(--amber); }

/* ── Review Card ── */
.review-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    margin: 8px 0;
}
.review-meta {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: var(--muted);
    margin-bottom: 8px;
    display: flex;
    gap: 16px;
    align-items: center;
}
.review-text { font-size: 13px; line-height: 1.7; color: var(--text); }
.score-bar-bg {
    background: var(--border);
    border-radius: 4px;
    height: 6px;
    margin-top: 10px;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.4s ease;
}

/* ── Section Title ── */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 15px;
    font-weight: 700;
    color: var(--text);
    margin: 24px 0 12px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Sidebar ── */
.sidebar-label {
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 8px;
}

/* ── Strength/Weakness Tags ── */
.tag-pos {
    display: inline-block;
    background: rgba(46,204,109,0.1);
    border: 1px solid rgba(46,204,109,0.3);
    color: var(--green);
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 12px;
    margin: 3px;
}
.tag-neg {
    display: inline-block;
    background: rgba(231,76,60,0.1);
    border: 1px solid rgba(231,76,60,0.3);
    color: var(--red);
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 12px;
    margin: 3px;
}

/* ── Chat Bubbles ── */
.chat-user {
    background: linear-gradient(135deg, #2A1208, #3D1A0A);
    border: 1px solid var(--accent);
    border-radius: 16px 16px 4px 16px;
    padding: 12px 16px;
    margin: 6px 0 6px 20%;
    font-size: 13px;
    line-height: 1.6;
}
.chat-ai {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 4px 16px 16px 16px;
    padding: 14px 18px;
    margin: 6px 20% 6px 0;
    font-size: 13px;
    line-height: 1.7;
}
.chat-label {
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 5px;
    color: var(--muted);
}
.chat-label.user { color: var(--accent); }
.chat-label.ai   { color: var(--green); }

/* ── Report Box ── */
.report-box {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 28px 32px;
    font-size: 14px;
    line-height: 1.85;
    white-space: pre-wrap;
}

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 60px 20px;
    color: var(--muted);
}
.empty-icon { font-size: 48px; margin-bottom: 12px; }
.empty-title {
    font-family: 'Syne', sans-serif;
    font-size: 18px;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 6px;
}

/* ── Streamlit overrides ── */
[data-testid="stChatInput"] textarea {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}
.stButton > button {
    background: var(--accent) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 1px !important;
    font-weight: 500 !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }
[data-testid="stTabs"] [data-baseweb="tab"] {
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    letter-spacing: 1px;
}
.stProgress > div > div { background: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)


# ─── Lazy Imports ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_modules():
    from sentiment_agent import analyze_batch, compute_metrics, generate_summary_report, extract_themes, answer_question_from_reviews
    from vector import ingest_reviews, rag_answer, chroma_exists
    from data_generator import generate_dataset, get_available_products
    return {
        "analyze_batch": analyze_batch,
        "compute_metrics": compute_metrics,
        "generate_summary_report": generate_summary_report,
        "extract_themes": extract_themes,
        "answer_question": answer_question_from_reviews,
        "ingest_reviews": ingest_reviews,
        "rag_answer": rag_answer,
        "chroma_exists": chroma_exists,
        "generate_dataset": generate_dataset,
        "get_products": get_available_products,
    }


# ─── Session State ────────────────────────────────────────────────────────────
for key, default in {
    "reviews_raw": [],
    "reviews_analyzed": [],
    "metrics": {},
    "summary_report": "",
    "themes": [],
    "chat_history": [],
    "product_name": "",
    "analysis_done": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div style="font-size:32px">🛍</div>
    <div style="flex:1">
        <div class="header-title">Retail Review Sentiment Agent</div>
        <div class="header-sub">AI-Powered · Sentiment Analysis · Executive Insights</div>
    </div>
    <div style="font-size:12px; color:#5A6480;">
        <span class="pulse-dot"></span>&nbsp; System Ready
    </div>
</div>
""", unsafe_allow_html=True)


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-label">🗂 Data Source</div>', unsafe_allow_html=True)

    data_source = st.radio(
        "Choose input",
        ["Generate Synthetic Data", "Upload CSV / JSON", "Paste Reviews"],
        index=0
    )

    mods = load_modules()
    products = mods["get_products"]()

    if data_source == "Generate Synthetic Data":
        product = st.selectbox("Product", products)
        n_reviews = st.slider("Number of Reviews", 5, 100, 30)
        st.session_state.product_name = product

        if st.button("⚡ Generate & Analyze", use_container_width=True):
            with st.spinner(f"Generating {n_reviews} reviews..."):
                reviews = mods["generate_dataset"](product, n=n_reviews)
                st.session_state.reviews_raw = reviews

            progress = st.progress(0, text="Analyzing sentiment...")
            analyzed = []

            def _cb(i, total):
                progress.progress(i / total, text=f"Analyzing review {i}/{total}...")

            analyzed = mods["analyze_batch"](reviews, progress_callback=_cb)
            progress.empty()

            st.session_state.reviews_analyzed = analyzed
            st.session_state.metrics = mods["compute_metrics"](analyzed)
            st.session_state.analysis_done = True
            st.session_state.summary_report = ""
            st.session_state.themes = []
            st.session_state.chat_history = []
            st.success(f"✅ {n_reviews} reviews analyzed!")

    elif data_source == "Upload CSV / JSON":
        uploaded = st.file_uploader("Upload reviews file", type=["csv", "json"])
        product = st.text_input("Product Name", value="My Product")
        st.session_state.product_name = product

        if uploaded and st.button("⚡ Analyze Uploaded Data", use_container_width=True):
            try:
                if uploaded.name.endswith(".json"):
                    reviews = json.load(uploaded)
                else:
                    df = pd.read_csv(uploaded)
                    text_col = next((c for c in df.columns if "review" in c.lower() or "text" in c.lower()), df.columns[0])
                    reviews = [{"review_text": row[text_col], "product": product,
                                "rating": row.get("rating", row.get("stars", 3)),
                                "id": f"REV-{i}"} for i, row in df.iterrows()]

                st.session_state.reviews_raw = reviews
                progress = st.progress(0)

                def _cb2(i, total): progress.progress(i / total)
                analyzed = mods["analyze_batch"](reviews, progress_callback=_cb2)
                progress.empty()

                st.session_state.reviews_analyzed = analyzed
                st.session_state.metrics = mods["compute_metrics"](analyzed)
                st.session_state.analysis_done = True
                st.success(f"✅ {len(reviews)} reviews analyzed!")
            except Exception as e:
                st.error(f"Error: {e}")

    else:
        pasted = st.text_area("Paste reviews (one per line)", height=150)
        product = st.text_input("Product Name", value="My Product")
        st.session_state.product_name = product

        if st.button("⚡ Analyze Pasted Reviews", use_container_width=True):
            lines = [l.strip() for l in pasted.strip().split("\n") if l.strip()]
            reviews = [{"review_text": l, "product": product, "id": f"REV-{i}"} for i, l in enumerate(lines)]
            st.session_state.reviews_raw = reviews
            progress = st.progress(0)

            def _cb3(i, total): progress.progress(i / total)
            analyzed = mods["analyze_batch"](reviews, progress_callback=_cb3)
            progress.empty()

            st.session_state.reviews_analyzed = analyzed
            st.session_state.metrics = mods["compute_metrics"](analyzed)
            st.session_state.analysis_done = True
            st.success(f"✅ {len(reviews)} reviews analyzed!")

    st.divider()

    if st.session_state.analysis_done:
        st.markdown('<div class="sidebar-label">⚙ Actions</div>', unsafe_allow_html=True)

        if st.button("📋 Generate Report", use_container_width=True):
            with st.spinner("Writing executive report..."):
                st.session_state.summary_report = mods["generate_summary_report"](
                    st.session_state.product_name,
                    st.session_state.metrics
                )
            st.success("Report ready!")

        if st.button("🔍 Extract Themes", use_container_width=True):
            with st.spinner("Extracting themes..."):
                st.session_state.themes = mods["extract_themes"](st.session_state.reviews_analyzed)
            st.success(f"{len(st.session_state.themes)} themes found!")

        if st.button("🗄 Build Vector DB", use_container_width=True):
            with st.spinner("Embedding reviews into ChromaDB..."):
                mods["ingest_reviews"](st.session_state.reviews_analyzed)
            st.success("ChromaDB ready!")

        st.divider()
        if st.button("🗑 Reset", use_container_width=True):
            for key in ["reviews_raw", "reviews_analyzed", "metrics", "summary_report",
                        "themes", "chat_history", "analysis_done"]:
                st.session_state[key] = [] if isinstance(st.session_state[key], list) else (
                    {} if isinstance(st.session_state[key], dict) else
                    (False if isinstance(st.session_state[key], bool) else ""))
            st.rerun()


# ─── Main Content ─────────────────────────────────────────────────────────────
if not st.session_state.analysis_done:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-icon">🛍</div>
        <div class="empty-title">No Reviews Analyzed Yet</div>
        <div>Use the sidebar to generate synthetic data, upload a CSV/JSON file,<br>or paste reviews to get started.</div>
    </div>
    """, unsafe_allow_html=True)

else:
    metrics = st.session_state.metrics
    analyzed = st.session_state.reviews_analyzed
    product_name = st.session_state.product_name

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Dashboard", "🗂 Reviews", "📝 Report", "🔍 Themes", "💬 Ask AI"
    ])

    # ════════════════════════════════════════════════════════════════════════
    # TAB 1 — DASHBOARD
    # ════════════════════════════════════════════════════════════════════════
    with tab1:
        st.markdown(f'<div class="section-title">📊 Performance Overview — <span style="color:var(--accent)">{product_name}</span></div>', unsafe_allow_html=True)

        # ── KPI Row ──────────────────────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)

        avg_score = metrics.get("avg_sentiment_score", 0)
        score_color = "green" if avg_score > 0.2 else ("accent" if avg_score < -0.1 else "amber")

        with c1:
            st.markdown(f"""
            <div class="metric-card accent">
                <div class="metric-val">{metrics.get('total_reviews', 0)}</div>
                <div class="metric-label">Total Reviews</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            star = metrics.get("avg_star_rating")
            st.markdown(f"""
            <div class="metric-card amber">
                <div class="metric-val">{'⭐ '+str(star) if star else 'N/A'}</div>
                <div class="metric-label">Avg Star Rating</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card {score_color}">
                <div class="metric-val">{avg_score:+.3f}</div>
                <div class="metric-label">Avg Sentiment Score</div>
                <div class="metric-sub">-1.0 (neg) to +1.0 (pos)</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            rec = metrics.get("would_recommend", {})
            yes_pct = round(rec.get("Yes", 0) / max(metrics.get("total_reviews", 1), 1) * 100, 1)
            st.markdown(f"""
            <div class="metric-card blue">
                <div class="metric-val">{yes_pct}%</div>
                <div class="metric-label">Would Recommend</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Charts Row ────────────────────────────────────────────────────────
        ch1, ch2 = st.columns(2)

        with ch1:
            # Sentiment Donut
            dist = metrics.get("sentiment_distribution", {})
            colors = {"Positive": "#2ECC6D", "Negative": "#E74C3C",
                      "Neutral": "#A0AEC0", "Mixed": "#F5A623"}
            fig = go.Figure(go.Pie(
                labels=list(dist.keys()),
                values=list(dist.values()),
                hole=0.6,
                marker_colors=[colors.get(k, "#666") for k in dist.keys()],
                textfont_size=12,
                hovertemplate="%{label}: %{value} reviews (%{percent})<extra></extra>"
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#E2E8F5",
                showlegend=True,
                legend=dict(bgcolor="rgba(0,0,0,0)", font_color="#A0AEC0"),
                title=dict(text="Sentiment Distribution", font_color="#E2E8F5", font_size=14),
                margin=dict(t=40, b=10, l=10, r=10),
                height=280
            )
            st.plotly_chart(fig, use_container_width=True)

        with ch2:
            # Aspect Analysis Radar
            aspect_data = metrics.get("aspect_analysis", {})
            aspect_scores = {}
            for aspect, counts in aspect_data.items():
                pos = counts.get("Positive", 0)
                neg = counts.get("Negative", 0)
                neu = counts.get("Neutral", 0)
                total = pos + neg + neu
                if total > 0:
                    aspect_scores[aspect.replace("_", " ").title()] = round((pos - neg) / total * 100, 1)

            if aspect_scores:
                categories = list(aspect_scores.keys())
                values = list(aspect_scores.values())
                fig2 = go.Figure(go.Scatterpolar(
                    r=values,
                    theta=categories,
                    fill='toself',
                    fillcolor='rgba(240,82,42,0.15)',
                    line_color='#F0522A',
                    marker=dict(color='#F0522A', size=6)
                ))
                fig2.update_layout(
                    polar=dict(
                        bgcolor="rgba(0,0,0,0)",
                        radialaxis=dict(visible=True, range=[-100, 100],
                                        gridcolor="#252A3A", tickfont_color="#5A6480"),
                        angularaxis=dict(gridcolor="#252A3A", tickfont_color="#A0AEC0")
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#E2E8F5",
                    title=dict(text="Aspect Sentiment Score", font_color="#E2E8F5", font_size=14),
                    showlegend=False,
                    height=280,
                    margin=dict(t=40, b=10, l=10, r=10)
                )
                st.plotly_chart(fig2, use_container_width=True)

        # ── Sentiment Score Distribution ──────────────────────────────────────
        scores = [r.get("sentiment_score", 0) for r in analyzed]
        fig3 = px.histogram(
            x=scores, nbins=20,
            color_discrete_sequence=["#F0522A"],
            labels={"x": "Sentiment Score", "y": "Count"},
            title="Sentiment Score Distribution"
        )
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E2E8F5",
            xaxis=dict(gridcolor="#252A3A", tickfont_color="#5A6480"),
            yaxis=dict(gridcolor="#252A3A", tickfont_color="#5A6480"),
            height=220,
            margin=dict(t=40, b=10, l=10, r=10)
        )
        st.plotly_chart(fig3, use_container_width=True)

        # ── Strengths & Weaknesses ────────────────────────────────────────────
        col_s, col_w = st.columns(2)
        with col_s:
            st.markdown('<div class="section-title">✅ Top Strengths</div>', unsafe_allow_html=True)
            tags = "".join(f'<span class="tag-pos">✓ {s}</span>' for s in metrics.get("top_strengths", [])[:8])
            st.markdown(tags, unsafe_allow_html=True)

        with col_w:
            st.markdown('<div class="section-title">⚠ Top Weaknesses</div>', unsafe_allow_html=True)
            tags = "".join(f'<span class="tag-neg">✗ {w}</span>' for w in metrics.get("top_weaknesses", [])[:8])
            st.markdown(tags, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════
    # TAB 2 — REVIEWS EXPLORER
    # ════════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown('<div class="section-title">🗂 Review Explorer</div>', unsafe_allow_html=True)

        # Filters
        fc1, fc2, fc3 = st.columns([1, 1, 2])
        with fc1:
            filter_sent = st.multiselect("Filter by Sentiment",
                ["Positive", "Negative", "Neutral", "Mixed"],
                default=["Positive", "Negative", "Neutral", "Mixed"])
        with fc2:
            sort_by = st.selectbox("Sort by", ["Date", "Rating", "Sentiment Score"])
        with fc3:
            search = st.text_input("🔎 Search reviews", placeholder="keyword...")

        # Filter & sort
        filtered = [r for r in analyzed if r.get("sentiment", "Neutral") in filter_sent]
        if search:
            filtered = [r for r in filtered if search.lower() in r.get("review_text", "").lower()]
        if sort_by == "Rating":
            filtered = sorted(filtered, key=lambda x: x.get("rating", 0), reverse=True)
        elif sort_by == "Sentiment Score":
            filtered = sorted(filtered, key=lambda x: x.get("sentiment_score", 0), reverse=True)

        st.markdown(f"<small style='color:var(--muted)'>Showing {len(filtered)} of {len(analyzed)} reviews</small>", unsafe_allow_html=True)

        for r in filtered[:30]:
            sent = r.get("sentiment", "Neutral")
            score = r.get("sentiment_score", 0)
            badge_cls = {"Positive": "badge-pos", "Negative": "badge-neg",
                        "Neutral": "badge-neu", "Mixed": "badge-mix"}.get(sent, "badge-neu")
            bar_color = "#2ECC6D" if score > 0 else "#E74C3C"
            bar_width = abs(score) * 100

            st.markdown(f"""
            <div class="review-card">
                <div class="review-meta">
                    <span>👤 {r.get('reviewer', 'Anonymous')}</span>
                    <span>{'⭐' * int(r.get('rating', 3))}</span>
                    <span>📅 {r.get('date', '')}</span>
                    <span class="badge {badge_cls}">{sent}</span>
                </div>
                <div class="review-text">{r.get('review_text', '')}</div>
                <div class="score-bar-bg">
                    <div class="score-bar-fill" style="width:{bar_width}%; background:{bar_color}; margin-left:{'50%' if score < 0 else str(50 - bar_width/2)+'%'}"></div>
                </div>
                <div style="font-family:'DM Mono',monospace;font-size:10px;color:var(--muted);margin-top:4px">
                    Score: {score:+.3f} | Confidence: {r.get('confidence', 0):.0%}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Expandable details
            with st.expander("View Details"):
                d1, d2 = st.columns(2)
                with d1:
                    st.markdown("**Strengths:**")
                    for s in r.get("strengths", []):
                        st.markdown(f"✅ {s}")
                with d2:
                    st.markdown("**Weaknesses:**")
                    for w in r.get("weaknesses", []):
                        st.markdown(f"⚠️ {w}")
                st.markdown(f"**Emotions:** {', '.join(r.get('emotions', []))}")
                st.markdown(f"**Would Recommend:** {r.get('would_recommend', 'N/A')} | **Intent to Return:** {r.get('intent_to_return', 'N/A')}")

        # Download
        if filtered:
            df_export = pd.DataFrame([{
                "reviewer": r.get("reviewer"),
                "rating": r.get("rating"),
                "sentiment": r.get("sentiment"),
                "sentiment_score": r.get("sentiment_score"),
                "review_text": r.get("review_text"),
                "strengths": "; ".join(r.get("strengths", [])),
                "weaknesses": "; ".join(r.get("weaknesses", [])),
                "would_recommend": r.get("would_recommend"),
            } for r in filtered])
            st.download_button("⬇ Download CSV", df_export.to_csv(index=False),
                               file_name=f"{product_name}_reviews.csv", mime="text/csv")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 3 — EXECUTIVE REPORT
    # ════════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown('<div class="section-title">📝 Executive Summary Report</div>', unsafe_allow_html=True)

        if not st.session_state.summary_report:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-icon">📝</div>
                <div class="empty-title">Report Not Generated Yet</div>
                <div>Click <strong>Generate Report</strong> in the sidebar to create an executive summary.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="report-box">{st.session_state.summary_report}</div>',
                        unsafe_allow_html=True)
            st.download_button("⬇ Download Report (.txt)",
                               st.session_state.summary_report,
                               file_name=f"{product_name}_report.txt",
                               mime="text/plain")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 4 — THEMES
    # ════════════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown('<div class="section-title">🔍 Recurring Themes</div>', unsafe_allow_html=True)

        if not st.session_state.themes:
            st.markdown("""
            <div class="empty-state">
                <div class="empty-icon">🔍</div>
                <div class="empty-title">No Themes Extracted Yet</div>
                <div>Click <strong>Extract Themes</strong> in the sidebar.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            themes = st.session_state.themes

            # Theme frequency bar chart
            theme_names = [t.get("theme", "") for t in themes]
            theme_freqs = [t.get("frequency", 0) for t in themes]
            theme_sents = [t.get("sentiment", "Neutral") for t in themes]
            theme_colors = [{"Positive": "#2ECC6D", "Negative": "#E74C3C"}.get(s, "#A0AEC0") for s in theme_sents]

            fig = go.Figure(go.Bar(
                x=theme_freqs, y=theme_names,
                orientation='h',
                marker_color=theme_colors,
                hovertemplate="%{y}: %{x}%<extra></extra>"
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#E2E8F5",
                xaxis=dict(title="% of Reviews", gridcolor="#252A3A"),
                yaxis=dict(autorange="reversed"),
                height=max(300, len(themes) * 40),
                margin=dict(t=10, b=30, l=10, r=10)
            )
            st.plotly_chart(fig, use_container_width=True)

            # Theme cards
            for t in themes:
                sent = t.get("sentiment", "Neutral")
                badge_cls = {"Positive": "badge-pos", "Negative": "badge-neg"}.get(sent, "badge-neu")
                phrases = ", ".join(t.get("example_phrases", []))
                st.markdown(f"""
                <div class="review-card">
                    <div style="display:flex; justify-content:space-between; align-items:center">
                        <strong style="font-family:'Syne',sans-serif;font-size:14px">{t.get('theme', '')}</strong>
                        <div>
                            <span class="badge {badge_cls}">{sent}</span>
                            &nbsp;
                            <span style="font-family:'DM Mono',monospace;font-size:11px;color:var(--muted)">{t.get('frequency', 0)}% of reviews</span>
                        </div>
                    </div>
                    <div style="margin-top:8px;font-size:12px;color:var(--muted)">
                        Example phrases: <em style="color:var(--text)">{phrases}</em>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════
    # TAB 5 — ASK AI (RAG Q&A)
    # ════════════════════════════════════════════════════════════════════════
    with tab5:
        st.markdown('<div class="section-title">💬 Ask AI About These Reviews</div>', unsafe_allow_html=True)

        # Suggested questions
        suggestions = [
            "What do customers love most about this product?",
            "What are the most common complaints?",
            "Would you recommend buying this product based on reviews?",
            "What improvements do customers suggest?",
            "How is the customer service rated?",
        ]
        st.markdown("<small style='color:var(--muted)'>💡 Quick questions:</small>", unsafe_allow_html=True)
        scols = st.columns(len(suggestions))
        for i, (col, q) in enumerate(zip(scols, suggestions)):
            with col:
                if st.button(q[:30] + "...", key=f"sug_{i}", use_container_width=True):
                    st.session_state.chat_history.append({"role": "user", "content": q})
                    with st.spinner("Analyzing reviews..."):
                        from sentiment_agent import answer_question_from_reviews
                        ans = answer_question_from_reviews(q, st.session_state.reviews_analyzed, k=10)
                    st.session_state.chat_history.append({"role": "ai", "content": ans})
                    st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

        # Chat history
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="chat-user">
                    <div class="chat-label user">▶ YOU</div>
                    {msg['content']}
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-ai">
                    <div class="chat-label ai">🤖 SENTIMENT AGENT</div>
                    {msg['content']}
                </div>""", unsafe_allow_html=True)

        # Chat input
        user_q = st.chat_input("Ask anything about the product reviews...")
        if user_q:
            st.session_state.chat_history.append({"role": "user", "content": user_q})
            with st.spinner("Thinking..."):
                from sentiment_agent import answer_question_from_reviews
                ans = answer_question_from_reviews(user_q, st.session_state.reviews_analyzed, k=10)
            st.session_state.chat_history.append({"role": "ai", "content": ans})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑 Clear Chat", key="clear_chat"):
                st.session_state.chat_history = []
                st.rerun()
