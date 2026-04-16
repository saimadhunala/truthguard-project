"""
app.py — Streamlit Dashboard
=============================
Main UI for the Agent-Based Misinformation Detection Framework.
Orchestrates all agents and renders results in a clean dashboard.

Run with:
    streamlit run app.py
"""

import os
import sys
import time
import pickle
import streamlit as st

# ── Path Setup ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
sys.path.insert(0, BASE_DIR)

from agents.preprocess_agent import PreprocessingAgent
from agents.detection_agent import DetectionAgent
from agents.alert_agent import AlertAgent
from utils.helpers import format_confidence, word_count


# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TruthGuard — Misinformation Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600;700&display=swap');

/* ── Root variables ── */
:root {
    --bg: #0A0D14;
    --surface: #111622;
    --border: #1E2535;
    --accent-blue: #3B82F6;
    --accent-red: #FF2D55;
    --accent-green: #00C851;
    --accent-yellow: #FFB800;
    --text-primary: #F0F4FF;
    --text-muted: #6B7A99;
    --mono: 'Space Mono', monospace;
    --sans: 'DM Sans', sans-serif;
}

/* ── Global ── */
html, body, [data-testid="stApp"] {
    background-color: var(--bg) !important;
    color: var(--text-primary) !important;
    font-family: var(--sans) !important;
}

[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Hero Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #0D1B2A 0%, #111622 50%, #0A0D14 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 40px 48px;
    margin-bottom: 32px;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 240px; height: 240px;
    background: radial-gradient(circle, rgba(59,130,246,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: var(--mono) !important;
    font-size: 2.4rem;
    font-weight: 700;
    letter-spacing: -1px;
    color: var(--text-primary);
    margin: 0 0 8px 0;
}
.hero-badge {
    display: inline-block;
    background: rgba(59,130,246,0.15);
    border: 1px solid rgba(59,130,246,0.3);
    color: #93C5FD;
    font-family: var(--mono);
    font-size: 0.7rem;
    letter-spacing: 2px;
    padding: 4px 12px;
    border-radius: 20px;
    margin-bottom: 16px;
}
.hero-subtitle {
    color: var(--text-muted);
    font-size: 1rem;
    font-weight: 400;
    margin: 0;
    max-width: 560px;
}

/* ── Section Labels ── */
.section-label {
    font-family: var(--mono);
    font-size: 0.65rem;
    letter-spacing: 3px;
    color: var(--text-muted);
    text-transform: uppercase;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ── Input Card ── */
.input-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 24px;
}

/* ── Result Card ── */
.result-card {
    border-radius: 12px;
    padding: 28px 32px;
    margin: 24px 0;
    border: 1px solid;
    position: relative;
    overflow: hidden;
}
.result-card.fake {
    background: rgba(255, 45, 85, 0.08);
    border-color: rgba(255, 45, 85, 0.3);
}
.result-card.real {
    background: rgba(0, 200, 81, 0.08);
    border-color: rgba(0, 200, 81, 0.3);
}
.result-card.uncertain {
    background: rgba(255, 184, 0, 0.08);
    border-color: rgba(255, 184, 0, 0.3);
}
.result-verdict {
    font-family: var(--mono);
    font-size: 1.8rem;
    font-weight: 700;
    margin: 0 0 4px 0;
}
.result-verdict.fake { color: var(--accent-red); }
.result-verdict.real { color: var(--accent-green); }
.result-verdict.uncertain { color: var(--accent-yellow); }
.result-message {
    font-size: 0.95rem;
    color: var(--text-muted);
    margin: 8px 0 0 0;
}

/* ── Stat Boxes ── */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin: 20px 0;
}
.stat-box {
    background: rgba(255,255,255,0.03);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px;
    text-align: center;
}
.stat-value {
    font-family: var(--mono);
    font-size: 1.5rem;
    font-weight: 700;
    display: block;
}
.stat-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 4px;
    display: block;
}

/* ── Progress Bar Custom ── */
.prob-bar-container {
    margin: 16px 0;
}
.prob-bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-bottom: 6px;
    font-family: var(--mono);
}
.prob-bar {
    height: 8px;
    border-radius: 4px;
    background: var(--border);
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.6s ease;
}

/* ── Recommendation Box ── */
.rec-box {
    background: rgba(59,130,246,0.06);
    border-left: 3px solid var(--accent-blue);
    border-radius: 0 8px 8px 0;
    padding: 14px 18px;
    margin-top: 20px;
}
.rec-box p {
    margin: 0;
    font-size: 0.88rem;
    color: #93C5FD;
    line-height: 1.6;
}

/* ── Agent Pipeline ── */
.pipeline-step {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 0;
    border-bottom: 1px solid var(--border);
}
.pipeline-step:last-child { border-bottom: none; }
.step-icon {
    width: 32px; height: 32px;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.9rem;
    flex-shrink: 0;
}
.step-name {
    font-family: var(--mono);
    font-size: 0.78rem;
    color: var(--text-primary);
}
.step-desc {
    font-size: 0.72rem;
    color: var(--text-muted);
}
.step-status {
    margin-left: auto;
    font-family: var(--mono);
    font-size: 0.65rem;
    padding: 2px 8px;
    border-radius: 4px;
}

/* ── Sidebar Metrics ── */
.sidebar-metric {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
    margin-bottom: 10px;
    text-align: center;
}
.sidebar-metric-value {
    font-family: var(--mono);
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--accent-blue);
}
.sidebar-metric-label {
    font-size: 0.68rem;
    color: var(--text-muted);
    letter-spacing: 1px;
    text-transform: uppercase;
}

/* ── Streamlit widget overrides ── */
.stTextArea textarea {
    background: #0D1220 !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    font-family: var(--sans) !important;
    font-size: 0.95rem !important;
}
.stTextArea textarea:focus {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 0 0 2px rgba(59,130,246,0.2) !important;
}
.stButton > button {
    background: var(--accent-blue) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: var(--mono) !important;
    font-size: 0.85rem !important;
    letter-spacing: 1px !important;
    padding: 10px 24px !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #2563EB !important;
    transform: translateY(-1px) !important;
}
div[data-testid="stSelectbox"] > div {
    background: #0D1220 !important;
    border-color: var(--border) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Initialize Agents (cached) ────────────────────────────────────────────────
@st.cache_resource
def load_agents():
    """Load and cache all agents at startup."""
    return {
        "preprocess": PreprocessingAgent(remove_stopwords=True),
        "detection": DetectionAgent(),
        "alert": AlertAgent(),
    }


@st.cache_data
def load_model_stats():
    """Load cached training statistics."""
    stats_path = os.path.join(BASE_DIR, "models", "stats.pkl")
    if os.path.exists(stats_path):
        with open(stats_path, "rb") as f:
            return pickle.load(f)
    return None


agents = load_agents()
stats = load_model_stats()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="font-family:'Space Mono',monospace; font-size:1.1rem; font-weight:700;
                color:#F0F4FF; padding:8px 0 20px 0; letter-spacing:-0.5px;">
        🛡️ TruthGuard
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">Model Status</div>', unsafe_allow_html=True)

    model_ready = agents["detection"].is_ready()
    status_color = "#00C851" if model_ready else "#FF2D55"
    status_text = "ONLINE" if model_ready else "NOT TRAINED"
    st.markdown(f"""
    <div class="sidebar-metric">
        <div class="sidebar-metric-value" style="color:{status_color};">{status_text}</div>
        <div class="sidebar-metric-label">Detection Engine</div>
    </div>
    """, unsafe_allow_html=True)

    if stats:
        st.markdown(f"""
        <div class="sidebar-metric">
            <div class="sidebar-metric-value">{stats['accuracy']}%</div>
            <div class="sidebar-metric-label">Model Accuracy</div>
        </div>
        <div class="sidebar-metric">
            <div class="sidebar-metric-value">{stats['total_samples']}</div>
            <div class="sidebar-metric-label">Training Samples</div>
        </div>
        <div class="sidebar-metric">
            <div class="sidebar-metric-value">{stats['vocab_size']:,}</div>
            <div class="sidebar-metric-label">TF-IDF Features</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-label" style="margin-top:20px;">Dataset Split</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div style="background:rgba(255,45,85,0.1);border:1px solid rgba(255,45,85,0.25);
                        border-radius:8px;padding:12px;text-align:center;">
                <div style="font-family:'Space Mono',monospace;font-size:1.2rem;color:#FF2D55;">
                    {stats['fake_samples']}
                </div>
                <div style="font-size:0.65rem;color:#6B7A99;letter-spacing:1px;">FAKE</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div style="background:rgba(0,200,81,0.1);border:1px solid rgba(0,200,81,0.25);
                        border-radius:8px;padding:12px;text-align:center;">
                <div style="font-family:'Space Mono',monospace;font-size:1.2rem;color:#00C851;">
                    {stats['real_samples']}
                </div>
                <div style="font-size:0.65rem;color:#6B7A99;letter-spacing:1px;">REAL</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="section-label" style="margin-top:24px;">Agent Pipeline</div>', unsafe_allow_html=True)

    pipeline_agents = [
        ("📥", "Data Agent", "Loads & validates dataset", "#3B82F6"),
        ("🔧", "Preprocess", "Cleans & normalizes text", "#8B5CF6"),
        ("🧠", "Detection", "TF-IDF + Logistic Reg.", "#06B6D4"),
        ("🚨", "Alert", "Risk scoring & reporting", "#F59E0B"),
    ]
    for icon, name, desc, color in pipeline_agents:
        st.markdown(f"""
        <div class="pipeline-step">
            <div class="step-icon" style="background:rgba({','.join(str(int(color.lstrip('#')[i:i+2], 16)) for i in (0,2,4))},0.15);">{icon}</div>
            <div>
                <div class="step-name">{name}</div>
                <div class="step-desc">{desc}</div>
            </div>
            <span class="step-status" style="background:rgba(0,200,81,0.1);color:#00C851;">ACTIVE</span>
        </div>
        """, unsafe_allow_html=True)

    if not model_ready:
        st.markdown("""
        <div style="margin-top:20px;padding:12px;background:rgba(255,45,85,0.08);
                    border:1px solid rgba(255,45,85,0.3);border-radius:8px;
                    font-size:0.78rem;color:#FF6B6B;">
            ⚠️ <strong>Model not trained.</strong><br>
            Run: <code>python model.py</code>
        </div>
        """, unsafe_allow_html=True)


# ── Main Content ──────────────────────────────────────────────────────────────

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">AGENT-BASED AI FRAMEWORK</div>
    <h1 class="hero-title">🛡️ TruthGuard</h1>
    <p class="hero-subtitle">
        An intelligent multi-agent system for detecting and controlling
        misinformation across social platforms. Powered by TF-IDF and
        Logistic Regression with real-time confidence scoring.
    </p>
</div>
""", unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3 = st.tabs(["🔍 Analyze Content", "📊 Model Info", "ℹ️ About"])

# ── TAB 1: Analysis ───────────────────────────────────────────────────────────
with tab1:
    col_main, col_side = st.columns([3, 2], gap="large")

    with col_main:
        st.markdown('<div class="section-label">Input Content</div>', unsafe_allow_html=True)

        user_input = st.text_area(
            label="news_input",
            placeholder="Paste a news headline, article excerpt, or social media post here...\n\nExample: 'Scientists confirm that drinking bleach can cure any disease according to a secret study.'",
            height=180,
            label_visibility="collapsed",
        )

        # Example buttons
        st.markdown('<p style="font-size:0.75rem;color:#6B7A99;margin:8px 0 4px 0;">Try an example:</p>', unsafe_allow_html=True)
        ex_col1, ex_col2 = st.columns(2)
        with ex_col1:
            if st.button("🚨 Fake Example"):
                st.session_state["example"] = "BREAKING: Scientists have proven that 5G towers are secretly broadcasting mind-control signals that cause people to believe in climate change. The government is covering this up with the help of Big Pharma."
        with ex_col2:
            if st.button("✅ Real Example"):
                st.session_state["example"] = "NASA's James Webb Space Telescope has captured unprecedented images of the early universe, revealing galaxy formations that challenge existing models of cosmic evolution. The findings were published in the journal Nature."

        if "example" in st.session_state:
            user_input = st.session_state["example"]
            del st.session_state["example"]
            st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)
        analyze_btn = st.button("🔍 ANALYZE CONTENT", use_container_width=True)

    with col_side:
        st.markdown('<div class="section-label">Input Stats</div>', unsafe_allow_html=True)
        if user_input.strip():
            wc = word_count(user_input)
            chars = len(user_input)
            st.markdown(f"""
            <div class="stat-grid">
                <div class="stat-box">
                    <span class="stat-value">{wc}</span>
                    <span class="stat-label">Words</span>
                </div>
                <div class="stat-box">
                    <span class="stat-value">{chars}</span>
                    <span class="stat-label">Chars</span>
                </div>
                <div class="stat-box">
                    <span class="stat-value">{"✓" if wc >= 5 else "✗"}</span>
                    <span class="stat-label">{"OK" if wc >= 5 else "Too Short"}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="padding:20px;text-align:center;color:#6B7A99;font-size:0.85rem;">
                Enter text to see input statistics
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="section-label" style="margin-top:16px;">Processing Pipeline</div>', unsafe_allow_html=True)
        if "pipeline_status" in st.session_state:
            ps = st.session_state.pipeline_status
            for step, ok in ps.items():
                icon = "✅" if ok else "⏳"
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:8px;padding:6px 0;
                            border-bottom:1px solid var(--border,#1E2535);
                            font-size:0.8rem;font-family:'Space Mono',monospace;">
                    {icon} {step}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="padding:16px;text-align:center;color:#6B7A99;font-size:0.82rem;">
                Pipeline will activate on analysis
            </div>
            """, unsafe_allow_html=True)

    # ── Analysis Logic ────────────────────────────────────────────────────────
    if analyze_btn:
        if not user_input.strip():
            st.warning("Please enter some text to analyze.")
        elif word_count(user_input) < 5:
            st.warning("Please enter at least 5 words for accurate analysis.")
        elif not agents["detection"].is_ready():
            st.error("Model not loaded. Run `python model.py` to train the model first.")
        else:
            start_time = time.time()

            pipeline_status = {
                "Data Ingestion": False,
                "Text Preprocessing": False,
                "ML Detection": False,
                "Alert Evaluation": False,
            }

            with st.spinner("Running agent pipeline..."):
                try:
                    # Stage 1: Data ingestion
                    time.sleep(0.15)
                    pipeline_status["Data Ingestion"] = True
                    st.session_state.pipeline_status = pipeline_status.copy()

                    # Stage 2: Preprocess
                    cleaned = agents["preprocess"].clean(user_input)
                    pipeline_status["Text Preprocessing"] = True
                    st.session_state.pipeline_status = pipeline_status.copy()

                    if not cleaned:
                        st.error("Text was empty after preprocessing. Try different content.")
                        st.stop()

                    # Stage 3: Detection
                    prediction = agents["detection"].predict(cleaned)
                    pipeline_status["ML Detection"] = True
                    st.session_state.pipeline_status = pipeline_status.copy()

                    # Stage 4: Alert
                    alert = agents["alert"].evaluate(prediction)
                    pipeline_status["Alert Evaluation"] = True
                    st.session_state.pipeline_status = pipeline_status.copy()

                    elapsed_ms = (time.time() - start_time) * 1000

                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.stop()

            # ── Results Display ───────────────────────────────────────────────
            st.markdown("---")
            st.markdown('<div class="section-label">Analysis Result</div>', unsafe_allow_html=True)

            is_fake = alert["is_fake"]
            card_class = "fake" if is_fake else "real"
            verdict_text = "MISINFORMATION DETECTED" if is_fake else "CONTENT APPEARS CREDIBLE"
            verdict_icon = "🚨" if is_fake else "✅"

            st.markdown(f"""
            <div class="result-card {card_class}">
                <div class="result-verdict {card_class}">{verdict_icon} {verdict_text}</div>
                <div class="result-message">{alert['message']}</div>
            </div>
            """, unsafe_allow_html=True)

            # Probability bars
            r1, r2 = st.columns(2)

            with r1:
                st.markdown(f"""
                <div style="background:var(--surface,#111622);border:1px solid var(--border,#1E2535);
                            border-radius:10px;padding:20px;">
                    <div style="font-family:'Space Mono',monospace;font-size:0.65rem;
                                color:#6B7A99;letter-spacing:2px;margin-bottom:16px;">PROBABILITY BREAKDOWN</div>

                    <div class="prob-bar-container">
                        <div class="prob-bar-label">
                            <span>🚨 FAKE</span>
                            <span>{alert['fake_prob']:.1f}%</span>
                        </div>
                        <div class="prob-bar">
                            <div class="prob-bar-fill" style="width:{alert['fake_prob']}%;
                                background:linear-gradient(90deg,#FF2D55,#FF6B00);"></div>
                        </div>
                    </div>

                    <div class="prob-bar-container" style="margin-top:12px;">
                        <div class="prob-bar-label">
                            <span>✅ REAL</span>
                            <span>{alert['real_prob']:.1f}%</span>
                        </div>
                        <div class="prob-bar">
                            <div class="prob-bar-fill" style="width:{alert['real_prob']}%;
                                background:linear-gradient(90deg,#00C851,#00897B);"></div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with r2:
                st.markdown(f"""
                <div style="background:var(--surface,#111622);border:1px solid var(--border,#1E2535);
                            border-radius:10px;padding:20px;height:100%;box-sizing:border-box;">
                    <div style="font-family:'Space Mono',monospace;font-size:0.65rem;
                                color:#6B7A99;letter-spacing:2px;margin-bottom:16px;">CONFIDENCE METRICS</div>

                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
                        <div style="text-align:center;">
                            <div style="font-family:'Space Mono',monospace;font-size:1.6rem;
                                        font-weight:700;color:{'#FF2D55' if is_fake else '#00C851'};">
                                {alert['confidence']:.1f}%
                            </div>
                            <div style="font-size:0.65rem;color:#6B7A99;letter-spacing:1px;">CONFIDENCE</div>
                        </div>
                        <div style="text-align:center;">
                            <div style="font-family:'Space Mono',monospace;font-size:1.6rem;
                                        font-weight:700;color:#3B82F6;">
                                {elapsed_ms:.0f}ms
                            </div>
                            <div style="font-size:0.65rem;color:#6B7A99;letter-spacing:1px;">LATENCY</div>
                        </div>
                    </div>

                    <div style="margin-top:16px;padding:10px 14px;border-radius:6px;
                                background:rgba(255,255,255,0.03);border:1px solid var(--border,#1E2535);">
                        <div style="font-size:0.7rem;color:#6B7A99;margin-bottom:4px;">RISK LEVEL</div>
                        <div style="font-family:'Space Mono',monospace;font-size:0.9rem;
                                    font-weight:700;color:{'#FF2D55' if is_fake else '#00C851'};">
                            {alert['risk_level']}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Recommendation
            st.markdown(f"""
            <div class="rec-box">
                <p>💡 <strong>Recommendation:</strong> {alert['recommendation']}</p>
            </div>
            """, unsafe_allow_html=True)

            # Cleaned text preview
            with st.expander("🔧 View Preprocessed Text"):
                st.code(cleaned, language=None)


# ── TAB 2: Model Info ─────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-label">Model Architecture</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div style="background:var(--surface,#111622);border:1px solid var(--border,#1E2535);
                    border-radius:12px;padding:24px;">
            <div style="font-family:'Space Mono',monospace;font-size:0.65rem;
                        color:#6B7A99;letter-spacing:2px;margin-bottom:16px;">PIPELINE OVERVIEW</div>
            <div style="font-size:0.9rem;line-height:1.8;color:#CBD5E1;">
                1. <strong>TF-IDF Vectorizer</strong><br>
                &nbsp;&nbsp;↳ 10,000 max features<br>
                &nbsp;&nbsp;↳ Unigrams + Bigrams (1,2)<br>
                &nbsp;&nbsp;↳ Sublinear TF scaling<br><br>
                2. <strong>Logistic Regression</strong><br>
                &nbsp;&nbsp;↳ LBFGS solver<br>
                &nbsp;&nbsp;↳ Balanced class weights<br>
                &nbsp;&nbsp;↳ Max 1000 iterations<br><br>
                3. <strong>Probability Calibration</strong><br>
                &nbsp;&nbsp;↳ predict_proba() output<br>
                &nbsp;&nbsp;↳ Softmax normalization
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div style="background:var(--surface,#111622);border:1px solid var(--border,#1E2535);
                    border-radius:12px;padding:24px;">
            <div style="font-family:'Space Mono',monospace;font-size:0.65rem;
                        color:#6B7A99;letter-spacing:2px;margin-bottom:16px;">AGENT ARCHITECTURE</div>
            <div style="font-size:0.9rem;line-height:2;color:#CBD5E1;">
                📥 <strong>DataCollectionAgent</strong><br>
                &nbsp;&nbsp;↳ CSV loading & validation<br>
                🔧 <strong>PreprocessingAgent</strong><br>
                &nbsp;&nbsp;↳ Clean, normalize, tokenize<br>
                🧠 <strong>DetectionAgent</strong><br>
                &nbsp;&nbsp;↳ TF-IDF + LR inference<br>
                🚨 <strong>AlertAgent</strong><br>
                &nbsp;&nbsp;↳ Risk scoring & alerts
            </div>
        </div>
        """, unsafe_allow_html=True)

    if stats:
        st.markdown('<div class="section-label" style="margin-top:28px;">Performance Metrics</div>', unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        metrics = [
            (m1, f"{stats['accuracy']}%", "Test Accuracy", "#3B82F6"),
            (m2, str(stats['total_samples']), "Total Samples", "#8B5CF6"),
            (m3, f"{stats['vocab_size']:,}", "Vocabulary Size", "#06B6D4"),
            (m4, "TF-IDF + LR", "Model Type", "#F59E0B"),
        ]
        for col, val, label, color in metrics:
            with col:
                st.markdown(f"""
                <div style="background:var(--surface,#111622);border:1px solid var(--border,#1E2535);
                            border-radius:10px;padding:20px;text-align:center;">
                    <div style="font-family:'Space Mono',monospace;font-size:1.4rem;
                                font-weight:700;color:{color};">{val}</div>
                    <div style="font-size:0.7rem;color:#6B7A99;letter-spacing:1px;
                                text-transform:uppercase;margin-top:6px;">{label}</div>
                </div>
                """, unsafe_allow_html=True)

        # Per-class metrics
        report = stats.get("classification_report", {})
        if "FAKE" in report and "REAL" in report:
            st.markdown('<div class="section-label" style="margin-top:28px;">Per-Class Performance</div>', unsafe_allow_html=True)
            pc1, pc2 = st.columns(2)
            for col, cls, color in [(pc1, "FAKE", "#FF2D55"), (pc2, "REAL", "#00C851")]:
                with col:
                    r = report[cls]
                    st.markdown(f"""
                    <div style="background:rgba({','.join(str(int(color.lstrip('#')[i:i+2], 16)) for i in (0,2,4))},0.07);
                                border:1px solid rgba({','.join(str(int(color.lstrip('#')[i:i+2], 16)) for i in (0,2,4))},0.25);
                                border-radius:10px;padding:20px;">
                        <div style="font-family:'Space Mono',monospace;font-size:0.9rem;
                                    font-weight:700;color:{color};margin-bottom:14px;">{cls}</div>
                        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;">
                            <div style="text-align:center;">
                                <div style="font-family:'Space Mono',monospace;font-size:1.1rem;
                                            color:#F0F4FF;">{r['precision']:.2f}</div>
                                <div style="font-size:0.65rem;color:#6B7A99;letter-spacing:1px;">PRECISION</div>
                            </div>
                            <div style="text-align:center;">
                                <div style="font-family:'Space Mono',monospace;font-size:1.1rem;
                                            color:#F0F4FF;">{r['recall']:.2f}</div>
                                <div style="font-size:0.65rem;color:#6B7A99;letter-spacing:1px;">RECALL</div>
                            </div>
                            <div style="text-align:center;">
                                <div style="font-family:'Space Mono',monospace;font-size:1.1rem;
                                            color:#F0F4FF;">{r['f1-score']:.2f}</div>
                                <div style="font-size:0.65rem;color:#6B7A99;letter-spacing:1px;">F1-SCORE</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)


# ── TAB 3: About ──────────────────────────────────────────────────────────────
with tab3:
    st.markdown("""
    <div style="max-width:680px;">
        <div class="section-label">About This Project</div>
        <div style="font-size:0.95rem;line-height:1.8;color:#CBD5E1;">
            <p>
                <strong style="color:#F0F4FF;">TruthGuard</strong> is a production-grade, agent-based
                framework for detecting misinformation in news articles and social media posts.
            </p>
            <p>
                Each stage of the analysis is handled by a specialized <strong style="color:#3B82F6;">
                intelligent agent</strong>, creating a modular and extensible pipeline that mirrors
                how real-world fact-checking operations work.
            </p>
        </div>

        <div class="section-label" style="margin-top:28px;">How It Works</div>
        <div style="font-size:0.88rem;line-height:1.9;color:#CBD5E1;">
            1. <strong style="color:#F0F4FF;">Text input</strong> is received via the UI<br>
            2. <strong style="color:#8B5CF6;">PreprocessingAgent</strong> cleans and normalizes the text<br>
            3. <strong style="color:#06B6D4;">DetectionAgent</strong> vectorizes with TF-IDF and runs LR inference<br>
            4. <strong style="color:#F59E0B;">AlertAgent</strong> evaluates confidence and generates actionable alerts<br>
            5. Results are rendered with probability scores and recommendations
        </div>

        <div class="section-label" style="margin-top:28px;">Limitations</div>
        <div style="font-size:0.85rem;line-height:1.8;color:#6B7A99;">
            <p>
                This system is trained on a limited dataset and is intended as a <em>demonstration</em>
                of the agent-based architecture. For production deployment, the model should be
                retrained on much larger, diverse corpora (e.g., LIAR dataset, FakeNewsNet).
            </p>
            <p>
                Always use multiple verification sources. No ML model achieves 100% accuracy
                on misinformation detection.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
