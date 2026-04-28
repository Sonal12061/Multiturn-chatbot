"""Multi-Turn Conversational Agent — Streamlit frontend."""

import os
import json
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from chatbot import MultiTurnChatbot, create_llm
from config import MEMORY_CONFIGS, SUPPORTED_PROVIDERS
from evaluator import ContextRetentionEvaluator, EvaluationReport

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MemoryChat",
    page_icon="assets/favicon.svg" if os.path.exists("assets/favicon.svg") else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design system ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* ── Chrome ── */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1100px; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background-color: #f8faff;
        border-right: 1px solid #dbeafe;
    }

    /* ── Wordmark ── */
    .wordmark {
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #0f172a;
        margin-bottom: 0.1rem;
    }
    .wordmark span { color: #1d4ed8; }
    .tagline {
        font-size: 0.73rem;
        color: #1e40af;
        letter-spacing: 0.01em;
        margin-bottom: 1.4rem;
    }

    /* ── Sidebar section labels ── */
    .sidebar-section {
        font-size: 0.63rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #1d4ed8;
        font-weight: 600;
        padding: 0.65rem 0 0.15rem;
    }

    /* ── Status dot ── */
    .status-dot {
        display: inline-block;
        width: 7px; height: 7px;
        border-radius: 50%;
        margin-right: 6px;
        vertical-align: middle;
    }
    .status-dot.green { background: #16a34a; }
    .status-dot.red   { background: #dc2626; }

    /* ── Stat strip ── */
    .stat-strip {
        display: flex;
        gap: 2.5rem;
        padding: 0.85rem 0;
        border-top: 1px solid #dbeafe;
        border-bottom: 1px solid #dbeafe;
        margin-bottom: 1.2rem;
    }
    .stat-item { display: flex; flex-direction: column; }
    .stat-label {
        font-size: 0.63rem;
        color: #1d4ed8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
        margin-bottom: 3px;
    }
    .stat-value {
        font-size: 1rem;
        font-weight: 700;
        color: #0f172a;
    }

    /* ── Turn pill ── */
    .turn-pill {
        display: inline-block;
        font-size: 0.66rem;
        color: #1d4ed8;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 999px;
        padding: 1px 9px;
        margin-top: 4px;
        font-weight: 500;
    }

    /* ── Score panel ── */
    .score-panel {
        border: 1px solid #bfdbfe;
        border-radius: 8px;
        padding: 1.4rem 1.8rem;
        background: #eff6ff;
        display: flex;
        align-items: center;
        gap: 2rem;
        margin-bottom: 1.25rem;
    }
    .score-number { font-size: 2.8rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1; }
    .score-number.pass { color: #15803d; }
    .score-number.warn { color: #b45309; }
    .score-number.fail { color: #dc2626; }
    .score-meta { display: flex; flex-direction: column; gap: 0.35rem; }
    .score-label { font-size: 0.65rem; color: #1d4ed8; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }
    .score-status { font-size: 0.82rem; color: #334155; }
    .score-badge {
        display: inline-block;
        padding: 2px 11px;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        width: fit-content;
    }
    .score-badge.pass { background: #dcfce7; color: #15803d; border: 1px solid #86efac; }
    .score-badge.warn { background: #fef3c7; color: #b45309; border: 1px solid #fcd34d; }
    .score-badge.fail { background: #fee2e2; color: #dc2626; border: 1px solid #fca5a5; }

    /* ── Memory box ── */
    .memory-box {
        background: #f8faff;
        border: 1px solid #bfdbfe;
        border-left: 3px solid #1d4ed8;
        border-radius: 6px;
        padding: 1rem 1.2rem;
        font-family: 'Cascadia Code', 'JetBrains Mono', 'Fira Code', monospace;
        font-size: 0.8rem;
        color: #1e293b;
        white-space: pre-wrap;
        line-height: 1.65;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        background: transparent;
        border-bottom: 1px solid #dbeafe;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 0.82rem;
        color: #64748b;
        padding: 0.55rem 1.1rem;
        background: transparent;
    }
    .stTabs [data-baseweb="tab"]:hover { color: #1d4ed8; }
    .stTabs [data-baseweb="tab-highlight"] { background: #1d4ed8 !important; height: 2px; }
    .stTabs [aria-selected="true"] { color: #1d4ed8 !important; font-weight: 600; }

    /* ── Primary button ── */
    .stButton > button[kind="primary"] {
        background: #1d4ed8;
        border: 1px solid #1e40af;
        color: #ffffff;
        border-radius: 6px;
        font-size: 0.84rem;
        font-weight: 500;
    }
    .stButton > button[kind="primary"]:hover { background: #1e40af; }

    /* ── Section headings ── */
    h4, h5 { color: #0f172a !important; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────

def _init_state() -> None:
    defaults = {
        "chatbot": None,
        "messages": [],
        "eval_report": None,
        "llm_provider_key": list(SUPPORTED_PROVIDERS.keys())[0],
        "llm_model": SUPPORTED_PROVIDERS[list(SUPPORTED_PROVIDERS.keys())[0]]["models"][0],
        "memory_key": list(MEMORY_CONFIGS.keys())[0],
        "temperature": 0.7,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


def _provider_cfg():
    return SUPPORTED_PROVIDERS[st.session_state.llm_provider_key]

def _memory_cfg():
    return MEMORY_CONFIGS[st.session_state.memory_key]

def _api_key_valid() -> bool:
    return bool(os.getenv(_provider_cfg()["env_var"], ""))

def _build_chatbot() -> MultiTurnChatbot:
    cfg = _provider_cfg()
    llm = create_llm(cfg["id"], st.session_state.llm_model, st.session_state.temperature)
    return MultiTurnChatbot(llm=llm, memory_type=_memory_cfg()["id"])

def _reset_chat() -> None:
    st.session_state.chatbot = None
    st.session_state.messages = []


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<div class="wordmark">Memory<span>Chat</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="tagline">Multi-turn agent · LangChain · RAGAS eval</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">Model</div>', unsafe_allow_html=True)

    provider_names = list(SUPPORTED_PROVIDERS.keys())
    chosen_provider = st.selectbox(
        "Provider",
        provider_names,
        index=provider_names.index(st.session_state.llm_provider_key),
        label_visibility="collapsed",
    )
    if chosen_provider != st.session_state.llm_provider_key:
        st.session_state.llm_provider_key = chosen_provider
        st.session_state.llm_model = SUPPORTED_PROVIDERS[chosen_provider]["models"][0]
        _reset_chat()

    pcfg = _provider_cfg()
    models = pcfg["models"]
    chosen_model = st.selectbox(
        "Model",
        models,
        index=models.index(st.session_state.llm_model) if st.session_state.llm_model in models else 0,
        label_visibility="collapsed",
    )
    if chosen_model != st.session_state.llm_model:
        st.session_state.llm_model = chosen_model
        _reset_chat()

    env_var = pcfg["env_var"]
    api_key_input = st.text_input(
        env_var,
        value=os.getenv(env_var, ""),
        type="password",
        placeholder=f"Enter {env_var}",
        help=f"Get a free key at {pcfg['signup_url']}",
        label_visibility="collapsed",
    )
    if api_key_input:
        os.environ[env_var] = api_key_input

    if _api_key_valid():
        st.markdown(
            '<span class="status-dot green"></span><small style="color:#3fb950">API key active</small>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<span class="status-dot red"></span><small style="color:#8b949e">Set {env_var} above</small>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sidebar-section">Memory</div>', unsafe_allow_html=True)

    memory_names = list(MEMORY_CONFIGS.keys())
    chosen_memory = st.selectbox(
        "Memory strategy",
        memory_names,
        label_visibility="collapsed",
    )
    if chosen_memory != st.session_state.memory_key:
        st.session_state.memory_key = chosen_memory
        _reset_chat()

    mcfg = _memory_cfg()
    st.caption(mcfg["description"])

    st.markdown('<div class="sidebar-section">Generation</div>', unsafe_allow_html=True)
    st.session_state.temperature = st.slider(
        "Temperature", 0.0, 1.0, st.session_state.temperature, 0.05,
        label_visibility="collapsed",
    )
    st.caption(f"Temperature: {st.session_state.temperature:.2f}")

    st.markdown("---")
    if st.button("Clear conversation", use_container_width=True):
        _reset_chat()
        st.rerun()


# ── Page header ───────────────────────────────────────────────────────────────

st.markdown(
    '<div class="wordmark" style="font-size:1.45rem;color:#0f172a">Memory<span style="color:#1d4ed8">Chat</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="tagline" style="color:#1e40af">Stateful multi-turn agent · LangChain memory · RAGAS-style context retention evaluation</div>',
    unsafe_allow_html=True,
)

tab_chat, tab_eval, tab_memory = st.tabs(["Chat", "Evaluation", "Memory Inspector"])


# ── Tab 1 · Chat ──────────────────────────────────────────────────────────────

with tab_chat:
    if not _api_key_valid():
        st.info(
            f"Enter your **{_provider_cfg()['env_var']}** in the sidebar to start. "
            f"Get a free key at {_provider_cfg()['signup_url']}."
        )
    else:
        if st.session_state.chatbot is None:
            with st.spinner("Initialising…"):
                try:
                    st.session_state.chatbot = _build_chatbot()
                except Exception as exc:
                    st.error(f"Initialisation failed: {exc}")
                    st.stop()

        bot: MultiTurnChatbot = st.session_state.chatbot

        # Stat strip
        st.markdown(
            f"""
            <div class="stat-strip">
                <div class="stat-item">
                    <span class="stat-label">Turns</span>
                    <span class="stat-value">{bot.turn_count}</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">Memory</span>
                    <span class="stat-value" style="font-size:0.82rem;padding-top:4px">{_memory_cfg()["id"]}</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">~Tokens</span>
                    <span class="stat-value">{bot.get_token_count()}</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">Model</span>
                    <span class="stat-value" style="font-size:0.82rem;padding-top:4px">{st.session_state.llm_model}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "user":
                    st.markdown(
                        f'<span class="turn-pill">turn {msg["turn"]}</span>',
                        unsafe_allow_html=True,
                    )

        # Input
        if user_input := st.chat_input("Send a message"):
            next_turn = bot.turn_count + 1
            st.session_state.messages.append({"role": "user", "content": user_input, "turn": next_turn})

            with st.chat_message("user"):
                st.markdown(user_input)
                st.markdown(f'<span class="turn-pill">turn {next_turn}</span>', unsafe_allow_html=True)

            with st.chat_message("assistant"):
                with st.spinner(""):
                    try:
                        response = bot.chat(user_input)
                    except Exception as exc:
                        response = f"Error: {exc}"
                st.markdown(response)

            st.session_state.messages.append({"role": "assistant", "content": response, "turn": bot.turn_count})
            st.rerun()

        if st.session_state.messages:
            st.download_button(
                "Export conversation",
                data=json.dumps(st.session_state.messages, indent=2),
                file_name=f"conversation_{datetime.now():%Y%m%d_%H%M%S}.json",
                mime="application/json",
            )


# ── Tab 2 · Evaluation ────────────────────────────────────────────────────────

with tab_eval:
    st.markdown("#### Context Retention Evaluation")
    st.markdown(
        "Runs a scripted **20-turn conversation** against a fresh instance of your current "
        "model and memory configuration, then scores recall accuracy with an LLM-as-judge."
    )

    with st.expander("Protocol details", expanded=False):
        st.markdown(
            """
| Phase | Turns | Action |
|---|---|---|
| Fact injection | 1, 3, 5, 7 | Plants distinct facts: name, location, allergy, education |
| Distractor | 2, 4, 6, 8–11 | Unrelated messages that simulate real conversation drift |
| Recall | 12–20 | Six weighted recall questions probe the injected facts |

**Scoring:** each answer is graded 0–1 by an LLM judge (70 %) + keyword matching (30 %).
The weighted average is the **Context Retention Score**. Target: ≥ 91 %.
            """
        )

    st.markdown("---")

    if not _api_key_valid():
        st.info("Configure an API key in the sidebar to run the evaluation.")
    else:
        if st.button("Run evaluation", type="primary", use_container_width=True):
            progress_bar = st.progress(0, text="Preparing…")
            status_text = st.empty()

            def on_progress(turn, total, message):
                progress_bar.progress(int(turn / total * 100), text=f"Turn {turn} / {total}")
                short = message[:90] + "…" if len(message) > 90 else message
                status_text.caption(short)

            pcfg = _provider_cfg()
            mcfg = _memory_cfg()
            evaluator = ContextRetentionEvaluator(
                judge_llm=create_llm(pcfg["id"], st.session_state.llm_model, temperature=0.1)
            )
            try:
                report: EvaluationReport = evaluator.run(
                    provider=pcfg["id"],
                    model=st.session_state.llm_model,
                    memory_type=mcfg["id"],
                    temperature=0.3,
                    progress_callback=on_progress,
                )
                progress_bar.progress(100, text="Complete")
                status_text.empty()
                st.session_state.eval_report = report
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")
                st.stop()

        report: EvaluationReport | None = st.session_state.eval_report
        if report is not None:
            st.markdown("---")

            # Score panel
            cls = "pass" if report.passed else "warn" if report.context_retention_score >= 0.75 else "fail"
            label = "Passed" if report.passed else "Below target"
            st.markdown(
                f"""
                <div class="score-panel">
                    <div class="score-number {cls}">{report.score_pct}%</div>
                    <div class="score-meta">
                        <span class="score-label">Context Retention Score</span>
                        <span class="score-status">{report.total_turns} turns &nbsp;·&nbsp; {report.memory_type} &nbsp;·&nbsp; {report.model}</span>
                        <span class="score-badge {cls}">{label} &nbsp;(target ≥ 91%)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Gauge
            colour_map = {"pass": "#3fb950", "warn": "#d29922", "fail": "#f85149"}
            gauge_colour = colour_map[cls]
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=report.score_pct,
                delta={"reference": 91, "valueformat": ".1f", "font": {"size": 14}},
                number={"suffix": "%", "font": {"size": 44, "color": gauge_colour}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#484f58", "tickwidth": 1,
                             "tickfont": {"color": "#8b949e", "size": 11}},
                    "bar": {"color": gauge_colour, "thickness": 0.22},
                    "bgcolor": "#0d1117",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 60],  "color": "#1a0d0d"},
                        {"range": [60, 75], "color": "#1a1500"},
                        {"range": [75, 91], "color": "#0d1a2e"},
                        {"range": [91, 100],"color": "#0d2016"},
                    ],
                    "threshold": {
                        "line": {"color": "#8b949e", "width": 2},
                        "thickness": 0.8,
                        "value": 91,
                    },
                },
            ))
            fig_gauge.update_layout(
                height=260,
                margin=dict(t=10, b=0, l=20, r=20),
                paper_bgcolor="#0d1117",
                font_color="#c9d1d9",
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Recall breakdown table
            st.markdown("##### Recall breakdown")
            rows = []
            for r in report.recall_results:
                indicator = "Pass" if r.final_score >= 0.91 else "Partial" if r.final_score >= 0.6 else "Fail"
                rows.append({
                    "Category": r.fact_category,
                    "Score": round(r.final_score, 3),
                    "LLM judge": round(r.llm_score, 3),
                    "Keyword": round(r.keyword_score, 3),
                    "Weight": r.weight,
                    "Result": indicator,
                    "Keywords found": ", ".join(r.keywords_found) or "—",
                    "Reasoning": r.reasoning,
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Bar chart
            cats   = [r.fact_category for r in report.recall_results]
            scores = [r.final_score    for r in report.recall_results]
            bar_c  = [colour_map["pass"] if s >= 0.91 else colour_map["warn"] if s >= 0.6 else colour_map["fail"] for s in scores]

            fig_bar = go.Figure(go.Bar(
                x=cats, y=scores,
                marker_color=bar_c,
                text=[f"{s:.2f}" for s in scores],
                textposition="outside",
                textfont={"color": "#c9d1d9", "size": 11},
            ))
            fig_bar.add_hline(
                y=0.91, line_dash="dot", line_color="#484f58",
                annotation_text="91% target", annotation_font_color="#8b949e",
                annotation_position="top right",
            )
            fig_bar.update_layout(
                yaxis=dict(range=[0, 1.15], tickcolor="#21262d", gridcolor="#161b22",
                           tickfont={"color": "#8b949e"}, title=dict(text="Score", font={"color": "#8b949e"})),
                xaxis=dict(tickfont={"color": "#c9d1d9"}),
                plot_bgcolor="#0d1117",
                paper_bgcolor="#0d1117",
                height=320,
                margin=dict(t=10, b=10, l=10, r=10),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            # Conversation log
            with st.expander("Full evaluation conversation log"):
                for entry in report.conversation_log:
                    label_map = {"fact": "FACT", "distractor": "DISTRACTOR", "recall": "RECALL"}
                    st.markdown(
                        f"**Turn {entry['turn']}** &nbsp; `{label_map.get(entry['type'], entry['type'])}`"
                    )
                    st.markdown(f"> **User:** {entry['user']}")
                    st.markdown(f"> **Assistant:** {entry['assistant']}")
                    st.markdown("---")

            # Download
            report_dict = {
                "score": report.context_retention_score,
                "passed": report.passed,
                "total_turns": report.total_turns,
                "memory_type": report.memory_type,
                "provider": report.provider,
                "model": report.model,
                "recall_results": [r.__dict__ for r in report.recall_results],
            }
            st.download_button(
                "Download report (JSON)",
                data=json.dumps(report_dict, indent=2),
                file_name=f"eval_report_{datetime.now():%Y%m%d_%H%M%S}.json",
                mime="application/json",
            )


# ── Tab 3 · Memory Inspector ──────────────────────────────────────────────────

with tab_memory:
    st.markdown("#### Memory Inspector")
    st.markdown("Inspect the live memory state of the active chatbot session.")
    st.markdown("---")

    bot = st.session_state.chatbot

    if bot is None or bot.turn_count == 0:
        st.info("Start a conversation in the Chat tab to inspect memory.")
    else:
        st.markdown(
            f"""
            <div class="stat-strip">
                <div class="stat-item">
                    <span class="stat-label">Turns</span>
                    <span class="stat-value">{bot.turn_count}</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">~Tokens stored</span>
                    <span class="stat-value">{bot.get_token_count()}</span>
                </div>
                <div class="stat-item">
                    <span class="stat-label">Strategy</span>
                    <span class="stat-value" style="font-size:0.82rem;padding-top:4px">{_memory_cfg()["id"]}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Summary buffer
        summary = bot.get_memory_summary()
        st.markdown("##### Running summary")
        if summary:
            st.markdown(f'<div class="memory-box">{summary}</div>', unsafe_allow_html=True)
        else:
            st.caption("This memory strategy stores raw messages rather than a running summary.")

        # Raw messages
        st.markdown("##### Stored messages")
        messages = bot.get_memory_messages()
        if messages:
            for i, m in enumerate(messages):
                role = m.__class__.__name__.replace("Message", "")
                with st.expander(f"{role}  ·  message {i + 1}", expanded=False):
                    st.code(m.content, language=None)
        else:
            st.caption("No raw messages in buffer (summary-only mode).")

        # Full log table
        st.markdown("##### Conversation log")
        if bot.raw_history:
            st.dataframe(pd.DataFrame(bot.raw_history), use_container_width=True, hide_index=True)
