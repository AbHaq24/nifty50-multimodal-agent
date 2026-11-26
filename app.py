from __future__ import annotations

import importlib
import os
from typing import Any
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

import agents.framework
import agents.nifty_value_agent
import agents.market_summary_agent
import agents.rag_agent
import agents.coordinator

importlib.reload(agents.framework)
importlib.reload(agents.nifty_value_agent)
importlib.reload(agents.market_summary_agent)
importlib.reload(agents.rag_agent)
importlib.reload(agents.coordinator)

from agents.coordinator import Orchestrator
from agents.framework import EvaluationReport
from llm import has_api_key

load_dotenv()

st.set_page_config(
    page_title="Nifty 50 Agentic AI System",
    page_icon="📈",
    layout="wide",
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0

orchestrator = Orchestrator()

# Header
st.title("📈 Nifty 50 Agentic AI Multi-Agent System")
st.caption(
    "Orchestration Router · Agent 1 (Live Value via yfinance) · Agent 2 (Summary & Graph) · "
    "Agent 3 (Document RAG with Recursive Paragraph Chunking) · Goal-Oriented Loop"
)

# Sidebar
with st.sidebar:
    st.header("🎯 System Architecture")
    st.markdown(
        """
        **Orchestrator Router:**
        - Directs intent to the appropriate agent.

        **Agent 1: Nifty 50 Live Value**
        - Live market quote on the fly via Yahoo Finance (`^NSEI`).

        **Agent 2: Market Summary & Graph**
        - Trend analysis, Plotly graphs, and Goal-Oriented loop.

        **Agent 3: Document RAG Agent**
        - Recursive Paragraph Chunking on index methodology PDF & notes.

        ---
        **Knowledge Points 1.1 & 1.2:**
        - **Generate Agent:** Drafts initial/revised answer.
        - **Evaluate Agent:** Readability (0–1) & Feature Content (0–1).
        - **Planning Agent:** Formulates missing additions.
        - **Goal-Oriented Loop:** Iterates until score $\\ge$ 0.9.
        """
    )

    st.divider()

    if has_api_key():
        st.success("✅ Groq LLM API Key Active")
    else:
        st.warning("⚠️ No Groq API Key: System runs in safe local Reflex mode. Set `GROQ_API_KEY` in `.env` to enable full LLM generation and evaluation.")

    st.divider()
    st.subheader("🖼️ Upload a Chart Image (Multimodal)")
    uploaded_image = st.file_uploader(
        "Upload PNG, JPG or JPEG for chart analysis",
        type=["png", "jpg", "jpeg"],
        key=f"image_upload_{st.session_state.upload_key}",
    )

    if uploaded_image:
        st.image(
            uploaded_image,
            caption="Image attached for multimodal analysis",
            use_container_width=True,
        )
        if st.button("Remove Image", use_container_width=True):
            st.session_state.upload_key += 1
            st.rerun()

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


def render_evaluation_expander(eval_report: Any, loop_history: list | None) -> None:
    """Render the Goal-Oriented Agentic Loop grading and evaluation details."""
    if not eval_report:
        return

    simplicity = getattr(eval_report, "simplicity_score", 0.0)
    feature = getattr(eval_report, "feature_score", 0.0)
    overall = getattr(eval_report, "overall_score", 0.0)
    missing = getattr(eval_report, "missing_items", [])
    deductions = getattr(eval_report, "deductions", [])
    feedback = getattr(eval_report, "feedback", "")
    best_iteration = getattr(eval_report, "best_iteration", 1)

    with st.expander("🤖 Agentic Framework: Evaluation & Planning Loop Details", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.metric("Simplicity / Readability", f"{simplicity:.2f} / 1.0")
        c2.metric("Feature Completeness", f"{feature:.2f} / 1.0")
        c3.metric("Overall Evaluation Score", f"{overall:.2f} / 1.0")

        st.caption(
            "**Grading Criteria Applied:** Simplicity (0 to 1 for readability) | "
            "Feature Content: 1.0 (all present), 0.8 (minor missing -0.20), 0.6 (moderate missing -0.40), <=0.2 (major missing -0.80)."
        )

        # Points Dropped / Deductions Breakdown
        if deductions and deductions != ["Full score achieved (1.00 / 1.00) — No point deductions."]:
            st.markdown("#### 📉 Points Dropped / Deductions Breakdown:")
            for d in deductions:
                st.warning(f"❌ {d}")
        else:
            st.success("✅ **Full Points Awarded (1.00 / 1.00):** No point deductions.")

        if feedback:
            st.markdown(f"**Evaluator Feedback:** {feedback}")

        if missing:
            st.error(f"**Missing Components Identified:** {', '.join(missing)}")

        if loop_history and len(loop_history) > 1:
            st.divider()
            st.markdown(
                f"#### 🔄 Loop Optimization (Max 3 Loops) — Selected Best: **Pass {best_iteration}**"
            )
            st.caption("If a later loop scores lower than an earlier loop, the system automatically returns the highest-scoring iteration.")
            for record in loop_history:
                is_selected = " ⭐ *(Selected Best)*" if record.iteration == best_iteration else ""
                st.markdown(
                    f"- **Pass {record.iteration}{is_selected}:** Overall: `{record.evaluation.overall_score:.2f}` "
                    f"| Simplicity: `{record.evaluation.simplicity_score:.2f}` "
                    f"| Features: `{record.evaluation.feature_score:.2f}`"
                )
                if record.planning_instructions:
                    st.caption(f"  *Planning Agent Instructions:* {record.planning_instructions}")


def display_message(msg: dict[str, Any], chart_key: str) -> None:
    """Render a conversation message with markdown, data tables, and Plotly charts."""
    role = msg.get("role", "assistant")
    with st.chat_message(role):
        if role == "assistant" and msg.get("route"):
            st.badge = msg.get("route")
            st.caption(f"🧭 Routed to: **{msg.get('route')}**")

        # Display Cache Hit / Miss indicator if present
        if role == "assistant" and "cache_hit" in msg and msg["cache_hit"] is not None:
            if msg["cache_hit"]:
                st.success("⚡ **Cache HIT** — Loaded instantly from in-memory TTL cache (0 fetch latency)")
            else:
                st.info("🌐 **Cache MISS** — Fetched fresh data and cached for subsequent queries")

        st.markdown(msg.get("content", ""))

        # Display dataframe if present
        df = msg.get("df")
        if isinstance(df, pd.DataFrame) and not df.empty:
            st.dataframe(df, use_container_width=True, hide_index=True)

        # Display Plotly chart if present
        chart = msg.get("chart")
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True, key=chart_key)

        # Display evaluation metrics if present
        if msg.get("evaluation"):
            render_evaluation_expander(msg.get("evaluation"), msg.get("loop_history"))


# Render chat history
for idx, saved_message in enumerate(st.session_state.messages):
    display_message(saved_message, chart_key=f"history_chart_{idx}")

# Chat input
prompt = st.chat_input("Ask for Nifty 50 value, summary & graph, or methodology questions from documents...")

if prompt:
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    display_message(user_msg, chart_key=f"user_chart_{len(st.session_state.messages)}")

    history_before_query = st.session_state.messages[:-1]
    img_bytes = uploaded_image.getvalue() if uploaded_image else None
    img_mime = uploaded_image.type if uploaded_image else "image/png"

    with st.chat_message("assistant"):
        with st.spinner("Orchestrator directing your query to the specialized agent..."):
            result = orchestrator.run(
                question=prompt,
                history=history_before_query,
                image_bytes=img_bytes,
                image_mime=img_mime,
            )

        response_text = result.get("text", "No response returned.")
        route_label = result.get("route", result.get("agent", "Agent"))
        st.caption(f"🧭 Routed to: **{route_label}**")

        # Display Cache Hit / Miss indicator
        if "cache_hit" in result and result["cache_hit"] is not None:
            if result["cache_hit"]:
                st.success("⚡ **Cache HIT** — Loaded instantly from in-memory TTL cache (0 fetch latency)")
            else:
                st.info("🌐 **Cache MISS** — Fetched fresh data and cached for subsequent queries")

        st.markdown(response_text)

        df = result.get("df")
        if isinstance(df, pd.DataFrame) and not df.empty:
            st.dataframe(df, use_container_width=True, hide_index=True)

        chart = result.get("chart")
        if chart is not None:
            st.plotly_chart(chart, use_container_width=True, key=f"new_chart_{len(st.session_state.messages)}")

        if result.get("evaluation"):
            render_evaluation_expander(result.get("evaluation"), result.get("loop_history"))

    saved_assistant_msg = {
        "role": "assistant",
        "content": response_text,
        "agent": result.get("agent"),
        "route": route_label,
        "cache_hit": result.get("cache_hit"),
        "df": df,
        "chart": chart,
        "evaluation": result.get("evaluation"),
        "loop_history": result.get("loop_history"),
    }
    st.session_state.messages.append(saved_assistant_msg)
