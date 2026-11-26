from __future__ import annotations

import re
from typing import Any

from agents.nifty_value_agent import NiftyValueAgent
from agents.market_summary_agent import MarketSummaryAgent
from agents.rag_agent import RAGAgent
from llm import LLMNotConfiguredError, analyze_image, ask_llm, has_api_key


class Orchestrator:
    """Orchestrator whose only responsibility is routing user requests to the correct agent:

      - Agent 1: Nifty 50 live market value lookup
      - Agent 2: Market trend summary or graph generation
      - Agent 3: Document RAG knowledge retrieval from indexed PDF/notes
    """

    def __init__(self) -> None:
        self.agent_1 = NiftyValueAgent()
        self.agent_2 = MarketSummaryAgent()
        self.agent_3 = RAGAgent()

    @staticmethod
    def route(
        question: str,
        has_image: bool = False,
        history: list[dict] | None = None,
    ) -> str:
        """Determines the target agent: 'agent_1', 'agent_2', 'agent_3', or 'multimodal'.

        Leverages session history to handle contextual follow-up requests.
        """
        if has_image:
            return "multimodal"

        text = question.strip().lower()

        # Route to Agent 2: Summary or Graph requests
        summary_or_graph_keywords = (
            "graph", "chart", "plot", "trend", "summary", "summarize",
            "performance", "historical", "overview", "visualize", "candlestick",
            "last 5 days", "last week", "last month", "last 3 months",
            "last 6 months", "last 1 year", "last 5 years", "past month",
            "past year", "monthly", "weekly", "yearly", "movements"
        )
        if any(keyword in text for keyword in summary_or_graph_keywords):
            return "agent_2"

        # Check session history for conversational follow-ups
        if history:
            last_route = None
            for prev in reversed(history):
                if prev.get("role") == "assistant" and prev.get("route"):
                    last_route = prev.get("route")
                    break

            if last_route:
                # Follow-ups to Agent 2 (e.g., "now show for 1 year", "what about last 6 months instead?")
                if "Agent 2" in last_route and any(w in text for w in ("instead", "now", "what about", "how about", "change to", "switch to", "month", "year", "week", "days")):
                    return "agent_2"
                # Follow-ups to Agent 3 (e.g., "what about its liquidity?", "and how does the cap work for that?")
                if "Agent 3" in last_route and any(w in text for w in ("what about", "how about", "and for", "why is that", "explain that", "does it apply")):
                    return "agent_3"

        # Route to Agent 3: Document RAG / Index Methodology / Sectors / Constituents / Rules
        rag_doc_keywords = (
            "company", "companies", "constituent", "constituents", "sector", "sectors",
            "bucket", "basket", "stock in", "stocks in", "included in", "membership",
            "mobility", "automotive", "auto sector", "bank", "banking", "it sector", "pharma",
            "energy", "metal", "fmcg", "document", "pdf", "rag", "methodology", "criteria",
            "eligible", "eligibility", "selection", "formula", "rebalance", "rebalancing",
            "free float", "capping", "weight", "weightage", "impact cost",
            "trading frequency", "what is nifty", "explain nifty", "definition",
            "rules", "derivative", "liquidity", "investible weight factor",
            "semi-annual", "index maintenance", "which all", "who are in", "list of",
            "which stocks", "which companies", "tell me about", "details of"
        )
        if any(keyword in text for keyword in rag_doc_keywords):
            return "agent_3"

        # Route to Agent 1: Current / Live Numerical Market Price or Quote
        live_value_phrases = (
            "nifty 50 value", "nifty value", "current nifty", "today's nifty",
            "today nifty", "live nifty", "latest nifty", "latest value",
            "current value", "current level", "nifty price", "today's price",
            "current price", "stock price", "market price", "index value",
            "what is nifty at", "nifty 50 level", "where is nifty trading",
            "live price", "nifty 50 quote", "live quote", "market quote",
            "today's live", "current market value"
        )
        if any(phrase in text for phrase in live_value_phrases):
            return "agent_1"

        # Check for price/value words combined with live/current/today/latest
        has_price_word = any(w in text for w in ("value", "price", "level", "quote", "rate"))
        has_time_word = any(w in text for w in ("live", "current", "today", "now", "latest", "at"))
        if has_price_word and has_time_word:
            return "agent_1"

        # Default fallback: Document RAG knowledge
        return "agent_3"

    def run(
        self,
        question: str,
        *args: Any,
        history: list[dict] | None = None,
        image_bytes: bytes | None = None,
        image_mime: str = "image/png",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Routes the request to Agent 1, Agent 2, or Agent 3."""
        if history is None and "history" in kwargs:
            history = kwargs["history"]
        if image_bytes is None and "image_bytes" in kwargs:
            image_bytes = kwargs["image_bytes"]
        if image_mime == "image/png" and "image_mime" in kwargs:
            image_mime = kwargs["image_mime"]

        target_route = self.route(
            question,
            has_image=image_bytes is not None,
            history=history,
        )

        if target_route == "multimodal":
            try:
                answer = analyze_image(
                    question=question or "Analyze this chart image and explain the trend.",
                    image_bytes=image_bytes,
                    mime_type=image_mime,
                )
                return {
                    "agent": "Multimodal Vision Agent",
                    "text": answer,
                    "route": "multimodal",
                }
            except Exception as exc:
                return {
                    "agent": "Multimodal Vision Agent",
                    "text": f"⚠️ Image analysis error: {exc}",
                    "route": "multimodal",
                }

        if target_route == "agent_1":
            result = self.agent_1.run(question)
            result["route"] = "Agent 1 (Live Nifty 50 Value)"
            return result

        if target_route == "agent_2":
            result = self.agent_2.run(question, history=history)
            result["route"] = "Agent 2 (Market Summary & Graph)"
            return result

        if target_route == "agent_3":
            result = self.agent_3.run(question, history=history)
            result["route"] = "Agent 3 (Document RAG Agent)"
            return result

        # Fallback to Agent 3
        result = self.agent_3.run(question, history=history)
        result["route"] = "Agent 3 (Document RAG Agent)"
        return result


# Retain Coordinator alias for backward compatibility
Coordinator = Orchestrator
