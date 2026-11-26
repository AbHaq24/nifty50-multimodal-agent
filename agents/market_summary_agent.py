from __future__ import annotations

import re
import time
from typing import Any
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import yfinance as yf

from agents.framework import GoalOrientedAgentLoop, EvaluationReport, LoopIterationRecord

_MARKET_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
CACHE_TTL_SECONDS = 300  # 5 minutes cache TTL


class MarketSummaryAgent:
    """Agent 2: Generates market trend summaries and visual charts for Nifty 50.

    Operates with the Goal-Oriented Agent loop (Generate -> Evaluate -> Plan).
    Features an in-memory TTL cache to save API latency on repeated requests.
    """

    name = "Market Summary & Graph Agent"
    symbol = "^NSEI"

    def __init__(self) -> None:
        self.expected_features = [
            "Start and end dates of the period",
            "Initial and final closing price values",
            "Absolute and percentage change",
            "Period High and Low values",
            "Trend assessment (bullish, bearish, or range-bound)",
            "Clean bullet-point formatting with readable markdown",
        ]
        self.loop = GoalOrientedAgentLoop(
            task_name="Nifty 50 Market Trend Summary & Technical Overview",
            expected_features=self.expected_features,
            target_score=0.90,
            max_iterations=3,
        )

    @staticmethod
    def parse_period(question: str) -> tuple[str, str]:
        """Extract a suitable yfinance period and a human label from the user query."""
        text = question.lower()
        if any(term in text for term in ("5 year", "5 years", "5y")):
            return "5y", "Last 5 Years"
        if any(term in text for term in ("2 year", "2 years", "2y")):
            return "2y", "Last 2 Years"
        if any(term in text for term in ("1 year", "year", "12 month", "1y")):
            return "1y", "Last 1 Year"
        if any(term in text for term in ("6 month", "half year", "6mo")):
            return "6mo", "Last 6 Months"
        if any(term in text for term in ("3 month", "quarter", "3mo")):
            return "3mo", "Last 3 Months"
        if any(term in text for term in ("1 month", "month", "30 day", "1mo")):
            return "1mo", "Last 1 Month"
        if any(term in text for term in ("2 week", "14 day", "fortnight")):
            return "1mo", "Last 2 Weeks"
        if any(term in text for term in ("1 week", "7 day", "5 day")):
            return "5d", "Last 5 Trading Days"
        return "1mo", "Last 1 Month"

    def fetch_history(self, period: str) -> tuple[pd.DataFrame, bool]:
        """Fetch historical data from Yahoo Finance, utilizing an in-memory TTL cache."""
        key = f"{self.symbol}_{period}"
        now = time.time()

        if key in _MARKET_CACHE:
            cached_time, cached_df = _MARKET_CACHE[key]
            if now - cached_time < CACHE_TTL_SECONDS:
                return cached_df.copy(deep=True), True

        ticker = yf.Ticker(self.symbol)
        history = ticker.history(period=period, interval="1d", auto_adjust=False)
        if history is None or history.empty:
            raise RuntimeError(f"No historical data returned for period '{period}'.")

        history = history.reset_index()
        date_col = "Date" if "Date" in history.columns else "Datetime"
        df = pd.DataFrame({
            "date": pd.to_datetime(history[date_col]).dt.strftime("%Y-%m-%d"),
            "open": history["Open"].round(2),
            "high": history["High"].round(2),
            "low": history["Low"].round(2),
            "close": history["Close"].round(2),
            "volume": history["Volume"].astype(int) if "Volume" in history.columns else 0,
        }).dropna(subset=["close"])

        _MARKET_CACHE[key] = (now, df)
        return df.copy(deep=True), False

    def create_chart(self, df: pd.DataFrame, title: str) -> go.Figure:
        """Generate an interactive Plotly chart with Close trend and volume bar."""
        fig = go.Figure()

        # Candlestick or line chart
        fig.add_trace(go.Scatter(
            x=df["date"],
            y=df["close"],
            mode="lines+markers",
            name="Closing Price",
            line=dict(color="#1f77b4", width=2.5),
            marker=dict(size=4),
        ))

        # Add High/Low range area
        fig.add_trace(go.Scatter(
            x=df["date"],
            y=df["high"],
            mode="lines",
            name="Day High",
            line=dict(color="#2ca02c", width=1, dash="dot"),
        ))

        fig.add_trace(go.Scatter(
            x=df["date"],
            y=df["low"],
            mode="lines",
            name="Day Low",
            line=dict(color="#d62728", width=1, dash="dot"),
        ))

        fig.update_layout(
            title=f"📈 Nifty 50 Index Trend ({title})",
            xaxis_title="Date",
            yaxis_title="Index Level (Points)",
            hovermode="x unified",
            margin=dict(l=20, r=20, t=50, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            template="plotly_white",
        )
        return fig

    def run(self, question: str, history: list[dict] | None = None) -> dict[str, Any]:
        """Run Agent 2 with data fetch, charting, and Goal-Oriented loop."""
        period, label = self.parse_period(question)

        try:
            df, cache_hit = self.fetch_history(period)
        except Exception as exc:
            return {
                "agent": self.name,
                "text": f"⚠️ Could not fetch market data for {label}: {exc}",
                "df": None,
                "chart": None,
                "cache_hit": False,
            }

        start_date = df["date"].iloc[0]
        end_date = df["date"].iloc[-1]
        start_val = df["close"].iloc[0]
        end_val = df["close"].iloc[-1]
        period_high = df["high"].max()
        period_low = df["low"].min()
        change = end_val - start_val
        pct_change = (change / start_val) * 100 if start_val else 0.0
        trend = "Bullish" if change > 0 else "Bearish" if change < 0 else "Flat / Neutral"

        data_context = (
            f"Symbol: NIFTY 50 (^NSEI)\n"
            f"Period: {label} (From {start_date} to {end_date})\n"
            f"Initial Close ({start_date}): {start_val:,.2f}\n"
            f"Final Close ({end_date}): {end_val:,.2f}\n"
            f"Period High: {period_high:,.2f}\n"
            f"Period Low: {period_low:,.2f}\n"
            f"Absolute Change: {change:+,.2f} points\n"
            f"Percentage Change: {pct_change:+.2f}%\n"
            f"Overall Trend: {trend}\n"
            f"Total Trading Sessions: {len(df)}"
        )

        # Include prior conversation context if available
        if history:
            recent_context = []
            for m in history[-3:]:
                if m.get("role") in ("user", "assistant"):
                    recent_context.append(f"{m['role'].title()}: {str(m.get('content', ''))[:200]}")
            if recent_context:
                data_context += "\n\nRecent Conversation History:\n" + "\n".join(recent_context)

        # Run Goal-Oriented Agent loop (Generate -> Evaluate -> Plan)
        summary_text, loop_history, eval_report = self.loop.run(
            query=question,
            context=data_context,
        )

        # Build Plotly chart
        chart = self.create_chart(df, label)

        return {
            "agent": self.name,
            "text": summary_text,
            "df": df,
            "chart": chart,
            "period": label,
            "cache_hit": cache_hit,
            "evaluation": eval_report,
            "loop_history": loop_history,
        }
