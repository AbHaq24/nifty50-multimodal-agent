from __future__ import annotations

from datetime import datetime
from typing import Any
import pandas as pd
import yfinance as yf


class NiftyValueAgent:
    """Agent 1: Fetches live Nifty 50 market data on the fly directly using yfinance."""

    name = "Nifty 50 Live Value Agent"
    symbol = "^NSEI"

    def fetch_live_quote(self) -> dict[str, Any]:
        """Fetch the most recent market quote for Nifty 50 directly from Yahoo Finance."""
        ticker = yf.Ticker(self.symbol)
        history = ticker.history(period="5d", interval="1d", auto_adjust=False)

        if history is None or history.empty:
            raise RuntimeError("Unable to fetch live Nifty 50 data from Yahoo Finance.")

        latest = history.iloc[-1]
        prev = history.iloc[-2] if len(history) > 1 else latest

        current_price = float(latest["Close"])
        prev_close = float(prev["Close"]) if len(history) > 1 else float(latest["Open"])
        change = current_price - prev_close
        pct_change = (change / prev_close) * 100 if prev_close else 0.0

        latest_date = history.index[-1]
        date_str = latest_date.strftime("%d-%b-%Y") if hasattr(latest_date, "strftime") else str(latest_date)

        return {
            "symbol": "NIFTY 50 (^NSEI)",
            "date": date_str,
            "current_price": round(current_price, 2),
            "open": round(float(latest["Open"]), 2),
            "high": round(float(latest["High"]), 2),
            "low": round(float(latest["Low"]), 2),
            "previous_close": round(prev_close, 2),
            "change": round(change, 2),
            "pct_change": round(pct_change, 2),
            "volume": int(latest.get("Volume", 0)),
            "raw_history": history.tail(5),
        }

    def run(self, question: str = "") -> dict[str, Any]:
        """Execute Agent 1 to get live Nifty 50 data and format a readable response."""
        try:
            quote = self.fetch_live_quote()
        except Exception as exc:
            return {
                "agent": self.name,
                "text": f"⚠️ Could not retrieve live Nifty 50 quote right now: {exc}",
                "data": None,
            }

        direction = "🟢" if quote["change"] >= 0 else "🔴"
        sign = "+" if quote["change"] >= 0 else ""

        formatted_text = (
            f"### {direction} NIFTY 50 Live Market Value\n\n"
            f"**Current Level:** `{quote['current_price']:,.2f}` "
            f"({sign}{quote['change']:,.2f} / **{sign}{quote['pct_change']:.2f}%**)\n\n"
            f"**Key Trading Metrics ({quote['date']}):**\n"
            f"- **Day's Range:** `{quote['low']:,.2f}` — `{quote['high']:,.2f}`\n"
            f"- **Opening Price:** `{quote['open']:,.2f}`\n"
            f"- **Previous Close:** `{quote['previous_close']:,.2f}`\n"
            f"- **Trading Volume:** `{quote['volume']:,}` units\n\n"
            f"*Data fetched on the fly via Yahoo Finance (`^NSEI`).*"
        )

        # Prepare a clean DataFrame for UI rendering
        df_display = pd.DataFrame([
            {
                "Metric": "Current Price",
                "Value": f"{quote['current_price']:,.2f}",
            },
            {
                "Metric": "Change",
                "Value": f"{sign}{quote['change']:,.2f} ({sign}{quote['pct_change']:.2f}%)",
            },
            {
                "Metric": "Open",
                "Value": f"{quote['open']:,.2f}",
            },
            {
                "Metric": "Day High",
                "Value": f"{quote['high']:,.2f}",
            },
            {
                "Metric": "Day Low",
                "Value": f"{quote['low']:,.2f}",
            },
            {
                "Metric": "Previous Close",
                "Value": f"{quote['previous_close']:,.2f}",
            },
        ])

        return {
            "agent": self.name,
            "text": formatted_text,
            "quote": quote,
            "df": df_display,
        }
