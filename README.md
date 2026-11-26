# Nifty 50 Multimodal AI Agent

A multi-agent Streamlit application for Indian equity index intelligence (**Nifty 50 / `^NSEI`**), combining live market quotes, historical trend visualization, PDF/Markdown Retrieval-Augmented Generation (RAG), multimodal chart image analysis, and an iterative Goal-Oriented evaluation loop.

---

## Problem Statement & Objectives

Market analysts and learners often switch between separate tools to check live index levels, analyze multi-period price trends, read dense index-methodology documentation, and interpret chart screenshots. This project unifies those workflows behind a single conversational interface that:

1. **Routes user intent automatically** across specialized agents using an `Orchestrator` router with conversational follow-up awareness.
2. **Fetches live and historical Nifty 50 data** on the fly via Yahoo Finance (`yfinance`) with an in-memory TTL cache (`300s`).
3. **Answers index-methodology questions** grounded in local PDF and Markdown documents using recursive paragraph chunking and TF-IDF cosine retrieval.
4. **Analyzes uploaded chart images** (`PNG`, `JPG`, `JPEG`) via a vision-capable Groq-hosted model.
5. **Evaluates and refines generated answers** through a Generate → Evaluate → Plan feedback loop (`target_score = 0.90`, up to `3` iterations), with a safe local Reflex fallback when no API key is configured.

---

## Key Features

- **Orchestrator Router (`agents/coordinator.py`):** Directs each request to the appropriate agent based on image attachment, query intent, and session history.
- **Agent 1 — Live Nifty 50 Value (`agents/nifty_value_agent.py`):** Retrieves the latest `^NSEI` price, open, high, low, previous close, change, percentage change, and volume.
- **Agent 2 — Market Summary & Graph (`agents/market_summary_agent.py`):** Parses requested timeframes (5 days up to 5 years), caches market series in memory with a 5-minute TTL, renders interactive Plotly charts, and refines trend commentary via the Goal-Oriented Loop.
- **Agent 3 — Document RAG (`agents/rag_agent.py`):** Extracts text from `knowledge_base/Method_NIFTY_Equity_Indices.pdf` (`pypdf`) and `knowledge_base/nifty50_basics.md`, splits text via recursive paragraph chunking (`max_chunk_size=800`, `chunk_overlap=150`), retrieves top passages with TF-IDF + cosine similarity, and generates grounded answers.
- **Multimodal Chart Analysis (`llm.py`):** Sends uploaded chart screenshots to a vision-capable model via the OpenAI-compatible Groq Responses API.
- **Goal-Oriented Agent Loop (`agents/framework.py`):** Scores responses on **Simplicity / Readability** (`0.0–1.0`) and **Feature Completeness** (`0.0–1.0`), generates planning revisions if below `0.90`, sanitizes accidental raw JSON/code leakage, and selects the highest-scoring pass.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend UI** | Streamlit |
| **Market Data & Charts** | `yfinance`, Pandas, NumPy, Plotly |
| **RAG & Document Parsing** | `pypdf`, Scikit-learn (`TfidfVectorizer`, `cosine_similarity`) |
| **LLM & Vision Integration** | `openai` SDK (Groq OpenAI-compatible endpoint), `python-dotenv` |
| **Testing** | Pytest |

---

## Architecture

```text
User Query (+ Optional Chart Image)
               │
               ▼
      Orchestrator Router (agents/coordinator.py)
       ├──► Image Attached ──► Multimodal Vision (llm.py)
       ├──► Live Quote     ──► Agent 1: NiftyValueAgent (yfinance ^NSEI)
       ├──► Summary/Chart  ──► Agent 2: MarketSummaryAgent (Plotly + TTL Cache + Loop)
       └──► Index Docs     ──► Agent 3: RAGAgent (pypdf + Recursive Chunking + TF-IDF + Loop)
```

---

## Folder Structure

```text
.
├── app.py                              # Streamlit UI, sidebar controls, and chat state
├── llm.py                              # Groq-compatible text & vision API client
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template
├── agents/
│   ├── __init__.py
│   ├── coordinator.py                  # Orchestrator intent & follow-up router
│   ├── framework.py                    # GoalOrientedAgentLoop (Generate → Evaluate → Plan)
│   ├── nifty_value_agent.py            # Agent 1: live Nifty 50 quote lookup
│   ├── market_summary_agent.py         # Agent 2: trend summaries, Plotly charts, TTL cache
│   └── rag_agent.py                    # Agent 3: PDF/Markdown chunking & TF-IDF RAG
├── knowledge_base/
│   ├── Method_NIFTY_Equity_Indices.pdf # NSE Nifty index methodology reference
│   └── nifty50_basics.md               # Core Nifty 50 reference notes
└── tests/
    ├── test_agentic_framework.py       # Goal-oriented loop & sanitizer unit tests
    ├── test_rag_retrieval.py           # Recursive chunking & TF-IDF retrieval tests
    └── test_routing_and_ranges.py      # Orchestrator routing & timeframe parsing tests
```

---

## Installation & Setup

### 1. Clone the repository

```powershell
git clone https://github.com/AbHaq24/nifty50-multimodal-agent.git
cd nifty50-multimodal-agent
```

### 2. Create a virtual environment and install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` and add your Groq API key (obtainable from [console.groq.com/keys](https://console.groq.com/keys)):

```env
GROQ_API_KEY=your_groq_api_key_here
LLM_BASE_URL=https://api.groq.com/openai/v1
GROQ_TEXT_MODEL=openai/gpt-oss-120b
GROQ_VISION_MODEL=qwen/qwen3.8-27b
```

> **Note:** Never commit `.env` to version control. When `GROQ_API_KEY` is omitted, Agents 1, 2, and 3 still run using safe local Reflex fallbacks (though Multimodal Vision requires an API key).

---

## Running the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Example Prompts
- `What is the current Nifty 50 value?`
- `Show a market summary and graph for the last 6 months.`
- `Explain the eligibility criteria and rebalancing rules for Nifty 50.`
- *(Upload a PNG/JPG chart)* `Describe the visible trend without guessing unreadable values.`

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

---

## Notes & Disclaimer

- Live and historical market values depend on Yahoo Finance (`^NSEI`) availability.
- This project is built for educational and demonstration purposes and does not constitute investment advice.
