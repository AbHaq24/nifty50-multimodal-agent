# Nifty 50 Multimodal Agent Chat — MGI Assignment

A small Streamlit application demonstrating three agents with plain Python (no LangChain or LangGraph):

1. **Data Fetcher Agent** — downloads daily Nifty 50 history for up to five years using `yfinance` and stores it in SQLite.
2. **SQL and Multimodal Agent** — converts natural-language questions into read-only SQLite queries using a Groq-hosted LLM, displays the resulting DataFrame and plots price fields. It can also analyze an uploaded PNG/JPG with a vision-capable model.
3. **RAG Knowledge Agent** — retrieves relevant paragraphs from `knowledge_base/` using TF-IDF and asks the LLM to answer from those passages.

The coordinator is a small Python router. Streamlit session state stores chat history, and market-data SQL results are cached for five minutes with a data-version key so refreshed data does not reuse stale results. Speech input/output is intentionally out of scope.

## 1. Requirements

- Windows + VS Code
- Python 3.11–3.13 recommended
- Internet access for the initial market-data fetch and model API calls
- A Groq API key for LLM-generated SQL, LLM RAG answers and image understanding. Without a key, the app uses a safe rule-based SQL fallback and shows retrieved RAG passages.

## 2. Install on Windows PowerShell

Open this project folder in VS Code. In the terminal, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` in VS Code and paste your own key after `GROQ_API_KEY=`. Keep `.env` private; do not commit it or include it in screenshots. You can create/manage a Groq key at https://console.groq.com/keys.

## 3. Run the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The browser should open the Streamlit chat UI. On first launch the app tries to download five years of market history. If that fails, it creates **synthetic demo data** so that the UI can still be tested; it labels this data clearly as not actual market prices. Use **Refresh live data** in the sidebar to retry the external data download.

## 4. Demo prompts

- `Show the closing price for the last 30 days.`
- `Now show only the last two weeks.`
- `Show open, high, low, close and volume for the last 90 days.`
- `What does trading volume mean?`
- `Explain the difference between open and closing price.`
- Upload a PNG/JPG chart and ask `Describe the visible trend. Do not guess values that are not readable.`

## 5. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Project files

```text
app.py                      Streamlit interface and session history
agents/coordinator.py       Routes requests to agents
agents/data_agent.py        Data-fetching tool agent
agents/sql_agent.py         Natural-language SQL + SQL safety validation
agents/rag_agent.py         TF-IDF retrieval + grounded answer
market_data.py              Yahoo Finance download and labeled demo fallback
db.py                       SQLite schema and read-only query execution
llm.py                       Groq-compatible text and vision API calls
knowledge_base/              Local RAG documents
tests/                       Basic validation tests
```

## Notes and limitations

- Market data availability and historical field definitions depend on the external provider.
- Five years means calendar time; the number of records will be lower because markets are closed on weekends and holidays.
- SQL is restricted to read-only queries against `nifty50_prices`, but this is still an educational prototype and should be reviewed before public deployment.
- This is for learning and demonstration, not investment advice.
