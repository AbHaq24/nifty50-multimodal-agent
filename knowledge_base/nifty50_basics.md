# Nifty 50 basics

The Nifty 50 is an Indian equity market index designed to represent a diversified group of large, liquid companies listed on the National Stock Exchange of India (NSE). Index membership and weightings are governed by NSE Indices rules and can change over time. Consult official NSE Indices materials for current constituents and methodology.

# OHLC market fields

Open is the first traded price reported for a trading session. High is the highest reported traded price during the session. Low is the lowest reported traded price during the session. Close is the session's closing value reported by the data provider. These fields describe different aspects of price movement during a trading day.

# Trading volume

Volume represents the quantity of units traded as reported by a market-data provider. For an index such as Nifty 50, volume handling and availability can differ from the volume of a single listed stock. Always check the selected provider's field definitions before interpreting volume values.

# Historical data and date ranges

A historical query should make its date range explicit. Common examples include the last 14 days (two weeks), 30 days, 90 days, or five years. The last N calendar days are not necessarily N trading sessions because markets close on weekends and holidays. Results depend on the dates and fields available in the local database.

# This application's data workflow

The Data Fetcher Agent downloads historical daily records into a local SQLite database. The SQL and Multimodal Agent converts natural-language market-data requests into read-only SQL, validates the query, and displays matching rows in a table. It can also send a user-uploaded image to a vision-capable model when an API key is configured. The RAG Knowledge Agent uses TF-IDF similarity to retrieve relevant paragraphs from the local knowledge base before composing an answer.

# Session history and caching

Session history keeps recent messages available so a follow-up like "now show two weeks" can be interpreted in context. Caching reuses eligible computed outputs to reduce repeated work. These are different concepts: conversational memory is about context, while caching is about reuse and efficiency. This prototype stores chat history in the active Streamlit session and uses Streamlit's data cache for market-data functions.

# Educational-use note

Historical data and automated summaries are for learning and software demonstration. They are not investment advice. Check the source, timestamps, and data definitions before relying on any market information.
