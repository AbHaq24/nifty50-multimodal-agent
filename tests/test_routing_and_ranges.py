from agents.coordinator import Orchestrator
from agents.market_summary_agent import MarketSummaryAgent


def test_nifty_value_request_routes_to_agent_1():
    assert Orchestrator.route("What is the current nifty 50 value?") == "agent_1"
    assert Orchestrator.route("Give me today's nifty 50 price") == "agent_1"
    assert Orchestrator.route("live nifty price") == "agent_1"


def test_summary_or_graph_routes_to_agent_2():
    assert Orchestrator.route("Show me a summary of nifty 50 for the last 1 month") == "agent_2"
    assert Orchestrator.route("Plot nifty 50 chart for last 3 months") == "agent_2"
    assert Orchestrator.route("Generate graph for past year") == "agent_2"
    assert Orchestrator.route("Summarize performance for last 6 months") == "agent_2"


def test_document_rag_routes_to_agent_3():
    assert Orchestrator.route("What are the eligibility criteria for Nifty 50?") == "agent_3"
    assert Orchestrator.route("Explain free float methodology from the document") == "agent_3"
    assert Orchestrator.route("What does the pdf say about semi-annual rebalancing?") == "agent_3"
    assert Orchestrator.route("for nifty mobility sector which all companies do we have in bucket of nifty 50") == "agent_3"
    assert Orchestrator.route("Which auto companies are part of nifty index?") == "agent_3"


def test_agent_2_period_parsing():
    assert MarketSummaryAgent.parse_period("Show last 5 years graph")[0] == "5y"
    assert MarketSummaryAgent.parse_period("Summary of last 6 months")[0] == "6mo"
    assert MarketSummaryAgent.parse_period("Plot chart for last 1 month")[0] == "1mo"
    assert MarketSummaryAgent.parse_period("Give 5 days trend")[0] == "5d"
