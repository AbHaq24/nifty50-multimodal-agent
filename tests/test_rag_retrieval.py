from agents.rag_agent import recursive_paragraph_split, retrieve_relevant_chunks


def test_recursive_paragraph_split_basic():
    sample_text = (
        "Paragraph one discusses index eligibility.\n\n"
        "Paragraph two discusses trading frequency and market capitalization.\n\n"
        "Paragraph three discusses rebalancing schedules."
    )
    chunks = recursive_paragraph_split(sample_text, max_chunk_size=100, chunk_overlap=20)
    assert len(chunks) >= 3
    assert "Paragraph one" in chunks[0]


def test_recursive_chunking_preserves_sentences():
    text = "First sentence here. Second sentence follows. Third sentence wraps up."
    chunks = recursive_paragraph_split(text, max_chunk_size=50, chunk_overlap=10)
    assert len(chunks) >= 2
    # Ensure chunks aren't broken mid-word
    for chunk in chunks:
        assert not chunk.endswith(" firs")


def test_retrieves_relevant_chunks_from_knowledge_base():
    results = retrieve_relevant_chunks("What is the eligibility criteria for Nifty 50?", top_k=3)
    assert len(results) > 0
    assert any("Method_NIFTY_Equity_Indices.pdf" in r["source"] or "nifty" in r["source"].lower() for r in results)
