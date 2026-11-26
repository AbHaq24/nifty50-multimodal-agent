from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from agents.framework import GoalOrientedAgentLoop, EvaluationReport, LoopIterationRecord

KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge_base"


# ============================================================================
# Recursive Paragraph Chunking Implementation
# ============================================================================

def recursive_paragraph_split(
    text: str,
    max_chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    r"""Splits long text into coherent chunks using recursive paragraph boundaries.

    Hierarchy:
      1. Paragraph break: '\n\n'
      2. Line break: '\n'
      3. Sentence boundary: regex r'(?<=[.!?])\s+'
      4. Word boundary: ' '
    """
    clean_text = text.strip()
    if not clean_text:
        return []

    # If the text is already smaller than max_chunk_size, return it as one chunk
    if len(clean_text) <= max_chunk_size:
        return [clean_text]

    def _split_into_atomic_units(content: str) -> list[str]:
        # Step 1: Split by double newlines
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        units: list[str] = []

        for para in paragraphs:
            if len(para) <= max_chunk_size:
                units.append(para)
            else:
                # Step 2: Split by single newline
                lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
                for line in lines:
                    if len(line) <= max_chunk_size:
                        units.append(line)
                    else:
                        # Step 3: Split by sentence
                        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
                        for sentence in sentences:
                            if len(sentence) <= max_chunk_size:
                                units.append(sentence)
                            else:
                                # Step 4: Split by words as final fallback
                                words = sentence.split(" ")
                                temp_word_chunk: list[str] = []
                                temp_len = 0
                                for w in words:
                                    if temp_len + len(w) + 1 <= max_chunk_size:
                                        temp_word_chunk.append(w)
                                        temp_len += len(w) + 1
                                    else:
                                        if temp_word_chunk:
                                            units.append(" ".join(temp_word_chunk))
                                        temp_word_chunk = [w]
                                        temp_len = len(w)
                                if temp_word_chunk:
                                    units.append(" ".join(temp_word_chunk))
        return units

    atomic_units = _split_into_atomic_units(clean_text)

    # Step 5: Merge atomic units into chunks with overlap
    chunks: list[str] = []
    current_chunk: list[str] = []
    current_len = 0

    for unit in atomic_units:
        unit_len = len(unit)
        if current_len + unit_len + 2 <= max_chunk_size:
            current_chunk.append(unit)
            current_len += unit_len + 2
        else:
            if current_chunk:
                merged = "\n\n".join(current_chunk)
                chunks.append(merged)
                # Overlap: keep the trailing unit(s) if within overlap size
                overlap_units: list[str] = []
                overlap_len = 0
                for prev in reversed(current_chunk):
                    if overlap_len + len(prev) <= chunk_overlap:
                        overlap_units.insert(0, prev)
                        overlap_len += len(prev)
                    else:
                        break
                current_chunk = overlap_units
                current_len = overlap_len

            current_chunk.append(unit)
            current_len += unit_len + 2

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


# ============================================================================
# Document Loading & Retrieval
# ============================================================================

_CHUNKED_DOCUMENTS_CACHE: list[dict[str, Any]] | None = None


def load_documents_with_recursive_chunking(force_reload: bool = False) -> list[dict[str, Any]]:
    """Loads PDFs and Markdown documents from knowledge_base using Recursive Paragraph Chunking.

    Caches results in memory for high-performance subsequent queries.
    """
    global _CHUNKED_DOCUMENTS_CACHE
    if _CHUNKED_DOCUMENTS_CACHE is not None and not force_reload:
        return _CHUNKED_DOCUMENTS_CACHE

    documents: list[dict[str, Any]] = []

    if not KNOWLEDGE_DIR.exists():
        return documents

    for path in sorted(KNOWLEDGE_DIR.iterdir()):
        if not path.is_file():
            continue

        if path.suffix.lower() == ".md":
            try:
                raw_text = path.read_text(encoding="utf-8")
                chunks = recursive_paragraph_split(raw_text, max_chunk_size=800, chunk_overlap=150)
                for idx, chunk_text in enumerate(chunks, start=1):
                    documents.append({
                        "source": f"{path.name} (Section/Chunk {idx})",
                        "file": path.name,
                        "text": chunk_text,
                    })
            except Exception as exc:
                print(f"Error reading MD {path.name}: {exc}")

        elif path.suffix.lower() == ".pdf":
            try:
                reader = PdfReader(str(path))
                for page_num, page in enumerate(reader.pages, start=1):
                    page_text = page.extract_text() or ""
                    if not page_text.strip():
                        continue
                    chunks = recursive_paragraph_split(page_text, max_chunk_size=800, chunk_overlap=150)
                    for chunk_idx, chunk_text in enumerate(chunks, start=1):
                        documents.append({
                            "source": f"{path.name} (Page {page_num}, Chunk {chunk_idx})",
                            "file": path.name,
                            "page": page_num,
                            "text": chunk_text,
                        })
            except Exception as exc:
                print(f"Error reading PDF {path.name}: {exc}")

    _CHUNKED_DOCUMENTS_CACHE = documents
    return documents


def retrieve_relevant_chunks(question: str, top_k: int = 5) -> list[dict[str, Any]]:
    """TF-IDF Cosine Similarity retriever for knowledge base chunks."""
    docs = load_documents_with_recursive_chunking()
    if not docs:
        return []

    corpus = [doc["text"] for doc in docs]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus + [question])

    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()

    q_lower = question.lower()
    specific_themes = ("mobility", "auto", "bank", "it", "metal", "pharma", "energy", "fmcg", "ev", "infra")
    has_specific_theme = any(theme in q_lower for theme in specific_themes)

    if "nifty 50" in q_lower and not has_specific_theme:
        for idx, doc in enumerate(docs):
            src = doc.get("source", "").lower()
            if any(f"page {p}" in src for p in (18, 19, 20, 21, 22)):
                scores[idx] *= 2.0
    elif has_specific_theme:
        for idx, doc in enumerate(docs):
            doc_text = doc.get("text", "").lower()
            matching_themes = [theme for theme in specific_themes if theme in q_lower and theme in doc_text]
            if matching_themes:
                scores[idx] *= 2.5

    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []
    for idx in ranked_indices:
        if scores[idx] > 0.05:
            results.append(dict(docs[idx], score=float(scores[idx])))
    return results


# ============================================================================
# Agent 3: Document RAG Agent
# ============================================================================

class RAGAgent:
    """Agent 3: Answers questions from uploaded/local documents using Recursive

    Paragraph Chunking and the Goal-Oriented Agent loop (Generate -> Evaluate -> Plan).
    """

    name = "Document RAG Knowledge Agent"

    def __init__(self) -> None:
        self.expected_features = [
            "Direct answer addressing the user's specific question",
            "Clear factual explanation grounded strictly in the context",
            "Explicit source citations with file name and page/section",
            "Readable formatting using markdown bullet points and headings",
        ]
        self.loop = GoalOrientedAgentLoop(
            task_name="NIFTY Index Methodology Document Q&A (RAG)",
            expected_features=self.expected_features,
            target_score=0.90,
            max_iterations=3,
        )

    def run(self, question: str, history: list[dict] | None = None) -> dict[str, Any]:
        """Execute Agent 3: retrieve relevant chunks and run Goal-Oriented loop.

        Supports session history for conversational follow-ups and reports cache status.
        """
        # Determine if chunks were served from memory cache
        is_cache_hit = _CHUNKED_DOCUMENTS_CACHE is not None

        retrieved_chunks = retrieve_relevant_chunks(question, top_k=5)

        if not retrieved_chunks:
            return {
                "agent": self.name,
                "text": (
                    "### 📄 Document RAG Knowledge Retrieval\n\n"
                    "No relevant information was found in the indexed documents (`Method_NIFTY_Equity_Indices.pdf` "
                    "or knowledge notes). Please try rephrasing your question or asking about index methodology, "
                    "eligibility criteria, free-float calculation, or rebalancing."
                ),
                "sources": [],
                "chunks": [],
                "cache_hit": is_cache_hit,
            }

        context_blocks = []
        sources = []
        for c in retrieved_chunks:
            context_blocks.append(f"Source: {c['source']}\n{c['text']}")
            sources.append(c["source"])

        context_text = "\n\n---\n\n".join(context_blocks)

        # Append recent conversation history for context if available
        if history:
            recent_turns = []
            for m in history[-3:]:
                if m.get("role") in ("user", "assistant"):
                    recent_turns.append(f"{m['role'].title()}: {str(m.get('content', ''))[:250]}")
            if recent_turns:
                context_text += "\n\n--- Prior Conversation Context ---\n" + "\n".join(recent_turns)

        # Run Goal-Oriented loop (Generate -> Evaluate -> Plan)
        answer_text, loop_history, eval_report = self.loop.run(
            query=question,
            context=context_text,
        )

        # Ensure source references are visibly attached at the end if not already present
        if "Source Reference:" not in answer_text and "Retrieved Sources:" not in answer_text:
            unique_sources = list(dict.fromkeys(sources))
            citations = "\n".join(f"- `{s}`" for s in unique_sources)
            answer_text += f"\n\n**Retrieved Sources:**\n{citations}"

        return {
            "agent": self.name,
            "text": answer_text,
            "sources": sources,
            "chunks": retrieved_chunks,
            "cache_hit": is_cache_hit,
            "evaluation": eval_report,
            "loop_history": loop_history,
        }


# Alias for backward compatibility with scripts
retrieve_documents = retrieve_relevant_chunks
