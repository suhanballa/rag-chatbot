"""
rag_pipeline.py — High-level RAG pipeline interface.

Wraps the LangGraph agent into a simple, clean API:
  - RAGPipeline.chat(question, history) → answer string

This is the single point of entry used by both the FastAPI app
and the Streamlit UI, ensuring consistent behavior everywhere.
"""

import logging
from typing import List, Optional

from src.rag.agent import get_graph, RAGState

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Thin wrapper around the compiled LangGraph RAG workflow.

    Example usage:
        pipeline = RAGPipeline()
        answer = pipeline.chat("What are the company's working hours?")
    """

    def __init__(self):
        # Build / reuse the cached compiled graph
        self._graph = get_graph()
        logger.info("RAGPipeline initialized.")

    def chat(
        self,
        question: str,
        chat_history: Optional[List[dict]] = None,
    ) -> dict:
        """
        Run the full RAG workflow for a single user question.

        Args:
            question:     The user's natural language question.
            chat_history: Optional list of prior turns for multi-turn memory.
                          Format: [{"role": "user"|"assistant", "content": "..."}]

        Returns:
            A dict with keys:
              - "answer"         : The LLM-generated answer string.
              - "sources"        : List of source metadata dicts.
              - "retrieved_docs" : Raw Document objects (for debugging).
        """
        if not question or not question.strip():
            return {
                "answer": "Please provide a non-empty question.",
                "sources": [],
                "retrieved_docs": [],
            }

        # Build the initial graph state
        initial_state: RAGState = {
            "question": question.strip(),
            "rewritten_question": "",
            "needs_retrieval": True,
            "retrieved_docs": [],
            "context": "",
            "answer": "",
            "chat_history": chat_history or [],
        }

        logger.info(f"[RAGPipeline] Processing: {question!r}")

        # Execute the graph
        final_state = self._graph.invoke(initial_state)

        # Extract source metadata for transparency
        sources = []
        for doc in final_state.get("retrieved_docs", []):
            meta = doc.metadata.copy()
            meta["snippet"] = doc.page_content[:200] + "…"
            sources.append(meta)

        return {
            "answer": final_state.get("answer", ""),
            "sources": sources,
            "retrieved_docs": final_state.get("retrieved_docs", []),
        }


# ──────────────────────────────────────────────
# Module-level singleton (imported by app.py & ui.py)
# ──────────────────────────────────────────────
_pipeline_instance: Optional[RAGPipeline] = None


def get_pipeline() -> RAGPipeline:
    """Returns a module-level singleton RAGPipeline instance."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = RAGPipeline()
    return _pipeline_instance


# ──────────────────────────────────────────────
# CLI quick-test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Tell me about the company."
    pipeline = get_pipeline()
    result = pipeline.chat(question)

    print("\n" + "=" * 60)
    print(f"Q: {question}")
    print("=" * 60)
    print(f"A: {result['answer']}")
    print("\nSources:")
    for s in result["sources"]:
        print(f"  • {s}")
