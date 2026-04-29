"""
retriever.py — Embedding factory + Similarity Retriever (HuggingFace ONLY)

This version is simplified and stable:
- Uses HuggingFace embeddings (no OpenAI required)
- Compatible with latest LangChain
"""

import logging
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.retrievers import BaseRetriever
from langchain_community.embeddings import HuggingFaceEmbeddings

from src.core import config

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Embedding Factory (HuggingFace ONLY) — Singleton
# ──────────────────────────────────────────────
_embeddings_instance = None


def get_embeddings():
    """
    Returns a cached HuggingFace embedding model.
    The model is loaded once on first call and reused on every subsequent call.
    """
    global _embeddings_instance

    if _embeddings_instance is not None:
        logger.debug("Reusing preloaded HuggingFace embeddings.")
        return _embeddings_instance

    model_name = getattr(
        config,
        "HF_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    logger.info(f"Loading HuggingFace embeddings: {model_name} (one-time load)")

    _embeddings_instance = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},  # change to "cuda" if GPU available
        encode_kwargs={"normalize_embeddings": True},
    )

    logger.info("✅ Embedding model loaded and cached.")
    return _embeddings_instance


# ──────────────────────────────────────────────
# Retriever Factory
# ──────────────────────────────────────────────
def get_retriever(vectorstore_dir: Path = config.VECTORSTORE_DIR) -> BaseRetriever:
    """
    Load FAISS index and return retriever.
    """

    index_file = Path(vectorstore_dir) / "index.faiss"

    if not index_file.exists():
        raise FileNotFoundError(
            f"❌ FAISS index not found at '{vectorstore_dir}'.\n"
            f"👉 Run: python ingest.py"
        )

    embeddings = get_embeddings()

    logger.info(f"Loading FAISS index from: {vectorstore_dir}")

    vectorstore = FAISS.load_local(
        str(vectorstore_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    top_k = getattr(config, "TOP_K", 6)
    retriever = vectorstore.as_retriever(
        search_type="mmr",           # Maximum Marginal Relevance — wider candidate pool
        search_kwargs={
            "k": top_k,              # Final chunks returned
            "fetch_k": top_k * 3,    # Fetch 3x more candidates before MMR ranking
            "lambda_mult": 0.7,      # 0=max diversity, 1=max relevance (0.7 = balanced)
        },
    )

    logger.info(f"Retriever ready — MMR top_k={top_k}, fetch_k={top_k * 3}")

    return retriever


# ──────────────────────────────────────────────
# Debug Utility
# ──────────────────────────────────────────────
def retrieve_chunks(query: str, vectorstore_dir: Path = config.VECTORSTORE_DIR):
    """
    Debug helper: returns retrieved documents
    """

    retriever = get_retriever(vectorstore_dir)
    docs = retriever.invoke(query)

    for i, doc in enumerate(docs):
        print(f"\n--- Chunk {i+1} ---")
        print(doc.page_content[:300])

    return docs