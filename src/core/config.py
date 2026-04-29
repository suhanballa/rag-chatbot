"""
config.py — Central configuration for the RAG Chatbot System
Optimized for:
- llama.cpp (LLM)
- HuggingFace embeddings (free)
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
# Resolve absolute path to the project root (rag-chatbot/)
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Load .env explicitly from the project root
load_dotenv(BASE_DIR / ".env")

DOCS_DIR = BASE_DIR / "documents"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

DOCS_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Providers (FIXED DEFAULTS)
# ──────────────────────────────────────────────
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface")  # ✅ changed
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "llama")                    # ✅ changed

# ──────────────────────────────────────────────
# OpenAI (optional, not used now)
# ──────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_LLM_MODEL = os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# ──────────────────────────────────────────────
# HuggingFace (USED FOR EMBEDDINGS)
# ──────────────────────────────────────────────
HF_EMBEDDING_MODEL = os.getenv(
    "HF_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# ──────────────────────────────────────────────
# llama.cpp API (YOUR MAIN LLM)
# ──────────────────────────────────────────────
LLAMA_API_URL = os.getenv("LLAMA_API_URL", "http://localhost:8081")
LLAMA_N_PREDICT = int(os.getenv("LLAMA_N_PREDICT", "512"))
LLAMA_TEMPERATURE = float(os.getenv("LLAMA_TEMPERATURE", "0.0"))

# ──────────────────────────────────────────────
# Chunking & Retrieval
# ──────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K = int(os.getenv("TOP_K", "3"))

# ──────────────────────────────────────────────
# FastAPI
# ──────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# ──────────────────────────────────────────────
# Streamlit
# ──────────────────────────────────────────────
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", "8501"))

# ──────────────────────────────────────────────
# Prompt (VERY IMPORTANT)
# ──────────────────────────────────────────────
RAG_SYSTEM_PROMPT = """You are a company assistant.

STRICT RULES:
- Answer ONLY from the provided context
- Do NOT hallucinate
- Provide a detailed and structured reply using clear Markdown formatting (e.g. bullet points, bold headings).
- If answer not found, say:
  "I don't know based on the provided information."

Context:
{context}
"""

RAG_HUMAN_PROMPT = "Question: {question}"