"""
app.py — FastAPI REST API for the RAG Chatbot.

Endpoints:
  POST /chat          — Ask a question, get an answer + sources.
  GET  /health        — Liveness probe.
  GET  /docs          — Auto-generated Swagger UI (built-in FastAPI).

Run with:
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.core import config
from src.rag.pipeline import get_pipeline
from src.rag.retriever import get_embeddings

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────
app = FastAPI(
    title="RAG Chatbot API",
    description=(
        "Production-ready Retrieval-Augmented Generation (RAG) chatbot. "
        "Answers questions exclusively from company documents."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS — allow all origins in dev; restrict in prod ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Request / Response Schemas
# ──────────────────────────────────────────────
class ChatMessage(BaseModel):
    """A single chat turn in the conversation history."""
    role: str = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Payload for the /chat endpoint."""
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's question",
        examples=["What is the company's refund policy?"],
    )
    chat_history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="Previous conversation turns for multi-turn memory.",
    )


class SourceMetadata(BaseModel):
    """Metadata about a retrieved document chunk."""
    source: Optional[str] = None
    page: Optional[int] = None
    snippet: Optional[str] = None


class ChatResponse(BaseModel):
    """Response from the /chat endpoint."""
    answer: str
    sources: List[dict]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str


# ──────────────────────────────────────────────
# Startup Event — warm up the pipeline
# ──────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    """
    Pre-load the embedding model and RAG pipeline at startup
    so the first request is fast.
    """
    logger.info("⏳ Preloading embedding model …")
    try:
        get_embeddings()
        logger.info("✅ Embedding model loaded.")
    except Exception as exc:
        logger.warning(f"⚠️  Failed to preload embeddings: {exc}")

    logger.info("Warming up RAG pipeline …")
    try:
        get_pipeline()
        logger.info("✅ RAG pipeline ready.")
    except FileNotFoundError as exc:
        logger.warning(
            f"⚠️  Vector store not found — run 'python ingest.py' first. ({exc})"
        )


# ──────────────────────────────────────────────
# Request Timing Middleware
# ──────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed:.2f}"
    return response


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Liveness probe — always returns 200 if the server is up."""
    return HealthResponse(status="ok", version="1.0.0")


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Main RAG chat endpoint.

    - Retrieves relevant document chunks from FAISS.
    - Generates a grounded answer using the LLM.
    - Returns the answer + cited sources.

    Raises 503 if the vector store hasn't been built yet.
    """
    start = time.perf_counter()

    try:
        pipeline = get_pipeline()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Vector store not ready. Run 'python ingest.py' first. ({exc})",
        )

    # Convert Pydantic ChatMessage list → plain dicts for the pipeline
    history = (
        [msg.model_dump() for msg in request.chat_history]
        if request.chat_history
        else []
    )

    try:
        result = pipeline.chat(request.question, chat_history=history)
    except Exception as exc:
        logger.exception(f"Pipeline error: {exc}")
        raise HTTPException(status_code=500, detail=f"Internal pipeline error: {exc}")

    latency = (time.perf_counter() - start) * 1000
    logger.info(f"[/chat] Q={request.question!r:.60s}  latency={latency:.1f}ms")

    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        latency_ms=round(latency, 2),
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again."},
    )


# ──────────────────────────────────────────────
# Dev server entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=True,
        log_level="info",
    )
