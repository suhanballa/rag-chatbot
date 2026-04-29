"""
ingest.py — Data Ingestion Pipeline.

Responsibilities:
  1. Load documents from the /documents folder (PDF, TXT, DOCX).
  2. Split documents into overlapping chunks.
  3. Generate embeddings via OpenAI or HuggingFace.
  4. Persist the FAISS vector store to disk.

Usage:
  python ingest.py
  python ingest.py --docs_dir ./my_docs
"""

import argparse
import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from src.core import config
from src.rag.retriever import get_embeddings

# ──────────────────────────────────────────────
# OCR helpers
# ──────────────────────────────────────────────

# Minimum average characters per page — below this threshold the PDF
# is treated as scanned/image-based and OCR is applied.
MIN_CHARS_PER_PAGE = 50

# Common Poppler install paths on Windows (added by the installer or
# extracted from the portable zip).
_POPPLER_CANDIDATES = [
    r"C:\Program Files\poppler\Library\bin",
    r"C:\Program Files\poppler\bin",
    r"C:\poppler\bin",
    r"C:\poppler-24.08.0\Library\bin",
    r"C:\poppler-24.07.0\Library\bin",
    r"C:\poppler-23.11.0\Library\bin",
]


def _find_poppler_path() -> str | None:
    """Return the first existing Poppler bin directory, or None."""
    for p in _POPPLER_CANDIDATES:
        if Path(p).exists():
            return p
    return None


def _ocr_pdf(pdf_path: Path) -> list:
    """
    Convert each page of a scanned PDF to an image and run Tesseract OCR.
    Returns a list of LangChain Document objects (one per page).
    """
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError:
        logger.error(
            "pytesseract / pdf2image not installed. "
            "Run: pip install pytesseract pdf2image"
        )
        return []

    # Locate Tesseract executable on Windows
    tesseract_candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for t in tesseract_candidates:
        if Path(t).exists():
            pytesseract.pytesseract.tesseract_cmd = t
            break

    poppler_path = _find_poppler_path()
    if poppler_path is None:
        logger.warning(
            "Poppler not found in common locations. "
            "Download from https://github.com/oschwartz10612/poppler-windows/releases "
            "and extract to C:\\poppler\\. Attempting without explicit path …"
        )

    logger.info(f"[OCR] Processing scanned PDF: {pdf_path.name}")
    try:
        images = convert_from_path(
            str(pdf_path),
            dpi=300,
            poppler_path=poppler_path,
        )
    except Exception as exc:
        logger.error(f"[OCR] pdf2image failed for {pdf_path.name}: {exc}")
        logger.error(
            "[OCR] Poppler is required for scanned PDF support. "
            "Download from: https://github.com/oschwartz10612/poppler-windows/releases "
            "Extract to C:\\poppler\\ and retry."
        )
        return []

    ocr_docs = []
    for page_num, image in enumerate(images, start=1):
        text = pytesseract.image_to_string(image, lang="eng")
        if text.strip():
            ocr_docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(pdf_path),
                        "page": page_num,
                        "ocr": True,
                    },
                )
            )
        logger.info(f"[OCR] Page {page_num}/{len(images)} — {len(text)} chars")

    logger.info(f"[OCR] Extracted {len(ocr_docs)} non-empty pages from {pdf_path.name}")
    logger.info(f"[OCR] \n {ocr_docs}")
    return ocr_docs


def _is_scanned(docs: list) -> bool:
    """Return True if the average text per page is below MIN_CHARS_PER_PAGE."""
    if not docs:
        return True
    avg = sum(len(d.page_content) for d in docs) / len(docs)
    return avg < MIN_CHARS_PER_PAGE

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Document Loaders
# ──────────────────────────────────────────────
def load_documents(docs_dir: Path) -> list:
    """
    Recursively load all PDF, TXT, and DOCX documents from docs_dir.
    Returns a flat list of LangChain Document objects.
    """
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    all_docs = []

    # ── PDF files (pdfplumber → PyPDFLoader → OCR fallback chain) ──
    pdf_files = list(docs_dir.glob("**/*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF file(s).")

    for pdf_path in pdf_files:
        pages = []

        # ── Attempt 1: pdfplumber (best for complex layouts / multi-column) ──
        try:
            import pdfplumber
            with pdfplumber.open(str(pdf_path)) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    logger.info(f"Text for page {page_num}: {text}")
                    if text.strip():
                        pages.append(
                            Document(
                                page_content=text,
                                metadata={"source": str(pdf_path), "page": page_num},
                            )
                        )
            logger.info(
                f"[pdfplumber] '{pdf_path.name}' → {len(pages)} pages, "
                f"avg {sum(len(d.page_content) for d in pages) / max(len(pages),1):.0f} chars/page"
            )
        except Exception as exc:
            logger.warning(f"[pdfplumber] Failed for {pdf_path.name}: {exc}")
            pages = []

        # ── Attempt 2: PyPDFLoader fallback ──
        if _is_scanned(pages):
            logger.warning(f"[pdfplumber] Low text yield — trying PyPDFLoader for '{pdf_path.name}'")
            try:
                from langchain_community.document_loaders import PyPDFLoader
                loader = PyPDFLoader(str(pdf_path))
                pages = loader.load()
                logger.info(f"[PyPDFLoader] '{pdf_path.name}' → {len(pages)} pages")
            except Exception as exc:
                logger.warning(f"[PyPDFLoader] Failed: {exc}")
                pages = []

        # ── Attempt 3: OCR fallback for scanned PDFs ──
        if _is_scanned(pages):
            logger.warning(
                f"[OCR] '{pdf_path.name}' appears to be a scanned PDF — switching to OCR …"
            )
            pages = _ocr_pdf(pdf_path)

        all_docs.extend(pages)

    logger.info(f"Total pages loaded from PDFs: {len(all_docs)}")

    # ── TXT files ──────────────────────────────
    txt_loader = DirectoryLoader(
        str(docs_dir),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    txt_docs = txt_loader.load()
    logger.info(f"Loaded {len(txt_docs)} TXT documents.")
    all_docs.extend(txt_docs)

    # ── DOCX files ─────────────────────────────
    docx_loader = DirectoryLoader(
        str(docs_dir),
        glob="**/*.docx",
        loader_cls=UnstructuredWordDocumentLoader,
        show_progress=True,
    )
    docx_docs = docx_loader.load()
    logger.info(f"Loaded {len(docx_docs)} DOCX documents.")
    all_docs.extend(docx_docs)

    if not all_docs:
        logger.warning(
            "No documents found! Place PDF/TXT/DOCX files in: %s", docs_dir
        )
    else:
        logger.info(f"Total documents loaded: {len(all_docs)}")

    return all_docs


# ──────────────────────────────────────────────
# Text Splitter
# ──────────────────────────────────────────────
def split_documents(documents: list) -> list:
    """
    Split documents into overlapping chunks for better retrieval coverage.
    Uses RecursiveCharacterTextSplitter which respects paragraph / sentence
    boundaries before falling back to character splits.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],  # Try to split on natural boundaries
    )
    chunks = splitter.split_documents(documents)
    logger.info(
        f"Split {len(documents)} documents into {len(chunks)} chunks "
        f"(size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})."
    )
    return chunks


# ──────────────────────────────────────────────
# Vector Store
# ──────────────────────────────────────────────
def build_vectorstore(chunks: list, persist_dir: Path) -> FAISS:
    """
    Embed all chunks and save a FAISS index to disk.
    Returns the FAISS vector store instance.
    """
    if not chunks:
        raise ValueError("No chunks to embed. Ingest at least one document first.")

    logger.info("Generating embeddings — this may take a moment …")
    embeddings = get_embeddings()

    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Persist to disk so we don't re-embed on every restart
    vectorstore.save_local(str(persist_dir))
    logger.info(f"Vector store saved to: {persist_dir}")

    return vectorstore


# ──────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────
def run_ingestion(docs_dir: Path = config.DOCS_DIR, vectorstore_dir: Path = config.VECTORSTORE_DIR):
    """Full ingestion pipeline: load → split → embed → persist."""
    logger.info("=" * 50)
    logger.info("Starting RAG Ingestion Pipeline")
    logger.info(f"  Documents dir : {docs_dir}")
    logger.info(f"  Vector store  : {vectorstore_dir}")
    logger.info("=" * 50)

    documents = load_documents(docs_dir)
    chunks = split_documents(documents)
    vectorstore = build_vectorstore(chunks, vectorstore_dir)

    logger.info("✅ Ingestion complete!")
    logger.info(f"   {len(chunks)} chunks stored in FAISS index.")
    return vectorstore


# ──────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG document ingestion pipeline")
    parser.add_argument(
        "--docs_dir",
        type=str,
        default=str(config.DOCS_DIR),
        help="Path to the directory containing your documents.",
    )
    parser.add_argument(
        "--vectorstore_dir",
        type=str,
        default=str(config.VECTORSTORE_DIR),
        help="Path where the FAISS index will be saved.",
    )
    args = parser.parse_args()
    run_ingestion(Path(args.docs_dir), Path(args.vectorstore_dir))
