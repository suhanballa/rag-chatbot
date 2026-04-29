import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from langchain_community.vectorstores import FAISS
from src.rag.retriever import get_embeddings
from src.core import config

embeddings = get_embeddings()
vs = FAISS.load_local(str(config.VECTORSTORE_DIR), embeddings, allow_dangerous_deserialization=True)

docs = list(vs.docstore._dict.values())
print(f"Total chunks in vectorstore: {len(docs)}\n")

for i, doc in enumerate(docs):
    content_lower = doc.page_content.lower()
    if any(kw in content_lower for kw in ["vision", "mission", "empower", "csr vision"]):
        page = doc.metadata.get("page", "?")
        print(f"--- Chunk {i} (page {page}, {len(doc.page_content)} chars) ---")
        print(doc.page_content[:700])
        print()
