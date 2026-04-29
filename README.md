# 🤖 RAG Chatbot — Production-Ready Knowledge Assistant

A complete, end-to-end **Retrieval-Augmented Generation (RAG)** chatbot system featuring a beautiful custom React UI, a FastAPI backend, and an intelligent LangGraph-powered AI agent.

Answers questions **exclusively** from your company documents. If the answer isn't in the documents, it strictly responds with *"I don't know based on the provided information."*

---

## ✨ Features

- **Sleek React Frontend**: Beautiful, modern Chat UI with full responsiveness, interactive visual states, and side-by-side contextual source viewing.
- **Intelligent Query Routing**: Uses a `query_intelligence` LangGraph node to detect casual greetings ("hi", "thanks") versus factual questions. Factual queries securely hit the vector database, while casual talk responds immediately without hallucinating facts.
- **Llama.cpp & HuggingFace Native**: Deeply integrated for local, free LLMs (like DeepSeek R1). Post-processing logic perfectly curates text output to hide reasoning blocks.
- **FAISS Vector Store**: Fast, persistent storage for your embedded company documents.

---

## 📐 Architecture

```
Documents (PDF/TXT/DOCX)
        │
        ▼
  ┌───────────────┐      ┌───────────────────────┐
  │   ingest.py   │─────▶│  FAISS Vector Store   │
  │  (embeddings) │      │  (persisted to disk)  │
  └───────────────┘      └──────────┬────────────┘
                                    │
              User Question         │ similarity search
                    │               │
                    ▼               ▼
          ┌─────────────────────────────────┐
          │     LangGraph AI Agent          │
          │  ┌───────────┐  ┌────────────┐  │
          │  │  Routing  │─▶│  Generate  │  │
          │  └───────────┘  └────────────┘  │
          └─────────────────────────────────┘
                         │
                         ▼
                   ┌──────────┐        ┌───────────────┐
                   │ FastAPI  │◀──────▶│ Vite + React  │
                   │  /chat   │        │   Frontend    │
                   └──────────┘        └───────────────┘
```

### Folder Structure

- `frontend/` - Modern React application. Contains all UI logic, CSS styles, and Vite configuration.
- `src/api/` - The FastAPI server and endpoints.
- `src/core/` - Global configuration (`config.py`) and the `llama.cpp` integration client.
- `src/rag/` - Core AI logic. Includes the LangGraph `agent.py`, the `retriever.py`, and `query_intelligence.py` for routing.
- `src/scripts/` - Utilities like `ingest.py` for processing your company PDF/TXT documents.
- `documents/` - Drop your company files here!

---

## 🚀 Quick Start

### 1. Python Backend Setup

Ensure you are using Python 3.9+ and create a virtual environment:

```bash
# Clone the repository and enter the directory
cd rag-chatbot

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

Copy the `.env.example` file to create your own configuration:

```bash
copy .env.example .env      # Windows
```

By default, the system is configured to use **local HuggingFace embeddings** and a **local Llama.cpp server** at port 8081.

### 3. Start Local LLM Server (Optional)

If using a local model, ensure your `llama.cpp` server is active. Example:
```bash
./llama-server -m your-model.gguf --host 0.0.0.0 --port 8081 -c 4096
```

### 4. Build the Vector Database

Drop your `.txt`, `.pdf`, or `.docx` company documents into the `documents/` folder, then run the ingestion script to chunk, embed, and store them into FAISS:

```bash
python src/scripts/ingest.py
```

### 5. Launch the Backend API

Start the FastAPI application:

```bash
uvicorn src.api.main:app --reload
```
The REST API will now be listening on `http://localhost:8000`. Swagger docs are available at `http://localhost:8000/docs`.

### 6. Launch the React Frontend

Open a **new terminal window** and navigate to the frontend directory:

```bash
cd frontend
npm install
npm run dev
```

Visit the Local URL provided (typically `http://localhost:5173`) to chat with your documents using the new interactive UI!

---

## 🛠️ API Endpoints

### `POST /chat`

Accepts a chat query and optional history array, triggering the full LangGraph RAG intelligence pipeline. 

**Request:**
```json
{
  "question": "What does Bank Account Verification do?",
  "chat_history": []
}
```

**Response:**
```json
{
  "answer": "It restricts unauthorized modifications to payment accounts, strengthening payroll security...",
  "sources": [
    {
      "source": "documents/policy.pdf",
      "page": 14,
      "snippet": "Bank Account Verification for Payment Elections Strengthen..."
    }
  ],
  "latency_ms": 321.4
}
```

---

## ⚙️ Configuration Reference

Main settings from `config.py` managed via your `.env` file:

| Variable | Default Value | Description |
|----------|---------------|-------------|
| `LLM_PROVIDER` | `llama` | The text generator engine (`llama`, `openai`, or `huggingface`). |
| `LLAMA_API_URL` | `http://localhost:8081` | Endpoint for the Llama.cpp server. |
| `EMBEDDING_PROVIDER` | `huggingface` | Embedding provider (`huggingface` or `openai`). |
| `HF_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Open-source embedding model name. |
| `CHUNK_SIZE` | `500` | Text chunk size used during document ingestion. |
| `TOP_K` | `3` | Number of context chunks sent to the LLM. |

---

## 📝 License

MIT — Free to use, modify, and distribute.
