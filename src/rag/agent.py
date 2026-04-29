"""
agent.py — LangGraph Agentic Workflow with Query Intelligence.

Graph layout:
  START → intelligence_node → (conditional)
                              ├─ needs_retrieval=True  → retrieve_node → generate_node → END
                              └─ needs_retrieval=False → conversational_node → END

  • intelligence_node   : Rewrites the query and decides if retrieval is needed.
  • retrieve_node       : Uses the FAISS retriever to fetch top-k relevant chunks.
  • generate_node       : Feeds chunks + question into the LLM and returns a grounded answer.
  • conversational_node : Handles greetings / casual queries without vector search.

The workflow is compiled once and cached so it can be reused across requests.
"""

import logging
from typing import TypedDict, List, Optional

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

from src.core import config
from src.rag.retriever import get_retriever
from src.core.llama_api import call_llama
from src.rag.query_intelligence import rewrite_and_decide

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# State Schema
# Every node reads from and writes to this dict.
# ──────────────────────────────────────────────
class RAGState(TypedDict):
    question: str                         # User query (input)
    rewritten_question: str               # Standalone rewritten query
    needs_retrieval: bool                 # Whether to run vector search
    retrieved_docs: List[Document]        # Context chunks from retriever
    context: str                          # Formatted context string
    answer: str                           # Final LLM-generated answer
    chat_history: Optional[List[dict]]    # [(role, content)] for memory (optional)


# ──────────────────────────────────────────────
# LLM Factory  (openai / huggingface only)
# llama is handled directly in generate_node below.
# ──────────────────────────────────────────────
def _get_llm():
    """Returns the configured chat LLM instance (openai or huggingface)."""
    provider = config.LLM_PROVIDER.lower()

    if provider == "openai":
        if not config.OPENAI_API_KEY:
            raise EnvironmentError("OPENAI_API_KEY is not set.")
        from langchain_openai import ChatOpenAI

        logger.info(f"Using OpenAI LLM: {config.OPENAI_LLM_MODEL}")
        return ChatOpenAI(
            model=config.OPENAI_LLM_MODEL,
            openai_api_key=config.OPENAI_API_KEY,
            temperature=0,          # Deterministic answers — no creative embellishment
            max_tokens=1024,
        )

    elif provider == "huggingface":
        if not config.HF_API_TOKEN:
            raise EnvironmentError("HUGGINGFACEHUB_API_TOKEN is not set.")
        from langchain_huggingface import HuggingFaceEndpoint
        from langchain_community.chat_models.huggingface import ChatHuggingFace

        logger.info(f"Using HuggingFace LLM: {config.HF_LLM_MODEL}")
        endpoint = HuggingFaceEndpoint(
            repo_id=config.HF_LLM_MODEL,
            huggingfacehub_api_token=config.HF_API_TOKEN,
            max_new_tokens=512,
            temperature=0.01,
        )
        return ChatHuggingFace(llm=endpoint)

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: '{provider}'. Use openai, huggingface, or llama.")


# ──────────────────────────────────────────────
# Node 0: Query Intelligence
# ──────────────────────────────────────────────
def intelligence_node(state: RAGState) -> RAGState:
    """
    Rewrites the user query into a standalone question and
    decides whether vector retrieval is needed.
    """
    question = state["question"]
    chat_history = state.get("chat_history") or []

    rewritten, needs_retrieval = rewrite_and_decide(question, chat_history)

    logger.info(
        f"[intelligence_node] "
        f"original={question!r} → rewritten={rewritten!r}, "
        f"needs_retrieval={needs_retrieval}"
    )

    return {
        **state,
        "rewritten_question": rewritten,
        "needs_retrieval": needs_retrieval,
    }


# ──────────────────────────────────────────────
# Routing function — decides the next node
# ──────────────────────────────────────────────
def route_after_intelligence(state: RAGState) -> str:
    """
    Conditional edge: routes to 'retrieve' if retrieval is needed,
    otherwise routes to 'conversational' for a direct LLM response.
    """
    if state.get("needs_retrieval", True):
        return "retrieve"
    return "conversational"


# ──────────────────────────────────────────────
# Node 1: Retrieve Context
# ──────────────────────────────────────────────
def retrieve_node(state: RAGState) -> RAGState:
    """
    Performs similarity search against the FAISS index
    using the rewritten (standalone) query.
    Populates 'retrieved_docs' and 'context' in the state.
    """
    # Use the rewritten query for better retrieval
    question = state.get("rewritten_question") or state["question"]
    logger.info(f"[retrieve_node] Searching for: {question!r}")

    retriever = get_retriever()
    docs = retriever.invoke(question)

    # Format all retrieved chunks into a single numbered context block
    context_parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "")
        header = f"[Source {i}: {source}" + (f", page {page}" if page else "") + "]"
        context_parts.append(f"{header}\n{doc.page_content}")

    context = "\n\n".join(context_parts)
    logger.info(f"Retrieved context: \n {context}")
    return {**state, "retrieved_docs": docs, "context": context}


# ──────────────────────────────────────────────
# Node 2: Generate Answer (with retrieval context)
# ──────────────────────────────────────────────
def generate_node(state: RAGState) -> RAGState:
    """
    Calls the LLM with the retrieved context and user question.

    Supports three providers controlled by LLM_PROVIDER:
      • openai       — LangChain ChatOpenAI
      • huggingface  — LangChain HuggingFaceEndpoint
      • llama        — Direct HTTP call to llama.cpp server via llama_api.call_llama()
    """
    question = state.get("rewritten_question") or state["question"]
    context = state["context"]
    chat_history = state.get("chat_history") or []

    logger.info(f"[generate_node] Generating answer for: {question!r}")

    provider = config.LLM_PROVIDER.lower()

    # ── llama.cpp path ──────────────────────────
    if provider == "llama":
        # Build a single plain-text prompt (llama.cpp has no chat API)
        history_text = ""
        for turn in chat_history:
            role = "User" if turn["role"] == "user" else "Assistant"
            history_text += f"{role}: {turn['content']}\n"

        prompt = (
            config.RAG_SYSTEM_PROMPT.format(context=context)
            + "\n\n"
            + history_text
            + config.RAG_HUMAN_PROMPT.format(question=question)
            + "\nAnswer:"
        )

        answer = call_llama(
            prompt=prompt,
            n_predict=config.LLAMA_N_PREDICT,
            temperature=config.LLAMA_TEMPERATURE,
            stop=["User:", "Question:"],  # prevent the model from role-playing further turns
        )

    # ── LangChain path (openai / huggingface) ───
    else:
        system_content = config.RAG_SYSTEM_PROMPT.format(context=context)
        messages = [SystemMessage(content=system_content)]

        for turn in chat_history:
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            elif turn["role"] == "assistant":
                from langchain_core.messages import AIMessage
                messages.append(AIMessage(content=turn["content"]))

        messages.append(HumanMessage(content=config.RAG_HUMAN_PROMPT.format(question=question)))

        llm = _get_llm()
        response = llm.invoke(messages)
        answer = response.content.strip()

    # ── Post-Processing to clean up the LLM's output ──
    # 1. Remove complete reasoning blocks like <think>...</think>
    import re
    answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL)
    
    # 2. If it hallucinated an unterminated <think> block (cut off early)
    if '<think>' in answer and '</think>' not in answer:
        answer = answer.split('<think>')[0]
        
    # 3. If it hallucinated a closing tag without an opening tag
    if '</think>' in answer:
        answer = answer.split('</think>')[-1]
        
    answer = answer.strip()

    # 3. Clean up hallucinated source citations generated by the LLM
    # The pipeline already attaches sources natively, so we cut off the LLM's text here.
    if '**Source:**' in answer:
        answer = answer.split('**Source:**')[0].strip()
        
    # 4. Strict "I don't know" handler
    if answer.startswith("I don't know based on the provided information") or \
       answer.strip() == "I don't know based on the provided information.":
        answer = "I don't know based on the provided information."
        
    logger.info(f"[generate_node] Answer generated ({len(answer)} chars).")
    return {**state, "answer": answer}


# ──────────────────────────────────────────────
# Node 3: Conversational Response (no retrieval)
# ──────────────────────────────────────────────
CONVERSATIONAL_PROMPT = """\
You are a friendly company assistant. The user sent a casual message that does not require looking up any documents.

Respond naturally and helpfully. Keep it brief and warm.
If the user is thanking you, acknowledge it softly.

STRICT RULES:
1. Never hallucinate what topics or documents you have access to. 
2. NEVER generate bullet points or lists of topics. Keep your conversational responses to 1-2 standard sentences.

CONVERSATION HISTORY:
{history}

USER MESSAGE:
{query}

RESPONSE:"""


def conversational_node(state: RAGState) -> RAGState:
    """
    Handles queries that don't need retrieval — greetings, thanks, etc.
    Uses the LLM with chat history only (no document context).
    """
    question = state["question"]  # Use original query, not rewritten
    chat_history = state.get("chat_history") or []

    logger.info(f"[conversational_node] Responding without retrieval for: {question!r}")

    # Fast-path strict greeting response
    if question.strip().lower() in ["hi", "hello", "hey", "greetings"]:
        answer = "Hello! How can I assist you today?"
        logger.info(f"[conversational_node] Fast-path greeting applied.")
        return {**state, "answer": answer, "retrieved_docs": [], "context": ""}

    # Build history text
    history_text = ""
    if chat_history:
        for turn in chat_history:
            role = "User" if turn["role"] == "user" else "Assistant"
            history_text += f"{role}: {turn['content']}\n"
    else:
        history_text = "(no prior conversation)"

    provider = config.LLM_PROVIDER.lower()

    if provider == "llama":
        prompt = CONVERSATIONAL_PROMPT.format(
            history=history_text,
            query=question,
        )

        answer = call_llama(
            prompt=prompt,
            n_predict=200,          # Short responses for casual messages
            temperature=0.3,        # Slightly creative for friendliness
            stop=["User:", "\n\n"],
        )

    else:
        system_content = (
            "You are a friendly company assistant. Respond naturally to casual messages. "
            "Keep it brief and warm. If asked what you can do, explain you answer questions "
            "about company documents."
        )
        messages = [SystemMessage(content=system_content)]

        for turn in chat_history:
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            elif turn["role"] == "assistant":
                from langchain_core.messages import AIMessage
                messages.append(AIMessage(content=turn["content"]))

        messages.append(HumanMessage(content=question))

        llm = _get_llm()
        response = llm.invoke(messages)
        answer = response.content.strip()

    logger.info(f"[conversational_node] Response generated ({len(answer)} chars).")
    return {**state, "answer": answer, "retrieved_docs": [], "context": ""}


# ──────────────────────────────────────────────
# Optional: Memory Node (disabled by default)
# ──────────────────────────────────────────────
# def memory_node(state: RAGState) -> RAGState:
#     """
#     Appends the current Q&A pair to chat_history for multi-turn conversations.
#     Enable by adding this node between retrieve_node and generate_node
#     or after generate_node depending on your flow.
#     """
#     history = state.get("chat_history") or []
#     history.append({"role": "user",      "content": state["question"]})
#     history.append({"role": "assistant", "content": state.get("answer", "")})
#     return {**state, "chat_history": history}


# ──────────────────────────────────────────────
# Graph Construction
# ──────────────────────────────────────────────
def build_graph() -> StateGraph:
    """
    Assembles and compiles the LangGraph state machine.

    Flow:
      START → intelligence_node → (conditional edge)
                                  ├─ retrieve → generate → END
                                  └─ conversational → END
    """
    graph = StateGraph(RAGState)

    # Register nodes
    graph.add_node("intelligence", intelligence_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("conversational", conversational_node)

    # Define edges
    graph.add_edge(START, "intelligence")

    # Conditional routing after intelligence node
    graph.add_conditional_edges(
        "intelligence",
        route_after_intelligence,
        {
            "retrieve": "retrieve",
            "conversational": "conversational",
        },
    )

    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    graph.add_edge("conversational", END)

    # Compile — this validates the graph and returns a runnable
    compiled = graph.compile()
    logger.info("LangGraph RAG workflow compiled successfully (with query intelligence).")
    return compiled


# ──────────────────────────────────────────────
# Cached compiled graph (singleton)
# ──────────────────────────────────────────────
_graph_instance = None


def get_graph():
    """Returns a cached compiled LangGraph instance (built once per process)."""
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = build_graph()
    return _graph_instance


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    graph = get_graph()
    initial_state: RAGState = {
        "question": "What is the company's refund policy?",
        "rewritten_question": "",
        "needs_retrieval": True,
        "retrieved_docs": [],
        "context": "",
        "answer": "",
        "chat_history": [],
    }
    result = graph.invoke(initial_state)
    print("\n=== ANSWER ===")
    print(result["answer"])
