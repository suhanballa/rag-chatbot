"""
query_intelligence.py — Query Rewriting & Retrieval Decision Layer.

Provides a single function:
    rewrite_and_decide(query, chat_history) → (rewritten_query, needs_retrieval)

Uses one LLM call to:
  1. Rewrite follow-up queries into standalone questions using chat history.
  2. Decide whether vector retrieval is needed or the query is conversational.
"""

import json
import logging
import re
from typing import List, Tuple

from src.core import config
from src.core.llama_api import call_llama

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Prompt — compact, single-call JSON output
# Few-shot examples are critical for small LLMs
# ──────────────────────────────────────────────
QUERY_INTELLIGENCE_PROMPT = """\
You are a query classifier. Analyze the user's latest message and output a JSON object.

RULES:
1. If the message references prior conversation (pronouns like "it", "that", "those", or phrases like "what about", "and the"), rewrite it as a standalone question. Otherwise keep it as-is.
2. Set "needs_retrieval" to false for greetings, thanks, acknowledgements, casual chat, or questions answerable from the conversation history. Set it to true for factual/domain questions needing document lookup.

EXAMPLES:

User says: "hi"
Output: {{"rewritten_query": "hi", "needs_retrieval": false}}

User says: "thanks"
Output: {{"rewritten_query": "thanks", "needs_retrieval": false}}

User says: "ok got it"
Output: {{"rewritten_query": "ok got it", "needs_retrieval": false}}

User says: "what can you do?"
Output: {{"rewritten_query": "what can you do?", "needs_retrieval": false}}

User says: "how are you"
Output: {{"rewritten_query": "how are you", "needs_retrieval": false}}

User says: "What is the refund policy?"
Output: {{"rewritten_query": "What is the refund policy?", "needs_retrieval": true}}

History has "User: Tell me about pricing" then user says "What about enterprise?"
Output: {{"rewritten_query": "What is the enterprise pricing?", "needs_retrieval": true}}

NOW ANALYZE:

CONVERSATION HISTORY:
{history}

LATEST USER MESSAGE: {query}

Output ONLY the JSON object:"""


def rewrite_and_decide(
    query: str,
    chat_history: List[dict],
) -> Tuple[str, bool]:
    """
    Analyze the user query in context of chat history.

    Returns:
        (rewritten_query, needs_retrieval)
        - rewritten_query: Standalone version of the query.
        - needs_retrieval: Whether vector search is needed.

    On any error, falls back to (original_query, True).
    """
    
    # ── Fast path: bypass LLM routing for standard greetings ──
    if query.strip().lower() in ["hi", "hello", "hey", "greetings"]:
        logger.info(f"[QueryIntelligence] Fast-path routing applied for: {query!r}")
        return query.strip().lower(), False

    # Format chat history for the prompt
    if chat_history:
        history_lines = []
        for turn in chat_history:
            role = "User" if turn["role"] == "user" else "Assistant"
            history_lines.append(f"{role}: {turn['content']}")
        history_text = "\n".join(history_lines)
    else:
        history_text = "(no prior conversation)"

    prompt = QUERY_INTELLIGENCE_PROMPT.format(
        history=history_text,
        query=query,
    )

    raw = ""  # Initialize so fallback handlers can reference it

    try:
        raw = call_llama(
            prompt=prompt,
            n_predict=512,       # Give enough tokens for reasoning models (<think>)
            temperature=0.0,     # Deterministic
            stop=["User:", "LATEST", "\n\n\n"],  # Don't cut off JSON with \n\n
        )

        logger.info(f"[QueryIntelligence] Raw LLM output: {raw!r}")

        # Strip markdown code fences if the LLM wraps the JSON
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        # Try to extract JSON object if there's extra text around it
        json_match = re.search(r'\{[^}]+\}', cleaned)
        if json_match:
            cleaned = json_match.group(0)

        result = json.loads(cleaned)

        rewritten = result.get("rewritten_query", query).strip()
        needs_raw = result.get("needs_retrieval", True)

        # Handle string booleans from the LLM ("true"/"false")
        if isinstance(needs_raw, str):
            needs_retrieval = needs_raw.lower().strip() not in ("false", "no", "0")
        else:
            needs_retrieval = bool(needs_raw)

        logger.info(
            f"[QueryIntelligence] "
            f"original={query!r} → rewritten={rewritten!r}, "
            f"needs_retrieval={needs_retrieval}"
        )
        return rewritten, needs_retrieval

    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        logger.warning(
            f"[QueryIntelligence] JSON parse failed, falling back. "
            f"Error: {exc}  |  Raw LLM output: {raw!r}"
        )
        return query, True

    except Exception as exc:
        logger.warning(
            f"[QueryIntelligence] LLM call failed, falling back. Error: {exc}"
        )
        return query, True
