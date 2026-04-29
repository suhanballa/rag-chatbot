"""
llama_api.py — Reusable client for llama.cpp HTTP server

Make sure llama.cpp server is running:
    ./llama-server -m model.gguf --host 0.0.0.0 --port 8081

Default endpoint:
    http://localhost:8081/completion
"""

import logging
import requests
from typing import Optional, List

from src.core import config

logger = logging.getLogger(__name__)


def call_llama(
    prompt: str,
    n_predict: int = 512,
    temperature: float = 0.0,
    stop: Optional[List[str]] = None,
) -> str:
    """
    Send a prompt to llama.cpp server and return generated text.
    """

    # ✅ Ensure correct endpoint
    base_url = config.LLAMA_API_URL.rstrip("/")

    if not base_url.endswith("/completion"):
        url = f"{base_url}/completion"
    else:
        url = base_url

    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
    }

    if stop:
        payload["stop"] = stop

    logger.info(f"[llama_api] Sending request → {url}")

    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()

    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"❌ Cannot connect to llama.cpp server at {url}\n"
            f"👉 Make sure it is running on port 8081"
        ) from exc

    except requests.exceptions.Timeout:
        raise RuntimeError(
            f"❌ llama.cpp server timed out (120s)\n"
            f"👉 Try reducing n_predict or check model performance"
        )

    except requests.exceptions.HTTPError:
        raise RuntimeError(
            f"❌ HTTP Error {response.status_code}\n{response.text}"
        )

    # ✅ Parse response safely
    try:
        data = response.json()
    except Exception:
        raise RuntimeError(
            f"❌ Invalid JSON response from llama.cpp:\n{response.text}"
        )

    # ✅ Handle different formats
    if "content" in data:
        text = data["content"]

    elif "choices" in data:
        text = data["choices"][0].get("text", "")

    elif "text" in data:
        text = data["text"]

    else:
        raise RuntimeError(
            f"❌ Unknown response format\nKeys: {list(data.keys())}"
        )

    text = text.strip()

    logger.info(f"[llama_api] Received {len(text)} chars")

    return text


# ──────────────────────────────────────────────
# 🔍 Quick Test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    try:
        reply = call_llama(
            "Say hello in one sentence.",
            n_predict=50,
            temperature=0
        )
        print("\n✅ llama.cpp reply:\n", reply)

    except RuntimeError as e:
        print("\n❌ ERROR:\n", e)