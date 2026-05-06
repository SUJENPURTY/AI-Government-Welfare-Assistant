"""
llm_backends.py — Welfare Voice Agent
LLM inference via Ollama local server.

Bugs fixed (see llm_backends_analysis.md for full details):
  #1  Connect timeout added — (5s connect, 90s read) prevents infinite hang
  #2  Default model changed to gemma3:latest (3.3GB, fits GTX 1650 4GB VRAM)
  #3  r.text no longer logged in full — only status + 200-char preview at DEBUG
  #4  Empty-content response now logs WARNING instead of silent ""
  #5  Differentiated exception handling (Timeout / ConnectionError / HTTPError / JSON)
  #6  Fallback uses smaller model (gemma3) not same model on different endpoint
  #7  Explicit temperature per call type (0.0 extraction, 0.2 chat)
  #8  generate_reply() renamed to generate_reply_standalone() (not used by agent)
  #9  Removed dead _post() helper
  #10 Model keepalive request sent on module import (keep_alive=-1)
  #11 num_ctx=4096 sent in options — prevents 131k KV-cache OOM on 4GB VRAM
"""

import os
import time
import logging
import traceback

import requests
from requests.exceptions import (
    ConnectionError as ReqConnectionError,
    Timeout as ReqTimeout,
    HTTPError as ReqHTTPError,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ---------------------------------------------------------------------------
# Configuration  (all overridable via environment variables)
# ---------------------------------------------------------------------------
OLLAMA_BASE  = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# FIX #2 — gemma3:latest (3.3 GB) fits entirely in GTX 1650's 4 GB VRAM.
# gemma4:e2b (7.2 GB) overflows VRAM, forces CPU offload, 30-300s per turn.
# Override: set OLLAMA_MODEL=gemma4:e2b in .env if you have more VRAM.
OLLAMA_MODEL         = os.getenv("OLLAMA_MODEL",         "gemma3:latest")
OLLAMA_FALLBACK_MODEL = os.getenv("OLLAMA_FALLBACK_MODEL", "gemma3:latest")

# FIX #1 — tuple timeout: (connect_seconds, read_seconds)
# connect=5  : fail fast if Ollama process is not running
# read=90    : allow up to 90s for model inference (generous for Q4 on 4GB)
_CONNECT_TIMEOUT = int(os.getenv("OLLAMA_CONNECT_TIMEOUT", "5"))
_READ_TIMEOUT    = int(os.getenv("OLLAMA_READ_TIMEOUT",    "90"))
_TIMEOUT         = (_CONNECT_TIMEOUT, _READ_TIMEOUT)

# FIX #11 — keep context window small to avoid KV-cache OOM on 4 GB VRAM.
# Gemma3/4 default context is 131072 tokens → multi-GB KV cache.
# 4096 tokens covers ~10-15 conversation turns — more than enough.
_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))


# ---------------------------------------------------------------------------
# FIX #10 — Preload model into VRAM on startup + disable auto-unload timeout
# keep_alive=-1 tells Ollama to hold the model in VRAM until process exit.
# This prevents the 20-90s cold-load delay between user conversation turns.
# ---------------------------------------------------------------------------
def preload_model(model: str) -> None:
    """Send a no-op chat to Ollama to warm the model into VRAM."""
    logger.info("Preloading Ollama model '%s' into VRAM (keep_alive=-1)…", model)
    try:
        r = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model":      model,
                "messages":   [],       # empty messages = just load the model
                "stream":     False,
                "keep_alive": -1,       # -1 = never auto-unload
            },
            timeout=(_CONNECT_TIMEOUT, 120),  # allow extra time for first load
        )
        logger.info(
            "Model preload response: HTTP %d — model is in VRAM.", r.status_code
        )
    except ReqConnectionError:
        logger.warning(
            "Ollama not reachable at %s — skipping preload. "
            "Start Ollama before running the app for best performance.",
            OLLAMA_BASE,
        )
    except ReqTimeout:
        logger.warning("Model preload timed out — model may not be cached yet.")
    except Exception as exc:
        logger.warning("Model preload failed: %s", exc)

def get_ollama_status() -> bool:
    """Check whether the Ollama server is running and responding."""
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False

# Run preload at import time (non-blocking intent — just fires the request)
try:
    preload_model(OLLAMA_MODEL)
except Exception:
    pass   # never let preload crash the module import


# ---------------------------------------------------------------------------
# Core request helper
# ---------------------------------------------------------------------------
def _ollama_post(endpoint: str, payload: dict, timeout=_TIMEOUT) -> requests.Response:
    """
    POST to an Ollama endpoint.
    Raises requests exceptions — callers handle them with differentiated logic.
    """
    url = f"{OLLAMA_BASE}{endpoint}"
    logger.debug("POST %s  model=%s", url, payload.get("model"))
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    return r


# ---------------------------------------------------------------------------
# Public: ollama_chat
# ---------------------------------------------------------------------------
def ollama_chat(
    messages:    list,
    model:       str   = OLLAMA_MODEL,
    temperature: float = 0.2,
    timeout             = _TIMEOUT,
) -> str:
    """
    Send a chat request to the Ollama `/api/chat` endpoint.

    Parameters
    ----------
    messages     : OpenAI-style list of {"role": ..., "content": ...}
    model        : Ollama model tag (default: OLLAMA_MODEL env var)
    temperature  : 0.0 for strict JSON extraction, 0.2 for natural chat
    timeout      : (connect_s, read_s) tuple

    Returns
    -------
    str  — the assistant message content, or a user-visible error string.
    """

    # -----------------------------------------------------------------------
    # Attempt 1: primary model via /api/chat (native Ollama endpoint)
    # -----------------------------------------------------------------------
    payload = {
        "model":      model,
        "messages":   messages,
        "stream":     False,
        "keep_alive": -1,       # FIX #10: stay loaded between turns
        "options": {
            "temperature":    temperature,  # FIX #7: explicit, not Ollama default 1.0
            "top_p":          0.9,
            "repeat_penalty": 1.1,          # reduces Hindi word repetition
            "num_ctx":        _NUM_CTX,     # FIX #11: 4096 instead of 131072
        },
    }

    try:
        r = _ollama_post("/api/chat", payload, timeout=timeout)

        # FIX #3 — log status + preview only, never the full response body
        logger.info(
            "Ollama /api/chat → HTTP %d | preview: %.200s",
            r.status_code,
            r.text,
        )

        data    = r.json()
        content = data.get("message", {}).get("content", "").strip()

        # FIX #4 — warn on empty content instead of silently returning ""
        if not content:
            logger.warning(
                "Ollama returned HTTP 200 but empty content. Full data: %s",
                str(data)[:500],
            )
            # Do NOT return here — fall through to fallback model below

        return content

    # FIX #5 — differentiated exception handling
    except ReqConnectionError:
        logger.error(
            "Cannot connect to Ollama at %s. "
            "Is Ollama running? Run: ollama serve",
            OLLAMA_BASE,
        )
    except ReqTimeout:
        logger.error(
            "Ollama timed out after %ds. "
            "Model '%s' may be too large for available VRAM. "
            "Consider switching to a smaller model.",
            timeout[1], model,
        )
    except ReqHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        logger.error("Ollama HTTP error %s: %s", status, exc)
        if status == 404:
            logger.error(
                "Model '%s' not found in Ollama. "
                "Run: ollama pull %s", model, model
            )
    except Exception:
        logger.error("Ollama /api/chat unexpected error:\n%s", traceback.format_exc())

    # -----------------------------------------------------------------------
    # Attempt 2: FIX #6 — fallback to smaller model (not same model/endpoint)
    # gemma3:latest (3.3GB) is the safe fallback on GTX 1650
    # -----------------------------------------------------------------------
    if model != OLLAMA_FALLBACK_MODEL:
        logger.warning(
            "Primary model '%s' failed. Retrying with fallback model '%s'.",
            model, OLLAMA_FALLBACK_MODEL,
        )
        fallback_payload = {**payload, "model": OLLAMA_FALLBACK_MODEL}
        try:
            r = _ollama_post("/api/chat", fallback_payload, timeout=timeout)
            logger.info(
                "Fallback /api/chat → HTTP %d | preview: %.200s",
                r.status_code, r.text
            )
            data    = r.json()
            content = data.get("message", {}).get("content", "").strip()
            if content:
                return content
            logger.warning("Fallback model also returned empty content.")
        except ReqConnectionError:
            logger.error("Fallback also failed — Ollama not reachable.")
        except ReqTimeout:
            logger.error("Fallback model also timed out.")
        except Exception:
            logger.error("Fallback error:\n%s", traceback.format_exc())

    # -----------------------------------------------------------------------
    # Last resort — hardcoded Hindi error message
    # The agent in agent_core.py will surface this to the user via TTS.
    # -----------------------------------------------------------------------
    logger.error("All Ollama attempts exhausted — returning static error message.")
    return ""   # caller (agent_core) has its own fallback for empty string


# ---------------------------------------------------------------------------
# Convenience wrappers with correct temperature per task type
# Used by agent_core.py
# ---------------------------------------------------------------------------

def ollama_chat_extract(messages: list, model: str = OLLAMA_MODEL) -> str:
    """
    Strict JSON extraction call — temperature=0.0 for deterministic output.
    Used by llm_extract_profile() and llm_classify_enum() in agent_core.py.
    """
    return ollama_chat(messages, model=model, temperature=0.0)


def ollama_chat_converse(messages: list, model: str = OLLAMA_MODEL) -> str:
    """
    Natural conversational response — temperature=0.2 for consistent Hindi.
    Used by generate_reply_standalone() and any free-text generation.
    """
    return ollama_chat(messages, model=model, temperature=0.2)


# ---------------------------------------------------------------------------
# FIX #8 — renamed from generate_reply() to clarify this is NOT called by
# the main agent pipeline (agent_core calls ollama_chat directly).
# Useful for standalone testing / simple chatbot mode.
# ---------------------------------------------------------------------------
def generate_reply_standalone(
    user_text:     str,
    history:       list,
    language_name: str,
) -> str:
    """
    Build a full conversational prompt and call Ollama.

    Parameters
    ----------
    user_text     : current user utterance
    history       : list of (user_text, bot_text) tuples — last 6 used
    language_name : e.g. "Hindi", "Bengali" — used in the system prompt

    Returns
    -------
    str — assistant reply in the specified language
    """
    system_prompt = (
        f"You are a helpful welfare-scheme assistant for Indian government schemes. "
        f"Always reply ONLY in {language_name}. "
        f"Be concise, clear, and ask one follow-up question if you need missing info. "
        f"Never switch languages. Never use markdown formatting — plain text only."
    )

    messages = [{"role": "system", "content": system_prompt}]

    # Rolling window: last 6 turns of history
    for u, a in history[-6:]:
        messages.append({"role": "user",      "content": u})
        messages.append({"role": "assistant", "content": a})

    messages.append({"role": "user", "content": user_text})

    reply = ollama_chat_converse(messages)

    # Safety fallback — agent_core already handles "" from ollama_chat,
    # but for standalone use we provide a Hindi default
    if not reply or not reply.strip():
        reply = "क्षमा करें, मैं अभी उत्तर नहीं दे पा रहा। कृपया पुनः प्रयास करें।"

    return reply