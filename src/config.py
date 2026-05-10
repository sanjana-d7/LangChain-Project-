"""Environment: load `.env` from repo root; file wins over stale shell exports."""

import os
import warnings

from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DOTENV_PATH = _PROJECT_ROOT / ".env"


def _clean_secret(value: str | None) -> str:
    """Strip quotes/BOM/CRLF so keys pasted from Windows into WSL `.env` still authenticate."""
    if not value:
        return ""
    s = value.strip().strip('"').strip("'")
    s = s.removeprefix("\ufeff").replace("\r", "").replace("\n", "").strip()
    return s


# ``override=True`` so a wrongly exported OPENAI_API_KEY in the terminal does not mask `.env`
load_dotenv(_DOTENV_PATH, override=True)

OPENAI_API_KEY = _clean_secret(os.getenv("OPENAI_API_KEY"))
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
# Gemini (Google AI Studio): https://aistudio.google.com/apikey — use GOOGLE_API_KEY or GEMINI_API_KEY
GOOGLE_API_KEY = _clean_secret(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
def _resolve_gemini_chat_model(raw: str | None) -> str:
    """Older ``gemini-1.5-*`` IDs often return 404 on v1beta; prefer current Flash IDs."""

    chosen = (raw or "gemini-2.5-flash").strip()
    if not chosen:
        return "gemini-2.5-flash"
    if chosen.startswith("gemini-1.5"):
        fallback = "gemini-2.5-flash"
        warnings.warn(
            f'`GEMINI_CHAT_MODEL={chosen}` is not available on the current Gemini API (404 NOT_FOUND). '
            f'Using `{fallback}` instead — set GEMINI_CHAT_MODEL in `{_DOTENV_PATH}` to a supported ID '
            "(see https://ai.google.dev/gemini-api/docs/models).",
            UserWarning,
            stacklevel=1,
        )
        return fallback
    return chosen


# Google retires aliases; pinned IDs like ``gemini-2.5-flash`` work on v1beta.
GEMINI_CHAT_MODEL = _resolve_gemini_chat_model(os.getenv("GEMINI_CHAT_MODEL"))
GOOGLE_EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL", "models/text-embedding-004")
# Chat LLM backend: ``openai`` (default) or ``gemini``
CHAT_BACKEND = (os.getenv("CHAT_BACKEND") or "openai").strip().lower()
PINECONE_API_KEY = _clean_secret(os.getenv("PINECONE_API_KEY"))
PINECONE_INDEX = (os.getenv("PINECONE_INDEX") or "").strip()


def require_openai_key() -> str:
    """Return a non-placeholder ``OPENAI_API_KEY`` or raise with setup instructions."""

    key = _clean_secret(OPENAI_API_KEY)
    if not key:
        raise RuntimeError(
            f"OPENAI_API_KEY missing after loading `{_DOTENV_PATH}`. "
            "If you exported OPENAI_API_KEY earlier, run: unset OPENAI_API_KEY "
            "Then set the key inside `.env` only. "
            "https://platform.openai.com/account/api-keys"
        )
    if key.startswith("AIza"):
        raise RuntimeError(
            "`OPENAI_API_KEY` holds a Google key (often starts with `AIza`). That value belongs in "
            "`GOOGLE_API_KEY` or `GEMINI_API_KEY`, not `OPENAI_API_KEY`. In `.env` set "
            "`CHAT_BACKEND=gemini` for Gemini chat and remove/clear `OPENAI_API_KEY` unless you "
            "also use OpenAI (`sk-...`) for embeddings/chat. Keys: "
            "https://aistudio.google.com/apikey",
        )
    bogus = (
        "sk-your-key-here",
        "sk-proj-your-key-here",
        "your-api-key",
    )
    if key.lower() in bogus or "your-key" in key.lower():
        raise RuntimeError(
            "OPENAI_API_KEY in `.env` is still a placeholder — replace it with a real key from "
            "https://platform.openai.com/account/api-keys (starts with sk-proj- or sk-...).",
        )
    if key.startswith("sk-proj-") and len(key) < 80:
        raise RuntimeError(
            f"This OPENAI_API_KEY looks fake or truncated ({len(key)} chars). "
            "`sk-proj-` secrets from OpenAI are usually about 140–170+ characters.\n"
            "Click **Create secret key**, then **copy the full line once** (do not shorten to xxxx)."
        )
    if len(key) < 48 and key.startswith("sk-"):
        raise RuntimeError(
            f"This key is only {len(key)} chars — too short to be valid. Paste the ENTIRE secret "
            "from https://platform.openai.com/account/api-keys on one line in `.env`."
        )
    return key


def require_google_key() -> str:
    """Return a non-placeholder Google/Gemini API key or raise with setup instructions."""

    key = GOOGLE_API_KEY
    if not key:
        raise RuntimeError(
            f"GOOGLE_API_KEY (or GEMINI_API_KEY) missing after loading `{_DOTENV_PATH}`. "
            "Create a key at https://aistudio.google.com/apikey and add one line: "
            "GOOGLE_API_KEY=...\nWhen using CHAT_BACKEND=gemini, this key drives the Gemini chat "
            "model. If OPENAI_API_KEY is unset, embeddings (FAISS / Pinecone query) use Google "
            "embeddings instead — Pinecone indexes built with ``ingest_pinecone.py`` + OpenAI "
            "expect 1536 dimensions; mismatched embeddings will fail until you rebuild the index.",
        )
    if len(key) < 28:
        raise RuntimeError(
            "GOOGLE_API_KEY looks too short. Copy the full key from "
            "https://aistudio.google.com/apikey into `.env` on one line.",
        )
    return key


def embeddings_use_openai() -> bool:
    """Use OpenAI embeddings when ``OPENAI_API_KEY`` is set (matches default Pinecone ingest)."""

    return bool(OPENAI_API_KEY)
