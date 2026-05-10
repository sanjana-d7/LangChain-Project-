#!/usr/bin/env python3
"""Check that `.env` loads and OpenAI accepts the API key (without LangChain).

Run from repo root with venv active:
  unset OPENAI_API_KEY
  python3 verify_openai.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Snapshot before importing `config` (load_dotenv mutates ``os.environ``).
_SHELL_HAD_OPENAI_EXPORT = "OPENAI_API_KEY" in os.environ

sys.path.insert(0, str(ROOT / "src"))

from config import _DOTENV_PATH  # noqa: E402
from config import require_openai_key  # noqa: E402


def main() -> int:
    if _SHELL_HAD_OPENAI_EXPORT:
        print(
            "NOTE: OPENAI_API_KEY was already in the environment before this script started.\n"
            "  To rely only on `.env`, open a new terminal or run: unset OPENAI_API_KEY\n",
        )

    key = require_openai_key()
    print(f".env path: {_DOTENV_PATH}")
    print(f"Key length: {len(key)} chars (expect ~140+ for sk-proj-* keys)")
    print(f"Key prefix/suffix hint: {key[:12]} … {key[-4:]}")

    from openai import OpenAI

    client = OpenAI(api_key=key)
    _ = client.models.list()  # trivial authenticated call

    print("OK: OpenAI accepted this API key.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("FAILED:", exc, file=sys.stderr)
        msg = str(exc)
        if "insufficient_quota" in msg or (
            "429" in msg and "quota" in msg.lower()
        ):
            print(
                "\nQuota / billing: your key WORKS but the account has no usable credits.\n"
                "  Add a payment method and buy credits, or upgrade plan:\n"
                "  https://platform.openai.com/account/billing\n",
                sep="",
                file=sys.stderr,
            )
        print(
            "\nTypical fixes:\n",
            "  • Create a new key at https://platform.openai.com/account/api-keys\n",
            "  • Paste into ONE line in .env: OPENAI_API_KEY=sk-proj-...\n",
            "  • No quotes, no spaces around = , save as UTF-8\n",
            "  • Billing / org limits: https://platform.openai.com/account/limits\n",
            sep="",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
