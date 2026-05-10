#!/usr/bin/env python3
"""CLI: conversational AI with LangChain memory + tools (FAISS + optional Pinecone)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from textwrap import dedent
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _about_text() -> str:
    """Short architecture / setup primer (no secrets, no API calls)."""

    return dedent(
        """
        PROJECT AT A GLANCE
        -------------------
        Flow: chat.py -> build_agent_executor() loads your LLM from `.env`, wires tools,
              and wraps them in LangChain AgentExecutor + session memory.

        chat.py CLI
          Interactively sends your lines to the agent. Stops when you type quit / exit.

        src/agent.py
          Builds Gemini or OpenAI chat (see CHAT_BACKEND in `.env`).
          Registers tools + ConversationBufferMemory (short-term recall in this session).

        src/tools_builtins.py
          calculator - safe arithmetic: + - * / ** and sqrt(...)
          local_time_iso - machine clock

        src/vector_tools.py
          search_project_knowledge_faiss - small built-in snippets + embeddings
          search_project_knowledge_pinecone - optional cloud index when configured

        src/config.py + .env (repo root)
          API keys and model IDs (never commit `.env`).
          Gemini: GOOGLE_API_KEY or GEMINI_API_KEY, CHAT_BACKEND=gemini.
          Embeddings use OpenAI if OPENAI_API_KEY is set; otherwise Google embeddings.

        HOW TO RUN
        ----------
          cd <this repo>

          python3 -m venv .venv

          POSIX:   source .venv/bin/activate

          Windows PowerShell:   .venv\\Scripts\\Activate.ps1

          pip install -r requirements.txt

        Copy `.env.example` to `.env`, fill keys. Then:

          python3 chat.py
          python3 chat.py --about
          python3 chat.py -v          # debug: chains + tool calls (noisy with Gemini)
          python3 chat.py --single \"What is 9 * 10?\"
        """
    ).strip()


def _flatten_assistant_output(content: Any) -> str:
    """Turn Gemini multimodal/part blobs into readable terminal text.

    Newer Gemini responses can expose ``content`` as a list mixing dict fragments
    (``type``, ``text``, ``extras.signature`` ...) with plain strings. We only surface
    user-visible text lines, never API metadata or signatures.
    """

    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()

    parts: list[str] = []

    def walk(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, str):
            if node.strip():
                parts.append(node)
            return
        if isinstance(node, dict):
            t = node.get("text")
            if isinstance(t, str) and t:
                parts.append(t)
                return
            for nested in (
                node.get("content"),
                node.get("parts"),
                node.get("candidates"),
            ):
                if nested is not None:
                    walk(nested)
            return
        if isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    walk(content)
    return "".join(parts).strip()


def _print_banner(*, verbose: bool) -> None:
    """Session info for the terminal (never prints secrets)."""

    from config import (  # noqa: PLC0415
        CHAT_BACKEND,
        GEMINI_CHAT_MODEL,
        GOOGLE_EMBEDDING_MODEL,
        OPENAI_CHAT_MODEL,
        OPENAI_EMBEDDING_MODEL,
        PINECONE_API_KEY,
        PINECONE_INDEX,
        _DOTENV_PATH,
        embeddings_use_openai,
    )

    chat_model = GEMINI_CHAT_MODEL if CHAT_BACKEND == "gemini" else OPENAI_CHAT_MODEL
    if embeddings_use_openai():
        embed_detail = OPENAI_EMBEDDING_MODEL
    else:
        embed_detail = GOOGLE_EMBEDDING_MODEL

    pine_ok = bool(PINECONE_API_KEY and PINECONE_INDEX.strip())

    sep = "-" * 60
    print(sep)
    print(" LangChain sandbox - interactive chat")
    print(f" Config file: {_DOTENV_PATH}")
    print(f" Chat: {CHAT_BACKEND.upper():7} | model: {chat_model}")
    if embeddings_use_openai():
        print(f" Embeddings: OpenAI ({embed_detail})")
    else:
        print(f" Embeddings: Google ({embed_detail})")
    print(f" Retrieval: {'FAISS + Pinecone' if pine_ok else 'FAISS only (Pinecone not set)'}")
    print(sep)
    print(" Leave: quit  or  exit  |  Ctrl+C to interrupt")
    print(" Tip:  What's (19 + 21) / 10 ?   then ask what you asked before.")
    if verbose:
        print(" Mode: VERBOSE (-v) - LangChain agent / tool traces print below.")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LangChain chat demo (OpenAI or Gemini + tools + memory).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Project wiring summary:   python chat.py --about",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print LangChain agent steps (chains/tools; noisy with some providers).",
    )
    parser.add_argument(
        "--about",
        action="store_true",
        help="Explain how modules connect and exit (no API keys, no networking).",
    )
    parser.add_argument(
        "--single",
        metavar="MSG",
        type=str,
        default=None,
        help="Ask one prompt, print assistant reply once, exit (good for scripting).",
    )

    args = parser.parse_args()

    if args.about:
        print(_about_text())
        raise SystemExit(0)

    from agent import build_agent_executor  # noqa: PLC0415

    exe = build_agent_executor(verbose=args.verbose)

    if args.single is not None:
        out = exe.invoke({"input": args.single})
        print(_flatten_assistant_output(out.get("output")))
        raise SystemExit(0)

    _print_banner(verbose=args.verbose)

    try:
        while True:
            try:
                line = input("\nYou: ").strip()
            except EOFError:
                print("\n(EOF -- goodbye.)")
                break
            if line.lower() in {"quit", "exit", ":q"}:
                print("Goodbye.")
                break
            if not line:
                continue

            print("\n... working ...")

            out = exe.invoke({"input": line})

            reply = _flatten_assistant_output(out.get("output"))
            print("\nAssistant ------------------------------------------------------------")
            print(reply if reply else "(no text reply)")

    except KeyboardInterrupt:
        print("\nStopped (Ctrl+C). Goodbye.")


if __name__ == "__main__":
    main()
