"""FAISS (local) and optional Pinecone (langchain-pinecone) retrieval tools."""

from __future__ import annotations

import json

from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

from config import GOOGLE_EMBEDDING_MODEL
from config import OPENAI_EMBEDDING_MODEL, PINECONE_API_KEY, PINECONE_INDEX
from config import embeddings_use_openai, require_google_key, require_openai_key


DEFAULT_SNIPPETS: list[tuple[str, str]] = [
    (
        "demo-overview",
        "This sandbox CLI (chat.py) uses LangChain: an agent with memory, math/time tools, "
        "and optional FAISS or Pinecone retrieval over small canned snippets.",
    ),
    (
        "langchain-resume-repo",
        "This standalone repo demonstrates conversational AI via LangChain: OpenAI Chat, "
        "buffer memory, tool routing (math, clock, retrieval), FAISS in-memory embeddings, "
        "and Pinecone optionally when deployed with index + credentials.",
    ),
    (
        "memory-pattern",
        "ConversationBufferMemory attaches prior turns to prompts so assistants stay coherent "
        "while deterministic tools guard numeric or time lookups.",
    ),
]


def _embeddings() -> OpenAIEmbeddings | GoogleGenerativeAIEmbeddings:
    if embeddings_use_openai():
        key = require_openai_key()
        return OpenAIEmbeddings(api_key=key, model=OPENAI_EMBEDDING_MODEL)
    return GoogleGenerativeAIEmbeddings(
        model=GOOGLE_EMBEDDING_MODEL,
        google_api_key=require_google_key(),
    )


@lru_cache(maxsize=1)
def _faiss() -> FAISS:
    docs = [
        Document(page_content=text, metadata={"id": sid})
        for sid, text in DEFAULT_SNIPPETS
    ]
    return FAISS.from_documents(docs, embedding=_embeddings())


@lru_cache(maxsize=1)
def _pinecone_store() -> PineconeVectorStore:
    return PineconeVectorStore(
        pinecone_api_key=PINECONE_API_KEY,
        index_name=PINECONE_INDEX,
        embedding=_embeddings(),
        text_key="text",
    )


@tool
def search_project_knowledge_faiss(query: str) -> str:
    """Top-k cosine similarity snippets from the local FAISS knowledge base."""

    pairs = _faiss().similarity_search_with_score(query, k=4)
    if not pairs:
        return "(no snippets)"
    parts = []
    for doc, score in pairs:
        sid = doc.metadata.get("id", "?")
        parts.append(f"id={sid} score={score:.4f}\n{doc.page_content}")
    return "---\n".join(parts)


def pinecone_available() -> bool:
    return bool(PINECONE_API_KEY and PINECONE_INDEX)


@tool
def search_project_knowledge_pinecone(query: str) -> str:
    """Query Pinecone when keys are set. Run `python3 ingest_pinecone.py` after creating the index."""

    if not pinecone_available():
        return json.dumps({"pinecone_active": False, "hint": "Set PINECONE_API_KEY and PINECONE_INDEX"})
    try:
        pairs = _pinecone_store().similarity_search_with_score(query, k=4)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"pinecone_active": True, "error": str(exc)})
    simplified = []
    for doc, score in pairs:
        simplified.append({"id": doc.metadata.get("id"), "score": score, "text": doc.page_content})
    return json.dumps({"pinecone_active": True, "query": query, "matches": simplified}, indent=2)
