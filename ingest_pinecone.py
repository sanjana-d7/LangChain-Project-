#!/usr/bin/env python3

"""Upsert snippet documents into Pinecone (run once per index).



Requires in `.env`: OPENAI_API_KEY, PINECONE_API_KEY, PINECONE_INDEX

Create a Serverless index in Pinecone with dimension matching OpenAI embeddings

(e.g. 1536 for text-embedding-3-small).

"""



from __future__ import annotations



import sys

import time

from pathlib import Path



ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))



from config import OPENAI_EMBEDDING_MODEL, PINECONE_API_KEY, PINECONE_INDEX, require_openai_key

from langchain_core.documents import Document

from langchain_openai import OpenAIEmbeddings

from langchain_pinecone import PineconeVectorStore





SNIPPETS: list[tuple[str, str]] = [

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





def main() -> None:
    if not (PINECONE_API_KEY and PINECONE_INDEX):
        sys.exit("Set PINECONE_API_KEY and PINECONE_INDEX in `.env`.")

    key = require_openai_key()
    emb = OpenAIEmbeddings(api_key=key, model=OPENAI_EMBEDDING_MODEL)

    ts = str(int(time.time()))

    docs = [Document(page_content=text, metadata={"id": sid}) for sid, text in SNIPPETS]

    ids = [f"{sid}-{ts}" for sid, _ in SNIPPETS]



    vs = PineconeVectorStore(

        pinecone_api_key=PINECONE_API_KEY,

        index_name=PINECONE_INDEX,

        embedding=emb,

        text_key="text",

    )

    vs.add_documents(documents=docs, ids=ids)

    print(f"Upserted {len(docs)} documents into Pinecone index {PINECONE_INDEX!r}.")





if __name__ == "__main__":

    main()


