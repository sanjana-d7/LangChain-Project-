"""LangChain tool-calling agent with buffer memory."""

from __future__ import annotations

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from config import CHAT_BACKEND, GEMINI_CHAT_MODEL, OPENAI_CHAT_MODEL
from config import require_google_key, require_openai_key
from tools_builtins import calculator, local_time_iso
from vector_tools import search_project_knowledge_faiss, search_project_knowledge_pinecone


def build_agent_executor(*, verbose: bool = True) -> AgentExecutor:
    if CHAT_BACKEND == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=GEMINI_CHAT_MODEL,
            google_api_key=require_google_key(),
            temperature=0,
        )
    else:
        llm = ChatOpenAI(
            model=OPENAI_CHAT_MODEL,
            api_key=require_openai_key(),
            temperature=0,
        )
    tools = [
        calculator,
        local_time_iso,
        search_project_knowledge_faiss,
        search_project_knowledge_pinecone,
    ]

    system = (
        "You are an advanced conversational assistant. You remember prior turns in this session. "
        "When the user asks for math, exact time, or internal project facts, call tools instead of guessing. "
        "For general knowledge, answer directly. Keep answers concise."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=verbose,
        max_iterations=12,
        handle_parsing_errors=True,
    )
