"""
graph.py
--------
Assembles the LangGraph StateGraph for the MediCare Hospital assistant.

Graph topology:
  memory → router → [retrieval | tool | skip]
         → answer → eval → [answer (retry) | save] → END

Components initialised here:
  - Groq LLM (llama3-70b-8192)
  - SentenceTransformer embedder
  - ChromaDB in-memory collection
  - LangGraph MemorySaver checkpointer
"""

from __future__ import annotations

import os
from dotenv import load_dotenv  # type: ignore

from langgraph.graph import StateGraph, END  # type: ignore
from langgraph.checkpoint.memory import MemorySaver  # type: ignore
from langchain_groq import ChatGroq  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore
import chromadb  # type: ignore

from state import CapstoneState
from nodes import (
    set_llm, set_collection,
    memory_node, router_node,
    retrieval_node, skip_node, tool_node,
    answer_node, eval_node, save_node,
    FAITHFULNESS_THRESHOLD, MAX_EVAL_RETRIES,
)
from knowledge_base import DOCUMENTS

load_dotenv()

# ── 1. LLM ───────────────────────────────────────────────────────────────────

def build_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file:\n"
            "  GROQ_API_KEY=gsk_..."
        )
    return ChatGroq(
        model="llama3-70b-8192",
        groq_api_key=api_key,
        temperature=0.1,
    )


# ── 2. ChromaDB + Embedder ───────────────────────────────────────────────────

def build_collection() -> chromadb.Collection:
    """
    Build an in-memory ChromaDB collection from DOCUMENTS.
    Embeddings computed using all-MiniLM-L6-v2.
    """
    print("Loading SentenceTransformer embedder...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    client = chromadb.Client()

    # Delete existing collection if it exists (for re-runs)
    try:
        client.delete_collection("medicare_kb")
    except Exception:
        pass

    collection = client.create_collection("medicare_kb")

    texts = [doc["text"] for doc in DOCUMENTS]
    ids = [doc["id"] for doc in DOCUMENTS]
    metadatas = [{"topic": doc["topic"]} for doc in DOCUMENTS]

    print(f"Computing embeddings for {len(texts)} documents...")
    embeddings = embedder.encode(texts).tolist()

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas,
    )
    print(f"ChromaDB collection built with {collection.count()} documents.")
    return collection


# ── 3. Routing decision functions ────────────────────────────────────────────

def route_decision(state: CapstoneState) -> str:
    """
    After router_node: decide which branch to take.
    Returns the name of the next node.
    """
    route = state.get("route", "retrieve")
    if route == "tool":
        return "tool"
    elif route == "memory_only":
        return "skip"
    else:
        return "retrieve"


def eval_decision(state: CapstoneState) -> str:
    """
    After eval_node: retry answer_node or proceed to save_node.
    """
    faithfulness = state.get("faithfulness", 1.0)
    eval_retries = state.get("eval_retries", 0)

    if faithfulness < FAITHFULNESS_THRESHOLD and eval_retries <= MAX_EVAL_RETRIES:
        print(f"[eval_decision] Faithfulness {faithfulness:.2f} < threshold. Retrying answer.")
        return "answer"
    return "save"


# ── 4. Graph assembly ────────────────────────────────────────────────────────

def build_graph():
    """
    Build, compile and return the LangGraph app.
    Also initialises LLM and ChromaDB and injects them into nodes.py.
    """
    # Initialise components
    llm = build_llm()
    collection = build_collection()

    # Inject into nodes module
    set_llm(llm)
    set_collection(collection)

    # Create StateGraph
    graph = StateGraph(CapstoneState)

    # Add all 8 nodes
    graph.add_node("memory", memory_node)
    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("skip", skip_node)
    graph.add_node("tool", tool_node)
    graph.add_node("answer", answer_node)
    graph.add_node("eval", eval_node)
    graph.add_node("save", save_node)

    # Fixed edges
    graph.set_entry_point("memory")
    graph.add_edge("memory", "router")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("skip", "answer")
    graph.add_edge("tool", "answer")
    graph.add_edge("answer", "eval")
    graph.add_edge("save", END)

    # Conditional edges
    graph.add_conditional_edges(
        "router",
        route_decision,
        {
            "retrieve": "retrieve",
            "skip": "skip",
            "tool": "tool",
        },
    )
    graph.add_conditional_edges(
        "eval",
        eval_decision,
        {
            "answer": "answer",
            "save": "save",
        },
    )

    # Compile with MemorySaver for multi-turn memory
    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)
    print("Graph compiled successfully.")
    return app


# ── 5. Convenience ask() helper ─────────────────────────────────────────────

_app = None  # Cached compiled graph


def get_app():
    global _app
    if _app is None:
        _app = build_graph()
    return _app


def ask(question: str, thread_id: str = "default") -> dict:
    """
    Invoke the agent with a question and thread_id.
    Returns the final state dict.
    """
    app = get_app()
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: CapstoneState = {
        "question": question,
        "messages": [],
        "route": "",
        "user_name": None,
        "retrieved": "",
        "sources": [],
        "tool_result": "",
        "answer": "",
        "faithfulness": 1.0,
        "eval_retries": 0,
    }
    result = app.invoke(initial_state, config=config)
    return result
