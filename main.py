"""
api/main.py
-----------
FastAPI deployment for the MediCare Hospital AI Assistant.

Endpoints:
  POST /chat          — send a message; receive agent reply
  GET  /history/{tid} — retrieve conversation history for a thread
  POST /new           — reset a conversation thread
  GET  /health        — health check
  GET  /              — API info

Run with:
  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Then open: http://localhost:8000/docs  (Swagger UI)
"""

from __future__ import annotations

import sys
import os
import uuid

# Allow imports from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Lazy import — graph is built on first request (expensive operation)
_app_instance = None


def get_graph_app():
    global _app_instance
    if _app_instance is None:
        from graph import build_graph  # type: ignore
        _app_instance = build_graph()
    return _app_instance


# ── FastAPI app setup ─────────────────────────────────────────────────────────

app = FastAPI(
    title="MediCare Hospital AI Assistant",
    description=(
        "An intelligent 24/7 patient assistant for MediCare General Hospital, Hyderabad. "
        "Powered by LangGraph, ChromaDB RAG, Groq LLM, and live web search."
    ),
    version="1.0.0",
    contact={
        "name": "MediCare IT Support",
        "email": "it@medicarehyd.in",
    },
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory thread store (for demo; use Redis/DB in production) ─────────────
# Stores per-thread conversation history for the /history endpoint
_thread_history: dict[str, list] = {}


# ── Pydantic models ───────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        example="What are the OPD timings on Saturday?",
    )
    thread_id: str = Field(
        default="",
        description="Conversation thread ID. Leave empty to auto-generate a new one.",
        example="patient-session-001",
    )


class ChatResponse(BaseModel):
    answer: str
    thread_id: str
    route: str
    sources: list[str]
    faithfulness: float
    user_name: str | None


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[dict]


class NewSessionResponse(BaseModel):
    thread_id: str
    message: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    return {
        "name": "MediCare Hospital AI Assistant",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "chat": "POST /chat",
            "history": "GET /history/{thread_id}",
            "new_session": "POST /new",
            "health": "GET /health",
            "docs": "GET /docs",
        },
        "helpline": "040-66001100",
        "emergency": "040-66001199",
    }


@app.get("/health", tags=["Info"])
def health():
    return {"status": "ok", "service": "MediCare AI Assistant"}


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(request: ChatRequest):
    """
    Send a question to the MediCare Hospital AI assistant.

    - **question**: The patient's question (e.g., "What are the OPD timings?")
    - **thread_id**: Conversation session ID. Omit to start a new session.

    The agent remembers context within the same thread_id (within session).
    """
    # Generate thread_id if not provided
    thread_id = request.thread_id.strip() or str(uuid.uuid4())

    try:
        graph_app = get_graph_app()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Agent initialisation failed: {str(exc)}",
        )

    # Retrieve previous messages for this thread (to seed state)
    previous_messages = _thread_history.get(thread_id, [])

    from state import CapstoneState  # type: ignore

    config = {"configurable": {"thread_id": thread_id}}
    initial_state: CapstoneState = {
        "question": request.question,
        "messages": previous_messages,
        "route": "",
        "user_name": None,
        "retrieved": "",
        "sources": [],
        "tool_result": "",
        "answer": "",
        "faithfulness": 1.0,
        "eval_retries": 0,
    }

    try:
        result = graph_app.invoke(initial_state, config=config)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent invocation failed: {str(exc)}",
        )

    # Persist updated message history
    _thread_history[thread_id] = result.get("messages", [])

    return ChatResponse(
        answer=result.get("answer", "I'm sorry, something went wrong. Please call 040-66001100."),
        thread_id=thread_id,
        route=result.get("route", "unknown"),
        sources=result.get("sources", []),
        faithfulness=result.get("faithfulness", 1.0),
        user_name=result.get("user_name"),
    )


@app.get("/history/{thread_id}", response_model=HistoryResponse, tags=["Chat"])
def get_history(thread_id: str):
    """
    Retrieve the full conversation history for a thread.
    """
    messages = _thread_history.get(thread_id, [])
    if not messages:
        raise HTTPException(
            status_code=404,
            detail=f"No history found for thread_id '{thread_id}'.",
        )
    return HistoryResponse(thread_id=thread_id, messages=messages)


@app.post("/new", response_model=NewSessionResponse, tags=["Chat"])
def new_session():
    """
    Generate a new conversation thread ID.
    Use this to start a fresh session with no memory of previous turns.
    """
    new_tid = str(uuid.uuid4())
    _thread_history[new_tid] = []
    return NewSessionResponse(
        thread_id=new_tid,
        message="New session started. Use this thread_id in your /chat requests.",
    )
