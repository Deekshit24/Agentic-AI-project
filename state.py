"""
state.py
--------
CapstoneState TypedDict — designed BEFORE any node function is written.
Every field that a node reads or writes must appear here.
"""

from typing import TypedDict, List, Optional


class CapstoneState(TypedDict):
    # ── Core input / routing ────────────────────────────────────────────────
    question: str                        # The current user question
    route: str                           # 'retrieve' | 'tool' | 'memory_only'

    # ── Conversation memory ─────────────────────────────────────────────────
    messages: List[dict]                 # Full sliding-window message history
    user_name: Optional[str]             # Extracted patient name (if given)

    # ── Retrieval ───────────────────────────────────────────────────────────
    retrieved: str                       # Formatted context string from ChromaDB
    sources: List[str]                   # Topic labels of retrieved chunks

    # ── Tool use ────────────────────────────────────────────────────────────
    tool_result: str                     # String result from the tool node

    # ── Answer generation ───────────────────────────────────────────────────
    answer: str                          # The assistant's final answer

    # ── Self-reflection evaluation ──────────────────────────────────────────
    faithfulness: float                  # Score 0.0-1.0; below 0.7 triggers retry
    eval_retries: int                    # Counter; capped at MAX_EVAL_RETRIES = 2
