"""
nodes.py
--------
All 8 LangGraph node functions for the MediCare Hospital agent.
Each node is self-contained, isolated, and testable independently.

Node execution order:
  memory_node → router_node → [retrieval_node | tool_node | skip_node]
              → answer_node → eval_node → save_node → END
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

from state import CapstoneState
from tools import dispatch_tool

if TYPE_CHECKING:
    pass

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_EVAL_RETRIES = 2
SLIDING_WINDOW = 6          # Keep last 6 messages (3 turns) to avoid token overflow
FAITHFULNESS_THRESHOLD = 0.7
HOSPITAL_HELPLINE = "040-66001100"
EMERGENCY_NUMBER = "040-66001199"

# ── Lazy LLM accessor (set by graph.py at startup) ───────────────────────────
_llm = None
_collection = None


def set_llm(llm):
    global _llm
    _llm = llm


def set_collection(collection):
    global _collection
    _collection = collection


def _get_llm():
    if _llm is None:
        raise RuntimeError("LLM not initialised. Call set_llm() before running the graph.")
    return _llm


def _get_collection():
    if _collection is None:
        raise RuntimeError("ChromaDB collection not set. Call set_collection() before running the graph.")
    return _collection


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 1 — memory_node
# ═══════════════════════════════════════════════════════════════════════════════

def memory_node(state: CapstoneState) -> dict:
    """
    - Append the current question to message history.
    - Apply sliding window to prevent token overflow.
    - Extract patient name if 'my name is' appears in the question.
    """
    question = state["question"]
    messages = list(state.get("messages", []))
    user_name = state.get("user_name")

    # Append current question
    messages.append({"role": "user", "content": question})

    # Sliding window — keep last SLIDING_WINDOW messages
    if len(messages) > SLIDING_WINDOW:
        messages = messages[-SLIDING_WINDOW:]

    # Extract patient name
    name_match = re.search(r"my name is\s+([A-Za-z]+)", question, re.IGNORECASE)
    if name_match:
        user_name = name_match.group(1).strip().title()

    return {
        "messages": messages,
        "user_name": user_name,
        "eval_retries": state.get("eval_retries", 0),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 2 — router_node
# ═══════════════════════════════════════════════════════════════════════════════

ROUTER_PROMPT = """You are a routing assistant for a hospital AI agent.
Based on the user's question, decide which action to take.

Routes:
- "retrieve"    : The question asks about hospital information (timings, doctors, fees, insurance, appointments, pharmacy, lab, packages, facilities, emergency, admission, discharge, COVID policy). Use this for most hospital queries.
- "tool"        : The question requires live web information, current news, today's date/time, or information that is clearly NOT in the hospital knowledge base (e.g., general health news, external information).
- "memory_only" : The question is a greeting, casual chat, a thank-you, or can be answered purely from the conversation history without any lookup.

Respond with ONE word only: retrieve, tool, or memory_only

Question: {question}
Route:"""


def router_node(state: CapstoneState) -> dict:
    """
    LLM-driven router. Returns route = 'retrieve' | 'tool' | 'memory_only'.
    Defaults to 'retrieve' on any parsing failure.
    """
    llm = _get_llm()
    question = state["question"]
    prompt = ROUTER_PROMPT.format(question=question)

    try:
        response = llm.invoke(prompt)
        raw = response.content.strip().lower()
        # Extract first word in case model adds extra text
        route = raw.split()[0] if raw else "retrieve"
        if route not in ("retrieve", "tool", "memory_only"):
            route = "retrieve"
    except Exception:
        route = "retrieve"

    print(f"[router_node] route={route}")
    return {"route": route}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 3 — retrieval_node
# ═══════════════════════════════════════════════════════════════════════════════

def retrieval_node(state: CapstoneState) -> dict:
    """
    Embed the question and query ChromaDB for the top 3 most relevant chunks.
    Formats results as a labelled context string.
    """
    from sentence_transformers import SentenceTransformer  # type: ignore

    question = state["question"]
    collection = _get_collection()

    try:
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        query_embedding = embedder.encode(question).tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3,
            include=["documents", "metadatas"],
        )

        docs = results["documents"][0] if results["documents"] else []
        metas = results["metadatas"][0] if results["metadatas"] else []

        if not docs:
            return {"retrieved": "", "sources": []}

        context_parts = []
        sources = []
        for doc, meta in zip(docs, metas):
            topic = meta.get("topic", "Unknown")
            context_parts.append(f"[{topic}]\n{doc}")
            sources.append(topic)

        retrieved = "\n\n".join(context_parts)
        print(f"[retrieval_node] retrieved topics: {sources}")
        return {"retrieved": retrieved, "sources": sources}

    except Exception as exc:
        print(f"[retrieval_node] Error: {exc}")
        return {"retrieved": "", "sources": []}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 4 — skip_node (memory-only path)
# ═══════════════════════════════════════════════════════════════════════════════

def skip_node(state: CapstoneState) -> dict:
    """For memory-only queries — no retrieval needed."""
    print("[skip_node] Skipping retrieval (memory_only route)")
    return {"retrieved": "", "sources": [], "tool_result": ""}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 5 — tool_node
# ═══════════════════════════════════════════════════════════════════════════════

def tool_node(state: CapstoneState) -> dict:
    """
    Dispatches to the appropriate tool (web search / datetime).
    Never raises exceptions — returns error strings on failure.
    """
    question = state["question"]
    print(f"[tool_node] dispatching tool for: {question}")
    result = dispatch_tool(question)
    return {"tool_result": result, "retrieved": "", "sources": []}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 6 — answer_node
# ═══════════════════════════════════════════════════════════════════════════════

ANSWER_SYSTEM_PROMPT = """You are a helpful, empathetic, and accurate patient assistant for MediCare General Hospital, Hyderabad.

STRICT RULES:
1. Answer ONLY from the provided HOSPITAL CONTEXT or TOOL RESULT below. Do NOT use your general training knowledge for hospital-specific facts (fees, timings, doctors, etc.).
2. If the context does not contain the answer, say clearly: "I'm sorry, I don't have that specific information. Please call our helpline at {helpline} for accurate details."
3. NEVER give medical advice. For any clinical question, say: "I'm not able to provide medical advice. Please consult our doctors directly."
4. For ANY emergency-related question, IMMEDIATELY provide the emergency number: {emergency}.
5. Be warm and professional. Address the patient by name if known.
6. If the patient seems distressed, respond with empathy before providing information.
{retry_instruction}

PATIENT NAME: {user_name}

HOSPITAL CONTEXT:
{context}

TOOL RESULT:
{tool_result}

CONVERSATION HISTORY:
{history}

PATIENT QUESTION: {question}

YOUR ANSWER:"""


def answer_node(state: CapstoneState) -> dict:
    """
    Builds the full system prompt and generates the LLM answer.
    Combines retrieved context + tool_result + conversation history.
    """
    llm = _get_llm()

    question = state["question"]
    retrieved = state.get("retrieved", "")
    tool_result = state.get("tool_result", "")
    user_name = state.get("user_name") or "Patient"
    messages = state.get("messages", [])
    eval_retries = state.get("eval_retries", 0)

    # Format conversation history (exclude the last user message which is the current question)
    history_msgs = [m for m in messages if not (m["role"] == "user" and m["content"] == question)]
    history = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in history_msgs[-4:]
    ) or "No previous conversation."

    retry_instruction = ""
    if eval_retries > 0:
        retry_instruction = (
            f"\n[RETRY #{eval_retries}] Your previous answer was flagged for low faithfulness. "
            "Be more strictly grounded in the context. If the context doesn't have the answer, "
            "admit it and provide the helpline number."
        )

    prompt = ANSWER_SYSTEM_PROMPT.format(
        helpline=HOSPITAL_HELPLINE,
        emergency=EMERGENCY_NUMBER,
        user_name=user_name,
        context=retrieved or "No hospital context retrieved.",
        tool_result=tool_result or "No tool result.",
        history=history,
        question=question,
        retry_instruction=retry_instruction,
    )

    try:
        response = llm.invoke(prompt)
        answer = response.content.strip()
    except Exception as exc:
        answer = (
            f"I'm sorry, I encountered a technical issue. "
            f"Please call our helpline at {HOSPITAL_HELPLINE} for assistance."
        )
        print(f"[answer_node] LLM error: {exc}")

    print(f"[answer_node] answer (first 100 chars): {answer[:100]}...")
    return {"answer": answer}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 7 — eval_node (self-reflection)
# ═══════════════════════════════════════════════════════════════════════════════

EVAL_PROMPT = """You are a faithfulness evaluator for a hospital AI assistant.

Rate how faithfully the answer is grounded in the provided context.
Score from 0.0 (completely fabricated) to 1.0 (fully grounded in context).

Rules:
- If the context is empty (memory-only or tool query), return 1.0 always.
- Penalise any specific facts (fees, doctor names, timings) that are NOT in the context.
- Reward answers that correctly admit uncertainty and refer to the helpline.

Context:
{context}

Answer to evaluate:
{answer}

Return ONLY a decimal number between 0.0 and 1.0. No explanation.
Score:"""


def eval_node(state: CapstoneState) -> dict:
    """
    LLM-based faithfulness evaluator.
    If faithfulness < 0.7 and retries < MAX_EVAL_RETRIES, trigger a retry.
    """
    llm = _get_llm()
    retrieved = state.get("retrieved", "")
    answer = state.get("answer", "")
    eval_retries = state.get("eval_retries", 0)

    # Skip evaluation for tool/memory paths
    if not retrieved:
        print("[eval_node] Skipping faithfulness check (no retrieval context). Score=1.0 PASS")
        return {"faithfulness": 1.0, "eval_retries": eval_retries}

    prompt = EVAL_PROMPT.format(context=retrieved, answer=answer)

    try:
        response = llm.invoke(prompt)
        score_str = response.content.strip()
        score = float(re.search(r"[\d.]+", score_str).group())
        score = max(0.0, min(1.0, score))
    except Exception as exc:
        print(f"[eval_node] Parsing error: {exc}. Defaulting to 1.0")
        score = 1.0

    gate = "PASS" if score >= FAITHFULNESS_THRESHOLD else "RETRY"
    print(f"[eval_node] faithfulness={score:.2f} eval_retries={eval_retries} → {gate}")

    new_retries = eval_retries + 1 if score < FAITHFULNESS_THRESHOLD else eval_retries
    return {"faithfulness": score, "eval_retries": new_retries}


# ═══════════════════════════════════════════════════════════════════════════════
# NODE 8 — save_node
# ═══════════════════════════════════════════════════════════════════════════════

def save_node(state: CapstoneState) -> dict:
    """Append the assistant answer to the message history."""
    messages = list(state.get("messages", []))
    answer = state.get("answer", "")
    messages.append({"role": "assistant", "content": answer})

    # Apply sliding window again after appending
    if len(messages) > SLIDING_WINDOW:
        messages = messages[-SLIDING_WINDOW:]

    print("[save_node] Answer saved to history.")
    return {"messages": messages}
