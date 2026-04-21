"""
tools.py
--------
Tools used by tool_node. Tools NEVER raise exceptions — they return error strings.
Two tools implemented:
  1. web_search  — live web search via Tavily
  2. get_datetime — current date and time
"""

import os
from datetime import datetime


# ── Tool 1: Web Search via Tavily ────────────────────────────────────────────

def web_search(query: str) -> str:
    """
    Perform a live web search using the Tavily API.
    Returns a formatted string with top results.
    Falls back gracefully if API key is missing or request fails.
    """
    try:
        from tavily import TavilyClient  # type: ignore

        api_key = os.getenv("TAVILY_API_KEY", "")
        if not api_key:
            return (
                "[Web Search] TAVILY_API_KEY is not set. "
                "Please set it in your .env file to enable live web search."
            )

        client = TavilyClient(api_key=api_key)
        response = client.search(query=query, max_results=3)

        if not response or "results" not in response:
            return f"[Web Search] No results found for query: '{query}'"

        lines = [f"Web search results for '{query}':\n"]
        for i, r in enumerate(response["results"], 1):
            title = r.get("title", "No title")
            url = r.get("url", "")
            content = r.get("content", "")[:300]
            lines.append(f"{i}. {title}\n   URL: {url}\n   {content}\n")

        return "\n".join(lines)

    except ImportError:
        return (
            "[Web Search] Tavily package is not installed. "
            "Run: pip install tavily-python"
        )
    except Exception as exc:
        return f"[Web Search] Search failed: {str(exc)}"


# ── Tool 2: Current Date and Time ────────────────────────────────────────────

def get_datetime() -> str:
    """Return the current date and time in human-readable format."""
    try:
        now = datetime.now()
        return (
            f"Current date and time: "
            f"{now.strftime('%A, %d %B %Y, %I:%M %p')} IST"
        )
    except Exception as exc:
        return f"[DateTime] Could not retrieve current time: {str(exc)}"


# ── Tool dispatcher ───────────────────────────────────────────────────────────

TOOL_KEYWORDS = {
    "web_search": [
        "latest", "current", "today", "news", "update",
        "recent", "live", "now", "2024", "2025", "what is happening",
    ],
    "get_datetime": [
        "time", "date", "day", "what day", "today's date",
        "current time", "what time",
    ],
}


def dispatch_tool(question: str) -> str:
    """
    Pick and run the most appropriate tool based on the question keywords.
    Always returns a string — never raises.
    """
    q = question.lower()

    # Datetime check first (more specific)
    for kw in TOOL_KEYWORDS["get_datetime"]:
        if kw in q:
            return get_datetime()

    # Web search for everything else routed to tools
    return web_search(question)
