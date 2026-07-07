"""Multi-turn helpers: conversation history windowing + query rewriting.

The chat client is passed in, so this module has no Foundry / Streamlit
imports and stays importable in unit tests and eval scripts.
"""

from __future__ import annotations

from typing import Any

HISTORY_TURNS = 3


def recent_history(
    messages: list[dict[str, str]],
    turns: int = HISTORY_TURNS,
) -> list[dict[str, str]]:
    """Return the last `turns` user/assistant exchanges, oldest first."""
    return messages[-(turns * 2):] if messages else []


def history_transcript(history: list[dict[str, str]]) -> str:
    lines = []
    for message in history:
        speaker = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {message['content']}")
    return "\n".join(lines)


def rewrite_query_with_history(
    chat_client: Any,
    query: str,
    history: list[dict[str, str]],
) -> str:
    """Resolve an elliptical follow-up into a standalone search query.

    Retrieval has no memory of prior turns, so "What does it return exactly?"
    finds nothing on its own. Ask the chat model to fold in the conversation
    history before we embed/search; on any failure or empty output, fall back
    to the raw query so retrieval still runs.
    """
    if not history:
        return query

    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite the user's latest message into a short, standalone "
                "search query for a document retrieval system. Resolve any "
                "pronouns or references (e.g. 'it', 'that service') using the "
                "conversation history below. Output ONLY the rewritten query "
                "text on a single line: no quotes, no explanation, no prefix. "
                "Prefer English technical terms even if the conversation is in "
                "Turkish.\n\n"
                f"Conversation history:\n{history_transcript(history)}"
            ),
        },
        {"role": "user", "content": query},
    ]
    try:
        parts = []
        for chunk in chat_client.complete_streaming_chat(messages):
            if not chunk.choices:
                continue
            content = chunk.choices[0].delta.content
            if content:
                parts.append(content)
        raw = "".join(parts).strip()
        rewritten = raw.splitlines()[0].strip().strip('"').strip() if raw else ""
        return rewritten or query
    except Exception:
        return query
