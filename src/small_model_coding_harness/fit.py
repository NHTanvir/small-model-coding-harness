"""Keep the prompt inside the window: old tool outputs go first, then whole old turns, never the system prompt or the last message."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

DROPPED = "[tool output dropped to fit the context window]"


def estimate(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> int:
    chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) + len(json.dumps(tools or []))
    return chars // 4


def fit(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    window: int,
    fit_at: float,
    count: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], int] = estimate,
) -> list[str]:
    """Edits `messages` in place; returns what it did."""
    limit = int(window * fit_at)
    done: list[str] = []
    if count(messages, tools) <= limit:
        return done
    last_assistant = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    for i, m in enumerate(messages):
        if count(messages, tools) <= limit:
            return done
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, str) and c != DROPPED and len(c) > 200 and i < last_assistant:
            m["content"] = DROPPED
            done.append(f"dropped the body of tool message {i}")
    while count(messages, tools) > limit:
        start = next((i for i, m in enumerate(messages) if m.get("role") != "system"), None)
        if start is None or start >= len(messages) - 1:
            break
        end = start + 1
        if messages[start].get("tool_calls"):
            while end < len(messages) - 1 and messages[end].get("role") == "tool":
                end += 1
        if end >= len(messages):
            break
        del messages[start:end]
        done.append(f"removed {end - start} old message(s)")
    return done
