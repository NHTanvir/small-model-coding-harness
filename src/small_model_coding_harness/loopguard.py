"""The same tool call over and over: tell the model so, in the last tool result."""

from __future__ import annotations

import json
from typing import Any


def call_key(call: dict[str, Any]) -> str:
    fn = call.get("function", {})
    args = fn.get("arguments", "")
    try:
        args = (
            json.dumps(json.loads(args), sort_keys=True) if isinstance(args, str) else json.dumps(args, sort_keys=True)
        )
    except json.JSONDecodeError:
        pass
    return f"{fn.get('name')}|{args}"


def repeats(messages: list[dict[str, Any]]) -> tuple[str, int]:
    """(name, how many identical consecutive calls ended the history)."""
    keys = [call_key(c) for m in messages if m.get("role") == "assistant" for c in (m.get("tool_calls") or [])[:1]]
    if not keys:
        return "", 0
    n = 1
    while n < len(keys) and keys[-1 - n] == keys[-1]:
        n += 1
    return keys[-1].split("|", 1)[0], n


def nudge(messages: list[dict[str, Any]], after: int = 3) -> str | None:
    name, n = repeats(messages)
    if (
        n < after
        or not messages
        or messages[-1].get("role") != "tool"
        or not isinstance(messages[-1].get("content"), str)
    ):
        return None
    note = f"\n\n[harness note: you have called {name} with the same arguments {n} times and got the same result. Try a different approach, or explain what is blocking you.]"
    messages[-1]["content"] += note
    return f"{name} repeated {n} times"
