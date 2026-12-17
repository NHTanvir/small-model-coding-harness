"""Request and response shaping: one call per turn, capped tool results, sampling overrides."""

from __future__ import annotations

from typing import Any

from .profiles import Profile


def one_call(message: dict[str, Any]) -> bool:
    """Keep only the first tool call. Small models that fire several at once rarely get the later ones right."""
    calls = message.get("tool_calls") or []
    if len(calls) > 1:
        message["tool_calls"] = calls[:1]
        return True
    return False


def cap_text(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    head, tail = int(cap * 0.65), int(cap * 0.3)
    return f"{text[:head]}\n[... {len(text) - head - tail} characters omitted by small-model-coding-harness ...]\n{text[-tail:]}"


def cap_tool_results(messages: list[dict[str, Any]], cap: int) -> int:
    n = 0
    for m in messages:
        c = m.get("content")
        if m.get("role") == "tool" and isinstance(c, str) and len(c) > cap:
            m["content"] = cap_text(c, cap)
            n += 1
    return n


def sampling(body: dict[str, Any], p: Profile) -> list[str]:
    changed = []
    for key in ("temperature", "top_p", "max_tokens"):
        v = getattr(p, key)
        if v is not None and body.get(key) != v:
            body[key] = v
            changed.append(f"{key}={v}")
    return changed
