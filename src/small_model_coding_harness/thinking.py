"""Thinking budget. On a breach: abort, retry once with the profile's thinking-off patch, and never turn thinking back on."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterable
from typing import Any

THINK = re.compile(r"<think>(.*?)</think>", re.S)


class ThinkingBreach(Exception):
    pass


def tokens(text: str) -> int:
    return len(text) // 4


def strip_think(content: str) -> tuple[str, str]:
    """(answer without <think> blocks, the thoughts). An unclosed block at the end counts as thought too."""
    thoughts = "\n".join(m.group(1).strip() for m in THINK.finditer(content))
    clean = THINK.sub("", content)
    if "<think>" in clean:
        head, _, tail = clean.partition("<think>")
        thoughts += tail
        clean = head
    return clean.strip(), thoughts.strip()


def merge(body: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """The request with the thinking-off patch merged in (nested tables are merged, not replaced)."""
    out = copy.deepcopy(body)

    def go(dst: dict[str, Any], src: dict[str, Any]) -> None:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                go(dst[k], v)
            else:
                dst[k] = copy.deepcopy(v)

    go(out, patch)
    return out


def assemble_stream(lines: Iterable[bytes], budget: int = 0) -> dict[str, Any]:
    """Rebuild one chat.completion from SSE lines. With a budget, raise ThinkingBreach as soon as the reasoning exceeds it."""
    content, reasoning, finish, usage = "", "", None, None
    calls: dict[int, dict[str, Any]] = {}
    base: dict[str, Any] = {}
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
            continue
        try:
            ev = json.loads(line[5:])
        except json.JSONDecodeError:
            continue
        base = {k: ev[k] for k in ("id", "created", "model") if k in ev} or base
        usage = ev.get("usage") or usage
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            content += d.get("content") or ""
            reasoning += d.get("reasoning_content") or d.get("reasoning") or ""
            for tc in d.get("tool_calls") or []:
                cur = calls.setdefault(
                    int(tc.get("index", 0)), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                cur["id"] = tc.get("id") or cur["id"]
                fn = tc.get("function") or {}
                cur["function"]["name"] += fn.get("name") or ""
                cur["function"]["arguments"] += fn.get("arguments") or ""
            finish = ch.get("finish_reason") or finish
        if budget and tokens(reasoning) + tokens(strip_think(content)[1]) > budget:
            raise ThinkingBreach(f"reasoning passed {budget} tokens")
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
    return {
        **base,
        "object": "chat.completion",
        "choices": [{"index": 0, "message": msg, "finish_reason": finish or "stop"}],
        **({"usage": usage} if usage else {}),
    }


def breached(resp: dict[str, Any], budget: int) -> bool:
    """For a non-streamed answer: did the model think past the budget?"""
    if not budget:
        return False
    msg = (resp.get("choices") or [{}])[0].get("message", {})
    used = int(((resp.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    return (
        max(used, tokens(msg.get("reasoning_content") or "") + tokens(strip_think(msg.get("content") or "")[1]))
        > budget
    )
