"""Turn an assembled chat.completion into valid chat.completion.chunk events, for clients that asked for a stream."""

from __future__ import annotations

import json
from typing import Any


def _chunk(base: dict[str, Any], delta: dict[str, Any], finish: str | None = None) -> bytes:
    body = {
        **base,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n".encode()


def reemit(resp: dict[str, Any]) -> list[bytes]:
    base = {"id": resp.get("id", "chatcmpl-harness"), "created": resp.get("created", 0), "model": resp.get("model", "")}
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    out = [_chunk(base, {"role": "assistant", "content": ""})]
    if msg.get("reasoning_content"):
        out.append(_chunk(base, {"reasoning_content": msg["reasoning_content"]}))
    if msg.get("content"):
        out.append(_chunk(base, {"content": msg["content"]}))
    for i, c in enumerate(msg.get("tool_calls") or []):
        out.append(
            _chunk(
                base,
                {
                    "tool_calls": [
                        {
                            "index": i,
                            "id": c.get("id", f"call_{i}"),
                            "type": "function",
                            "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]},
                        }
                    ]
                },
            )
        )
    out.append(_chunk(base, {}, choice.get("finish_reason") or ("tool_calls" if msg.get("tool_calls") else "stop")))
    if resp.get("usage"):
        out.append(
            f"data: {json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': [], 'usage': resp['usage']})}\n\n".encode()
        )
    out.append(b"data: [DONE]\n\n")
    return out
