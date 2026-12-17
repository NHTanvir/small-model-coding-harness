"""The whole chain for one chat request, as plain functions around an upstream. The server and the bench both call these."""

from __future__ import annotations

import copy
import json
from typing import Any

from . import fit as fit_mod
from . import loopguard, repair, shape, thinking
from .changelog import Changes
from .profiles import Profile
from .upstream import Upstream


def prepare_request(body: dict[str, Any], p: Profile, ch: Changes) -> dict[str, Any]:
    """Sampling overrides, tool-result caps, context fitting and loop nudges. Returns a new body."""
    out = copy.deepcopy(body)
    if changed := shape.sampling(out, p):
        ch.add("sampling", ", ".join(changed))
    msgs = out.get("messages") or []
    if n := shape.cap_tool_results(msgs, p.tool_result_cap):
        ch.add("tool-result-capped", f"{n} message(s) to {p.tool_result_cap} characters")
    for what in fit_mod.fit(msgs, out.get("tools"), p.context_window, p.fit_at):
        ch.add("context-fit", what)
    if why := loopguard.nudge(msgs):
        ch.add("loop-nudge", why)
    out["messages"] = msgs
    return out


def finalize(resp: dict[str, Any], tools: list[dict[str, Any]], p: Profile, ch: Changes) -> dict[str, Any]:
    """Think-blocks out of the answer, text tool calls turned into real ones, and one call per turn."""
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.setdefault("message", {"role": "assistant", "content": ""})
    content = msg.get("content") or ""
    clean, thoughts = thinking.strip_think(content)
    if thoughts:
        msg["content"] = clean
        msg.setdefault("reasoning_content", thoughts)
        ch.add("think-block-moved", f"{len(thoughts)} characters")
    if not msg.get("tool_calls") and tools:
        calls, why = repair.repair(msg.get("content") or "", tools)
        if calls:
            msg["tool_calls"], msg["content"] = calls, ""
            choice["finish_reason"] = "tool_calls"
            ch.add("tool-call-repaired", calls[0]["function"]["name"])
        elif why and why != "no tool call found in the text":
            ch.add("tool-call-not-repaired", why)
    if p.one_call_per_turn and shape.one_call(msg):
        ch.add("one-call-per-turn", "kept the first of several tool calls")
    return resp


def fetch(
    up: Upstream, body: dict[str, Any], headers: dict[str, str], p: Profile, ch: Changes
) -> tuple[int, dict[str, Any] | str]:
    """One assembled answer from the model, with the thinking cap applied. A breach is retried once with thinking off."""
    if p.thinking_budget:
        status, _, lines, close = up.open_stream(
            "POST",
            "/v1/chat/completions",
            {**headers, "Content-Type": "application/json"},
            json.dumps({**body, "stream": True}).encode(),
        )
        if status == 200:
            try:
                resp = thinking.assemble_stream(lines, p.thinking_budget)
                close()
                return 200, resp
            except thinking.ThinkingBreach as breach:
                close()
                ch.add("thinking-capped", str(breach))
                retry = thinking.merge({**body, "stream": False}, p.disable_thinking_patch)
                ch.add(
                    "retried-with-thinking-off",
                    "no patch configured; asked again unchanged"
                    if not p.disable_thinking_patch
                    else str(p.disable_thinking_patch),
                )
                return up.post_json("/v1/chat/completions", retry, headers)
        close()
    return up.post_json("/v1/chat/completions", {**body, "stream": False}, headers)
