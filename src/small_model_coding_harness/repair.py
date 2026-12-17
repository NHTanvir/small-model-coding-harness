"""Text that was meant as a tool call -> real tool_calls. A call is accepted only for a known tool with all required arguments."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

FENCE = re.compile(r"```(?:json|tool_call|tool|python|py)?\s*\n(.*?)```", re.S)
TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
THINK = re.compile(r"<think>.*?</think>", re.S)


def tool_index(tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for t in tools:
        fn = t.get("function", t)
        if isinstance(fn, dict) and fn.get("name"):
            out[fn["name"]] = fn
    return out


def _json_objects(text: str) -> list[Any]:
    found: list[Any] = []
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", text):
        try:
            obj, _ = dec.raw_decode(text[m.start() :])
        except json.JSONDecodeError:
            continue
        found.append(obj)
    return found


def _as_call(obj: Any) -> tuple[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name") or obj.get("function_name")
    args = obj.get("arguments", obj.get("args", obj.get("parameters", obj.get("input", {}))))
    return (str(name), args) if name else None


def _pythonic(text: str, tools: dict[str, dict[str, Any]]) -> list[tuple[str, Any]]:
    out = []
    for line in text.strip().splitlines() or [text]:
        try:
            node = ast.parse(line.strip(), mode="eval").body
        except SyntaxError:
            continue
        if not isinstance(node, ast.Call):
            continue
        fname = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else node.func.attr
            if isinstance(node.func, ast.Attribute)
            else ""
        )
        if fname not in tools:
            continue
        try:
            args = {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg}
            props = list((tools[fname].get("parameters") or {}).get("properties", {}))
            for pos, v in zip(props, node.args, strict=False):
                args[pos] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            continue
        out.append((fname, args))
    return out


def candidates(text: str, tools: dict[str, dict[str, Any]]) -> list[tuple[str, Any]]:
    """Every (name, args) a reply seems to contain: fenced blocks, <tool_call> tags, bare JSON, then Python-style calls."""
    clean = THINK.sub("", text)
    chunks = [m.group(1) for m in TAG.finditer(clean)] + [m.group(1) for m in FENCE.finditer(clean)] + [clean]
    out: list[tuple[str, Any]] = []
    for chunk in chunks:
        for obj in _json_objects(chunk):
            for o in obj if isinstance(obj, list) else [obj]:
                if (c := _as_call(o)) and c[0] in tools:
                    out.append(c)
        if out:
            return out
    for chunk in chunks:
        out = _pythonic(chunk, tools)
        if out:
            return out
    return []


def validate(name: str, args: Any, tools: dict[str, dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
    if name not in tools:
        return None, f"unknown tool {name}"
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None, "arguments are not valid JSON"
    if not isinstance(args, dict):
        return None, "arguments are not an object"
    missing = [r for r in (tools[name].get("parameters") or {}).get("required", []) if r not in args]
    if missing:
        return None, f"missing required argument(s): {', '.join(missing)}"
    return args, ""


def repair(content: str, tools_list: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """(tool_calls, why-not). An empty list with a reason means the text was left alone."""
    tools = tool_index(tools_list)
    if not tools or not content:
        return [], ""
    calls = []
    for i, (name, args) in enumerate(candidates(content, tools)):
        ok, why = validate(name, args, tools)
        if ok is None:
            return [], f"found a call to {name} but {why}"
        calls.append(
            {"id": f"call_repaired_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(ok)}}
        )
    return calls, "" if calls else "no tool call found in the text"
