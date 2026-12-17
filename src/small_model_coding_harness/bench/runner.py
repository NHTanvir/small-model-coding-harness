"""30 tool-call prompts against your model: how often is the call valid raw, and how often after repair."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from .. import pipeline, repair
from ..changelog import Changes
from ..profiles import Profile
from ..upstream import Upstream


@dataclass
class Case:
    id: str
    raw_valid: bool = False
    raw_correct: bool = False
    fixed_valid: bool = False
    fixed_correct: bool = False
    note: str = ""


@dataclass
class Report:
    model: str
    cases: list[Case] = field(default_factory=list)

    def rate(self, attr: str) -> float:
        return sum(getattr(c, attr) for c in self.cases) / len(self.cases) if self.cases else 0.0


def load_prompts() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = resources.files("small_model_coding_harness") / "bench"
    prompts = [json.loads(ln) for ln in (root / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    return prompts, json.loads((root / "tools.json").read_text(encoding="utf-8"))


def judge(msg: dict[str, Any], tools: list[dict[str, Any]], expect: dict[str, Any]) -> tuple[bool, bool]:
    """(valid, correct): valid = a known tool with all required arguments; correct = also the expected tool and arguments."""
    calls = msg.get("tool_calls") or []
    if not calls:
        return False, False
    idx = repair.tool_index(tools)
    fn = calls[0].get("function", {})
    args, _ = repair.validate(fn.get("name", ""), fn.get("arguments", "{}"), idx)
    if args is None:
        return False, False
    correct = fn["name"] == expect["name"] and all(
        str(args.get(k, "")).strip().lower() == str(v).strip().lower() for k, v in expect.get("args", {}).items()
    )
    return True, correct


def run(
    up: Upstream, model: str, p: Profile, headers: dict[str, str] | None = None, limit: int | None = None
) -> Report:
    prompts, tools = load_prompts()
    rep = Report(model)
    for item in prompts[:limit]:
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a coding assistant. Use the tools to act."},
                {"role": "user", "content": item["prompt"]},
            ],
            "tools": tools,
            "stream": False,
        }
        ch = Changes()
        case = Case(item["id"])
        try:
            status, resp = pipeline.fetch(up, pipeline.prepare_request(body, p, ch), headers or {}, p, ch)
        except Exception as error:
            case.note = str(error)[:120]
            rep.cases.append(case)
            continue
        if status != 200 or not isinstance(resp, dict):
            case.note = f"HTTP {status}"
            rep.cases.append(case)
            continue
        raw_msg = copy.deepcopy((resp.get("choices") or [{}])[0].get("message", {}))
        case.raw_valid, case.raw_correct = judge(raw_msg, tools, item["expect"])
        fixed = pipeline.finalize(resp, tools, p, Changes())
        case.fixed_valid, case.fixed_correct = judge(fixed["choices"][0]["message"], tools, item["expect"])
        rep.cases.append(case)
    return rep


def table(rep: Report) -> str:
    n = len(rep.cases)
    return "\n".join(
        [
            f"model: {rep.model}   prompts: {n}",
            f"valid call rate:    raw {rep.rate('raw_valid'):.0%}  ->  with harness {rep.rate('fixed_valid'):.0%}",
            f"correct call rate:  raw {rep.rate('raw_correct'):.0%}  ->  with harness {rep.rate('fixed_correct'):.0%}",
            *[f"  {c.id}: {c.note}" for c in rep.cases if c.note],
        ]
    )
