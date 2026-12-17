"""profiles.toml: strict keys, model matching by the longest substring."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any


class ProfileError(Exception):
    pass


@dataclass
class Profile:
    name: str
    match: str = ""
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    context_window: int = 8192
    tool_result_cap: int = 4000
    fit_at: float = 0.8
    one_call_per_turn: bool = True
    thinking_budget: int = 0
    disable_thinking_patch: dict[str, Any] = field(default_factory=dict)


FLOATS = ("temperature", "top_p", "fit_at")
INTS = ("max_tokens", "context_window", "tool_result_cap", "thinking_budget")
KNOWN = {"match", "one_call_per_turn", "disable_thinking_patch", *FLOATS, *INTS}


def parse(data: dict[str, Any], where: str = "profiles.toml") -> list[Profile]:
    out = []
    for name, spec in data.items():
        if not isinstance(spec, dict):
            raise ProfileError(f"{where}: [{name}] must be a table")
        for k in spec:
            if k not in KNOWN:
                raise ProfileError(f"{where}: [{name}] unknown key '{k}' (known: {', '.join(sorted(KNOWN))})")
        p = Profile(name)
        for k, v in spec.items():
            if k in FLOATS:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                    raise ProfileError(f"{where}: [{name}].{k} must be a non-negative number")
                setattr(p, k, float(v))
            elif k in INTS:
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ProfileError(f"{where}: [{name}].{k} must be a non-negative integer")
                setattr(p, k, v)
            elif k == "one_call_per_turn":
                if not isinstance(v, bool):
                    raise ProfileError(f"{where}: [{name}].one_call_per_turn must be true or false")
                p.one_call_per_turn = v
            elif k == "match":
                p.match = str(v).lower()
            elif k == "disable_thinking_patch":
                if not isinstance(v, dict):
                    raise ProfileError(f"{where}: [{name}].disable_thinking_patch must be a table")
                p.disable_thinking_patch = v
        if not 0 < p.fit_at <= 1:
            raise ProfileError(f"{where}: [{name}].fit_at must be above 0 and at most 1")
        out.append(p)
    return out


def load(path: Path | None = None) -> list[Profile]:
    if path is None:
        return parse(
            tomllib.loads((resources.files("small_model_coding_harness") / "profiles.toml").read_text(encoding="utf-8"))
        )
    try:
        return parse(tomllib.loads(path.read_text(encoding="utf-8")), str(path))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ProfileError(f"cannot read {path}: {error}") from error


def select(profiles: list[Profile], model: str) -> Profile:
    low = model.lower()
    hits = [p for p in profiles if p.match and p.match in low]
    if hits:
        return max(hits, key=lambda p: len(p.match))
    return next((p for p in profiles if p.name == "default"), profiles[0] if profiles else Profile("default"))
