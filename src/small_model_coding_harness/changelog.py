"""A JSONL record of everything the harness changed, so nothing it does is invisible."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Changes:
    items: list[dict[str, Any]] = field(default_factory=list)

    def add(self, kind: str, detail: str = "") -> None:
        self.items.append({"kind": kind, "detail": detail})

    def __bool__(self) -> bool:
        return bool(self.items)


def write(log_dir: Path | None, model: str, profile: str, changes: Changes) -> None:
    if log_dir is None or not changes:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    f = log_dir / f"changes-{time.strftime('%Y%m%d')}.jsonl"
    with f.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {"ts": int(time.time()), "model": model, "profile": profile, "changes": changes.items},
                ensure_ascii=False,
            )
            + "\n"
        )
