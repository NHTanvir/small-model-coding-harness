"""small-model-coding-harness: serve | doctor | bench | profiles"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, profiles
from .bench import runner
from .server import make_server
from .upstream import Upstream, UpstreamError

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_UPSTREAM = 0, 1, 2, 3


def cmd_serve(a: argparse.Namespace) -> int:
    ps = profiles.load(Path(a.profiles) if a.profiles else None)
    up = Upstream(a.upstream)
    server = make_server(up, ps, a.port, Path(a.log_dir) if a.log_dir else None)
    print(
        f"small-model-coding-harness on http://127.0.0.1:{server.server_address[1]}/v1  ->  {a.upstream}\nPoint your agent's base URL at it (any API key). Ctrl+C to stop.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return EXIT_OK


def auth(a: argparse.Namespace) -> dict[str, str]:
    key = os.environ.get(a.api_key_env, "") if a.api_key_env else ""
    return {"Authorization": f"Bearer {key}"} if key else {}


def cmd_doctor(a: argparse.Namespace) -> int:
    up = Upstream(a.upstream)
    h = auth(a)
    try:
        status, _, raw = up.request("GET", "/v1/models", h, None, 15)
    except UpstreamError as error:
        print(f"FAIL  {error}")
        return EXIT_UPSTREAM
    print(f"{'ok  ' if status == 200 else 'FAIL'}  GET /v1/models -> {status}")
    models = []
    try:
        models = [m["id"] for m in json.loads(raw).get("data", [])]
    except (json.JSONDecodeError, AttributeError, KeyError, TypeError):
        pass
    model = a.model or (models[0] if models else "")
    if not model:
        print("FAIL  no model: pass --model")
        return EXIT_USAGE
    print(f"model: {model}   profile: {profiles.select(profiles.load(), model).name}")
    tools, prompts = runner.load_prompts()[1], None
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "What time is it right now? Use the tool."}],
        "tools": [t for t in tools if t["function"]["name"] == "get_time"],
        "stream": False,
    }
    st, resp = up.post_json("/v1/chat/completions", body, h, 120)
    native = isinstance(resp, dict) and bool(((resp.get("choices") or [{}])[0].get("message") or {}).get("tool_calls"))
    print(
        f"{'ok  ' if st == 200 else 'FAIL'}  chat with tools -> {st}; native tool_calls: {'yes' if native else 'NO (the harness will repair text calls)'}"
    )
    _ = prompts
    return EXIT_OK if st == 200 else EXIT_UPSTREAM


def cmd_bench(a: argparse.Namespace) -> int:
    ps = profiles.load(Path(a.profiles) if a.profiles else None)
    p = next((x for x in ps if x.name == a.profile), None) if a.profile else profiles.select(ps, a.model)
    if p is None:
        print(f"error: no profile '{a.profile}'", file=sys.stderr)
        return EXIT_USAGE
    rep = runner.run(Upstream(a.upstream), a.model, p, auth(a), a.limit)
    print(
        json.dumps(
            {
                "model": rep.model,
                "valid_raw": rep.rate("raw_valid"),
                "valid_fixed": rep.rate("fixed_valid"),
                "correct_raw": rep.rate("raw_correct"),
                "correct_fixed": rep.rate("fixed_correct"),
            },
            indent=2,
        )
        if a.json
        else runner.table(rep)
    )
    return EXIT_OK


def cmd_profiles(a: argparse.Namespace) -> int:
    for p in profiles.load(Path(a.profiles) if a.profiles else None):
        print(
            f"{p.name:<12} match={p.match!r:<14} window={p.context_window} cap={p.tool_result_cap} thinking_budget={p.thinking_budget} one_call={p.one_call_per_turn}"
        )
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="small-model-coding-harness", description="Make small local LLMs reliable in any coding agent."
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s: argparse.ArgumentParser) -> None:
        s.add_argument(
            "--upstream",
            default="http://localhost:11434",
            help="the model server (Ollama, llama.cpp, LM Studio, vLLM); /v1 is added if missing",
        )
        s.add_argument("--profiles", help="your profiles.toml (default: the built-in one)")
        s.add_argument("--api-key-env", help="environment variable holding the upstream API key, if it needs one")

    sv = sub.add_parser("serve")
    common(sv)
    sv.add_argument("--port", type=int, default=8089, help="always bound to 127.0.0.1")
    sv.add_argument("--log-dir", help="write a JSONL record of everything the harness changed")
    sv.set_defaults(fn=cmd_serve)
    dr = sub.add_parser("doctor")
    common(dr)
    dr.add_argument("--model")
    dr.set_defaults(fn=cmd_doctor)
    be = sub.add_parser("bench")
    common(be)
    be.add_argument("--model", required=True)
    be.add_argument("--profile")
    be.add_argument("--limit", type=int)
    be.add_argument("--json", action="store_true")
    be.set_defaults(fn=cmd_bench)
    pr = sub.add_parser("profiles")
    pr.add_argument("--profiles")
    pr.set_defaults(fn=cmd_profiles)
    a = p.parse_args(argv)
    try:
        return int(a.fn(a))
    except (profiles.ProfileError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except UpstreamError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_UPSTREAM


if __name__ == "__main__":
    raise SystemExit(main())
