"""An OpenAI-compatible proxy on 127.0.0.1. Requests with tools are repaired and shaped; everything else passes through."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import pipeline, sse
from .changelog import Changes, write
from .profiles import Profile, select
from .upstream import Upstream, UpstreamError


def make_server(
    up: Upstream, profiles: list[Profile], port: int = 8089, log_dir: Path | None = None
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(
            self, status: int, body: bytes, ctype: str = "application/json", extra: dict[str, str] | None = None
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def _error(self, status: int, msg: str) -> None:
            self._send(status, json.dumps({"error": {"message": msg, "type": "harness_error"}}).encode())

        def _passthrough(self, body: bytes | None) -> None:
            headers = dict(self.headers.items())
            try:
                status, h, chunks, close = up.chunks(self.command, self.path, headers, body)
            except UpstreamError as error:
                return self._error(502, str(error))
            self.send_response(status)
            for k, v in h.items():
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                for chunk in chunks:
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                close()

        def _body(self) -> bytes | None:
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else None

        def do_GET(self) -> None:
            self._passthrough(None)

        def do_POST(self) -> None:
            raw = self._body()
            if self.path.split("?")[0].rstrip("/") != "/v1/chat/completions":
                return self._passthrough(raw)
            try:
                body = json.loads(raw or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._error(400, "the request body must be a JSON object")
            model = str(body.get("model", ""))
            p = select(profiles, model)
            ch = Changes()
            shaped = pipeline.prepare_request(body, p, ch)
            wants_stream = bool(shaped.get("stream"))
            headers = {k: v for k, v in self.headers.items() if k.lower() != "content-type"}
            if not shaped.get("tools"):
                write(log_dir, model, p.name, ch)
                return self._passthrough(json.dumps(shaped).encode())
            try:
                status, resp = pipeline.fetch(up, shaped, headers, p, ch)
            except UpstreamError as error:
                return self._error(502, str(error))
            if status != 200 or not isinstance(resp, dict):
                write(log_dir, model, p.name, ch)
                return self._send(status, json.dumps(resp).encode() if isinstance(resp, dict) else str(resp).encode())
            resp = pipeline.finalize(resp, shaped["tools"], p, ch)
            write(log_dir, model, p.name, ch)
            extra = {"X-Harness-Changes": ",".join(sorted({c["kind"] for c in ch.items}))} if ch else {}
            if wants_stream:
                self._send(200, b"".join(sse.reemit(resp)), "text/event-stream", extra)
            else:
                self._send(200, json.dumps(resp, ensure_ascii=False).encode(), extra=extra)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server
