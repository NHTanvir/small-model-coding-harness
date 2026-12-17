"""The model server behind the proxy: http.client, no shell, no dependencies."""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable, Iterator
from typing import Any
from urllib.parse import urlsplit

HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "accept-encoding",
}


class UpstreamError(Exception):
    pass


class Upstream:
    def __init__(self, url: str) -> None:
        u = urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"--upstream must be an http(s) URL, got {url!r}")
        self.https = u.scheme == "https"
        self.host = u.hostname
        self.port = u.port or (443 if self.https else 80)
        base = u.path.rstrip("/")
        self.base = base if base.endswith("/v1") else base + "/v1"

    def target(self, client_path: str) -> str:
        rest = client_path[3:] if client_path.startswith("/v1/") or client_path == "/v1" else client_path
        return self.base + (rest if rest.startswith("/") else "/" + rest)

    def _conn(self, timeout: float) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=timeout)

    def _headers(self, headers: dict[str, str]) -> dict[str, str]:
        return {k: v for k, v in headers.items() if k.lower() not in HOP}

    def request(
        self, method: str, path: str, headers: dict[str, str], body: bytes | None, timeout: float = 600
    ) -> tuple[int, dict[str, str], bytes]:
        conn = self._conn(timeout)
        try:
            conn.request(method, self.target(path), body=body, headers=self._headers(headers))
            r = conn.getresponse()
            return r.status, {k: v for k, v in r.getheaders() if k.lower() not in HOP}, r.read()
        except OSError as error:
            raise UpstreamError(f"cannot reach the model server at {self.host}:{self.port}: {error}") from error
        finally:
            conn.close()

    def post_json(
        self, path: str, body: dict[str, Any], headers: dict[str, str], timeout: float = 600
    ) -> tuple[int, dict[str, Any] | str]:
        status, _, raw = self.request(
            "POST", path, {**headers, "Content-Type": "application/json"}, json.dumps(body).encode(), timeout
        )
        try:
            return status, json.loads(raw)
        except json.JSONDecodeError:
            return status, raw.decode("utf-8", "replace")

    def open_stream(
        self, method: str, path: str, headers: dict[str, str], body: bytes | None, timeout: float = 600
    ) -> tuple[int, dict[str, str], Iterator[bytes], Callable[[], None]]:
        """(status, headers, line iterator, close). close() drops the connection, which tells the server to stop generating."""
        conn = self._conn(timeout)
        try:
            conn.request(method, self.target(path), body=body, headers=self._headers(headers))
            r = conn.getresponse()
        except OSError as error:
            conn.close()
            raise UpstreamError(f"cannot reach the model server at {self.host}:{self.port}: {error}") from error
        return r.status, {k: v for k, v in r.getheaders() if k.lower() not in HOP}, iter(r.readline, b""), conn.close

    def chunks(
        self, method: str, path: str, headers: dict[str, str], body: bytes | None, timeout: float = 600
    ) -> tuple[int, dict[str, str], Iterator[bytes], Callable[[], None]]:
        conn = self._conn(timeout)
        try:
            conn.request(method, self.target(path), body=body, headers=self._headers(headers))
            r = conn.getresponse()
        except OSError as error:
            conn.close()
            raise UpstreamError(f"cannot reach the model server at {self.host}:{self.port}: {error}") from error
        return (
            r.status,
            {k: v for k, v in r.getheaders() if k.lower() not in HOP},
            iter(lambda: r.read1(8192), b""),
            conn.close,
        )
