"""Minimal stdlib HTTP client. Swappable in tests via the `Http` protocol."""

from __future__ import annotations

import gzip
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

USER_AGENT = "nba-props-capture/0.1"
# Polymarket's gamma API serves large pages compressed only (HTTP 406 without this header,
# from 2026-12-02). Sent on every request; bodies are unpacked in `decode_body`.
BASE_HEADERS = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}


def decode_body(body: bytes, headers: dict[str, str]) -> bytes:
    """The body as plain bytes: gunzipped when the server says it is gzip."""
    if headers.get("content-encoding", "").strip().lower() == "gzip" and body:
        return gzip.decompress(body)
    return body


@dataclass
class Response:
    status: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self):
        return json.loads(self.body)


class Http(Protocol):
    def get(self, url: str, params: list[tuple[str, str]] | None = None) -> Response: ...

    def post_json(self, url: str, payload: object) -> Response: ...


class UrllibHttp:
    def __init__(self, timeout: float = 60.0):
        self.timeout = timeout

    def get(self, url: str, params: list[tuple[str, str]] | None = None) -> Response:
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        return self._send(urllib.request.Request(url, headers=dict(BASE_HEADERS)))

    def post_json(self, url: str, payload: object) -> Response:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={**BASE_HEADERS, "Content-Type": "application/json"},
            method="POST",
        )
        return self._send(req)

    def _send(self, req: urllib.request.Request) -> Response:
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return Response(resp.status, decode_body(resp.read(), headers), headers)
        except urllib.error.HTTPError as e:
            headers = {k.lower(): v for k, v in e.headers.items()}
            return Response(e.code, decode_body(e.read(), headers), headers)
