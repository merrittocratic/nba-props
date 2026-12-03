"""Tests for nbaprops.http: compressed responses are unpacked, plain ones are untouched."""

import gzip
import http.server
import json
import threading

import pytest

from nbaprops.http import UrllibHttp, decode_body


def test_decode_body_unpacks_gzip_only_when_marked():
    raw = json.dumps({"a": 1}).encode()
    assert decode_body(gzip.compress(raw), {"content-encoding": "gzip"}) == raw
    assert decode_body(gzip.compress(raw), {"content-encoding": "GZIP "}) == raw
    assert decode_body(raw, {}) == raw
    assert decode_body(raw, {"content-encoding": "identity"}) == raw
    assert decode_body(b"", {"content-encoding": "gzip"}) == b""


class _Handler(http.server.BaseHTTPRequestHandler):
    def _reply(self):
        asked = "gzip" in self.headers.get("Accept-Encoding", "")
        body = json.dumps({"path": self.path, "asked_gzip": asked}).encode()
        status = 200
        if self.path.startswith("/gzip-only") and not asked:
            status, body = 406, b'{"error":"gzip_required"}'
        packed = self.path.startswith(("/gzip", "/error-gzip")) and asked
        if self.path.startswith("/error-gzip"):
            status = 404
        self.send_response(status)
        if packed:
            body = gzip.compress(body)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = _reply  # noqa: N815

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._reply()

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_get_and_post_ask_for_gzip_and_unpack_it(server):
    client = UrllibHttp(timeout=5)
    got = client.get(f"{server}/gzip-only", [("limit", "100")])
    assert got.status == 200 and got.json()["asked_gzip"] is True
    assert got.json()["path"] == "/gzip-only?limit=100"
    assert client.post_json(f"{server}/gzip", {"x": 1}).json()["asked_gzip"] is True


def test_plain_response_and_compressed_error_body(server):
    client = UrllibHttp(timeout=5)
    plain = client.get(f"{server}/plain")
    assert plain.ok and plain.json()["path"] == "/plain"
    err = client.get(f"{server}/error-gzip")
    assert err.status == 404 and err.json()["path"] == "/error-gzip"
