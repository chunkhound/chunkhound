"""Transport-level tests for ``_http_request`` against a loopback HTTP server.

These exercise the curl_cffi transport directly (no SSRF validation, no live
engines): status/body round-trips, the page-size cap, refused connections,
302 passthrough, and cancellation of in-flight reads.
"""

from __future__ import annotations

import http.server
import socket
import threading
import time
import urllib.error

import pytest

from chunkhound.utils.websearch_core import _MAX_PAGE_BYTES, _http_request

_TRICKLE_CHUNK = 65536
_TRICKLE_INTERVAL_S = 0.2


class _LoopbackHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _write(
        self, status: int, body: bytes, extra_headers: dict[str, str] | None = None
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_GET(self):
        if self.path == "/redir":
            self._write(302, b"redirecting", {"Location": "/ok"})
            return
        if self.path == "/big":
            self._write(200, b"x" * (_MAX_PAGE_BYTES + 4096))
            return
        if self.path == "/trickle":
            self.send_response(200)
            self.send_header("Content-Length", str(200 * _TRICKLE_CHUNK))
            self.end_headers()
            for _ in range(200):
                try:
                    self.wfile.write(b"y" * _TRICKLE_CHUNK)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                time.sleep(_TRICKLE_INTERVAL_S)
            return
        self._write(200, b"hello world")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        self._write(200, body)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture()
def http_server() -> str:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_http_request_get_round_trip(http_server) -> None:
    status, body = _http_request("get", f"{http_server}/ok")
    assert status == 200
    assert body == b"hello world"


def test_http_request_post_round_trip(http_server) -> None:
    status, body = _http_request("post", f"{http_server}/echo", data={"x": "y"})
    assert status == 200
    assert b"x=y" in body


def test_http_request_oversized_body_raises_and_releases_connection(
    http_server,
) -> None:
    with pytest.raises(ValueError):
        _http_request("get", f"{http_server}/big")
    # The aborted read must release the socket: a fresh connection works.
    assert _http_request("get", f"{http_server}/ok") == (200, b"hello world")


def test_http_request_refused_connection_surfaces_urlerror() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(urllib.error.URLError):
        _http_request("get", f"http://127.0.0.1:{port}/")


def test_http_request_preserves_302_redirect(http_server) -> None:
    # allow_redirects=False must surface the 3xx status unchanged instead of
    # curl following the redirect to the final 200.
    assert _http_request("get", f"{http_server}/redir") == (302, b"redirecting")


def test_http_request_cancel_stops_in_flight_read(http_server) -> None:
    cancel_event = threading.Event()
    results: dict[str, object] = {}

    def run() -> None:
        start = time.monotonic()
        try:
            _http_request(
                "get",
                f"{http_server}/trickle",
                timeout=10,
                cancel_event=cancel_event,
            )
        except Exception as exc:  # noqa: BLE001 - test funnel
            results["exc"] = exc
            results["elapsed"] = time.monotonic() - start

    thread = threading.Thread(target=run)
    thread.start()
    time.sleep(0.35)  # let at least one trickle chunk arrive
    cancel_event.set()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert isinstance(results.get("exc"), urllib.error.URLError)
    assert results["elapsed"] < 3.0
    # Cancellation must still release the socket for fresh connections.
    assert _http_request("get", f"{http_server}/ok") == (200, b"hello world")
