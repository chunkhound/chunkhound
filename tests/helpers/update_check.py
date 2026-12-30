"""Fakes for the new-version notification: an installed release and PyPI."""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from chunkhound.utils import update_check

INSTALLED = "4.0.0"
LATEST = "4.1.0"
PROMPT = (
    "A new version of ChunkHound (4.1.0) is available. "
    "To update, run: uv tool upgrade chunkhound. Accept opens the release notes: "
    "https://github.com/chunkhound/chunkhound/releases/tag/v4.1.0"
)
CLI_TEXT = (
    "A new version of ChunkHound (4.1.0) is available. "
    "To update, run: uv tool upgrade chunkhound"
)
RELEASE_URL = "https://github.com/chunkhound/chunkhound/releases/tag/v4.1.0"
DAY = 24 * 60 * 60


class _Distribution:
    def __init__(self, version: str, direct_url: dict[str, Any] | None) -> None:
        self.version = version
        self._direct_url = direct_url

    def read_text(self, _name: str) -> str | None:
        return None if self._direct_url is None else json.dumps(self._direct_url)


class FakePyPI:
    """A local HTTP server in the place of pypi.org."""

    def __init__(self) -> None:
        self.requests = 0
        self.body = b""
        self.declared_length: int | None = None
        self.gate = threading.Event()
        self.gate.set()
        self.publish(LATEST)

    def publish(self, version: Any) -> None:
        self.body = json.dumps({"info": {"version": version}}).encode()


@contextmanager
def serve_pypi(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakePyPI]:
    pypi = FakePyPI()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            pypi.requests += 1
            pypi.gate.wait(10)
            length = pypi.declared_length
            self.send_response(200)
            self.send_header(
                "Content-Length", str(len(pypi.body) if length is None else length)
            )
            self.end_headers()
            self.wfile.write(pypi.body)

        def log_message(self, *_args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(
        update_check, "PYPI_URL", f"http://127.0.0.1:{server.server_port}/json"
    )
    try:
        yield pypi
    finally:
        pypi.gate.set()
        update_check.join_fetch(5)
        server.shutdown()
        server.server_close()


def install(
    monkeypatch: pytest.MonkeyPatch,
    version: str = INSTALLED,
    direct_url: dict[str, Any] | None = None,
) -> None:
    """Pretend that ``version`` is installed (a source checkout is editable)."""
    monkeypatch.setattr(
        update_check.importlib.metadata,
        "distribution",
        lambda _name: _Distribution(version, direct_url),
    )
    update_check.reset_install_cache()


def write_latest(cache_dir: Path, now: float, latest: Any = LATEST) -> None:
    (cache_dir / "latest_release.json").write_text(
        json.dumps({"latest": latest, "checked_at": now, "ok": True}), encoding="utf-8"
    )


def read_latest(cache_dir: Path) -> dict[str, Any]:
    return json.loads((cache_dir / "latest_release.json").read_text(encoding="utf-8"))


def read_notice(cache_dir: Path) -> dict[str, Any] | None:
    path = cache_dir / "last_notice.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
