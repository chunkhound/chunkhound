"""Contract tests for the auth token store (spec FR-7 to FR-12, FR-2).

The store persists OAuth tokens for interactive providers. These tests pin the
external guarantees the rest of the auth stack relies on: a round-tripping JSON
file the owner alone can read, atomic writes that never destroy a good file,
and a cross-process lock.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import chunkhound.auth.token_store as token_store_module
import chunkhound.utils.atomic_write as atomic_write_module
from chunkhound.auth import TokenRecord, TokenStore, TokenStoreTimeoutError

# A worker that increments a counter file while holding the store's lock. Run in
# parallel, unlocked workers would interleave read-modify-write and lose updates.
_LOCK_WORKER = (
    "import sys, time\n"
    "from pathlib import Path\n"
    "from chunkhound.auth.token_store import TokenStore\n"
    "store = TokenStore(sys.argv[1])\n"
    "counter = Path(sys.argv[2])\n"
    "with store.lock():\n"
    "    n = int(counter.read_text() or '0')\n"
    "    time.sleep(0.25)\n"
    "    counter.write_text(str(n + 1))\n"
)


def test_round_trip(tmp_path: Path) -> None:
    """AC-2: save then load returns the same payload; absent store loads None."""
    store = TokenStore(tmp_path / "tokens.json")
    assert store.load() is None

    payload = {"access_token": "***", "refresh_token": "***", "expires_at": 123.0}
    store.save(payload)
    assert store.load() == payload


def test_save_is_atomic_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-3: a failure mid-write leaves the previous file intact and no temp file."""
    store = TokenStore(tmp_path / "tokens.json")
    store.save({"access_token": "***"})
    before = (tmp_path / "tokens.json").read_text()

    def _boom(src: str, dst: str) -> None:
        raise OSError("simulated failure before rename")

    monkeypatch.setattr(atomic_write_module.os, "replace", _boom)
    with pytest.raises(OSError):
        store.save({"access_token": "***"})

    assert (tmp_path / "tokens.json").read_text() == before
    assert store.load() == {"access_token": "***"}
    assert [p for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


def test_save_goes_through_the_shared_atomic_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: the store reuses write_json_atomically with fsync+private, not a
    second, weaker atomic writer."""
    calls: list[dict[str, Any]] = []
    real = atomic_write_module.write_json_atomically

    def _spy(path: Path, data: dict[str, Any], **kwargs: Any) -> None:
        calls.append(kwargs)
        real(path, data, **kwargs)

    monkeypatch.setattr(token_store_module, "write_json_atomically", _spy)
    store = TokenStore(tmp_path / "tokens.json")
    store.save({"access_token": "***"})

    assert len(calls) == 1
    assert calls[0]["fsync"] is True
    assert calls[0]["private"] is True


def test_save_retries_replace_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: a transient PermissionError on Windows is retried, not surfaced.

    The bespoke writer this replaced used a bare ``os.replace`` with no
    retry, so a token refresh could fail intermittently on Windows when an
    antivirus scanner briefly held the target open.
    """
    monkeypatch.setattr(atomic_write_module, "_is_windows_platform", lambda: True)
    monkeypatch.setattr(atomic_write_module, "_WINDOWS_REPLACE_RETRY_DELAY", 0.0)

    real_replace = os.replace
    attempts = {"n": 0}

    def _flaky(src: str, dst: str) -> None:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise PermissionError("simulated antivirus hold")
        real_replace(src, dst)

    monkeypatch.setattr(atomic_write_module.os, "replace", _flaky)
    store = TokenStore(tmp_path / "tokens.json")
    store.save({"access_token": "***"})

    assert attempts["n"] == 3
    assert store.load() == {"access_token": "***"}


def test_saved_file_is_owner_only(tmp_path: Path) -> None:
    """AC-5: the stored file is mode 0600."""
    if os.name == "nt":  # pragma: no cover - exercised on POSIX CI only
        pytest.skip("POSIX permission bits are not meaningful on Windows")
    store = TokenStore(tmp_path / "tokens.json")
    store.save({"access_token": "***"})
    mode = stat.S_IMODE(os.stat(store.path).st_mode)
    assert mode == 0o600


def test_concurrent_writers_do_not_corrupt(tmp_path: Path) -> None:
    """AC-4: many concurrent writers finish with a valid, uncorrupted file."""
    store = TokenStore(tmp_path / "tokens.json")
    payloads = [{"access_token": f"token-{i}"} for i in range(24)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(store.save, payloads))

    data = store.load()
    assert data in payloads
    assert json.loads((tmp_path / "tokens.json").read_text()) == data


def test_lock_serializes_across_processes(tmp_path: Path) -> None:
    """FR-10: the lock is cross-process, so concurrent writers cannot lose updates."""
    store = TokenStore(tmp_path / "tokens.json")
    counter = tmp_path / "counter.txt"
    counter.write_text("0")

    repo_root = Path(__file__).resolve().parents[2]
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", _LOCK_WORKER, str(store.path), str(counter)],
            cwd=repo_root,
        )
        for _ in range(3)
    ]
    for worker in workers:
        assert worker.wait(timeout=60) == 0

    assert counter.read_text() == "3"


def test_has_credential_reflects_stored_access_token(tmp_path: Path) -> None:
    """B3: the synchronous availability check never touches the network."""
    store = TokenStore(tmp_path / "tokens.json")
    assert store.has_credential() is False

    store.save({"refresh_token": "***"})
    assert store.has_credential() is False

    store.save({"access_token": "***", "expires_at": time.time() - 10})
    assert store.has_credential() is True


# A worker that grabs the cross-process lock and holds it for a while, so the
# parent can exercise the contention paths against a real second process.
_HOLD_LOCK_WORKER = """
import sys, time
from pathlib import Path
from chunkhound.auth.token_store import TokenStore

store = TokenStore(sys.argv[1])
ctx = store.lock()
ctx.__enter__()
try:
    Path(sys.argv[2]).write_text("locked")
    time.sleep(1.0)
finally:
    ctx.__exit__(None, None, None)
"""


def _hold_lock(path: Path, ready: Path) -> subprocess.Popen:
    repo_root = Path(__file__).resolve().parents[2]
    return subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK_WORKER, str(path), str(ready)],
        cwd=repo_root,
    )


def _await_ready(ready: Path) -> None:
    deadline = time.time() + 20
    while not ready.exists():
        assert time.time() < deadline, "holder never took the lock"
        time.sleep(0.01)


def test_lock_timeout_raises_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-10: an over-held lock surfaces as TokenStoreTimeoutError."""
    monkeypatch.setattr(token_store_module, "_LOCK_TIMEOUT_SECONDS", 0.2)
    store = TokenStore(tmp_path / "tokens.json")
    ready = tmp_path / "locked"
    holder = _hold_lock(store.path, ready)
    try:
        _await_ready(ready)
        with pytest.raises(TokenStoreTimeoutError) as excinfo:
            store.save({"access_token": "***"})
        assert str(store.path) in str(excinfo.value)
        assert excinfo.value.timeout == 0.2
    finally:
        holder.wait(timeout=30)


def test_async_lock_serializes_with_a_sync_holder(tmp_path: Path) -> None:
    """FR-10: async callers wait for the cross-process lock without stalling."""
    store = TokenStore(tmp_path / "tokens.json")
    ready = tmp_path / "locked"
    holder = _hold_lock(store.path, ready)

    async def _write_under_async_lock() -> None:
        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        beat = asyncio.create_task(ticker())
        try:
            async with store.async_lock():
                store.save_unlocked({"access_token": "***"})
        finally:
            beat.cancel()
        assert ticks >= 5, f"event loop stalled waiting for the lock ({ticks})"

    try:
        _await_ready(ready)
        asyncio.run(_write_under_async_lock())
    finally:
        holder.wait(timeout=30)

    assert store.load() == {"access_token": "***"}


def test_save_unlocked_does_not_lock(tmp_path: Path) -> None:
    """The provider writes under its own lock, so save_unlocked must not re-take it."""
    store = TokenStore(tmp_path / "tokens.json")
    with store.lock():
        store.save_unlocked({"access_token": "***"})
    assert store.load() == {"access_token": "***"}


def test_loaded_record_hides_token_values(tmp_path: Path) -> None:
    """FR-22: repr/str of a loaded record never prints a token value."""
    store = TokenStore(tmp_path / "tokens.json")
    store.save(
        {
            "access_token": "at-secret-value",
            "refresh_token": "rt-secret-value",
            "expires_at": 123.0,
        }
    )
    loaded = store.load()
    assert loaded is not None
    assert isinstance(loaded, TokenRecord)
    for rendered in (repr(loaded), str(loaded)):
        assert "at-secret-value" not in rendered
        assert "rt-secret-value" not in rendered
        assert "access_token" in rendered
    # It still behaves like a plain mapping for callers and for JSON output.
    assert loaded["access_token"] == "at-secret-value"
    assert dict(loaded) == store.load()
