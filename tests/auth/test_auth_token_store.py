"""Contract tests for the auth token store (spec FR-7 to FR-12, FR-2).

The store persists OAuth tokens for interactive providers. These tests pin the
external guarantees the rest of the auth stack relies on: a round-tripping JSON
file the owner alone can read, atomic writes that never destroy a good file,
and a cross-process lock.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import chunkhound.auth.token_store as token_store_module
from chunkhound.auth import TokenStore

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

    monkeypatch.setattr(token_store_module.os, "replace", _boom)
    with pytest.raises(OSError):
        store.save({"access_token": "***"})

    assert (tmp_path / "tokens.json").read_text() == before
    assert store.load() == {"access_token": "***"}
    assert [p for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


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
