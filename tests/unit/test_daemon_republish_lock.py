"""A serving daemon must stay discoverable if its lock file vanishes.

The lock is the only way a proxy finds a daemon (it carries the auth token).
A daemon that kept serving after its lock and registry entry disappeared made
every new proxy start a second daemon, which then crashed on the held DB.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from chunkhound.core.config.config import Config
from chunkhound.daemon import server as daemon_server
from chunkhound.daemon.discovery import DaemonDiscovery
from chunkhound.daemon.server import ChunkHoundDaemon
from tests.utils.daemon import mock_daemon_startup


@asynccontextmanager
async def serving_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[DaemonDiscovery, Callable[[], Awaitable[None]]]]:
    monkeypatch.setenv("CHUNKHOUND_DAEMON_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("CHUNKHOUND_DAEMON_REGISTRY_DIR", str(tmp_path / "registry"))
    monkeypatch.setattr(daemon_server, "_PUBLICATION_CHECK_INTERVAL", 0.01)

    project_dir = tmp_path / "project"
    db_path = project_dir / ".chunkhound" / "test.db"
    db_path.parent.mkdir(parents=True)
    config = Config(
        target_dir=project_dir,
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={},
    )
    socket_path = (
        "tcp:127.0.0.1:0"
        if sys.platform == "win32"
        else DaemonDiscovery(project_dir).get_ipc_address()
    )
    daemon = ChunkHoundDaemon(
        config,
        args=MagicMock(path=project_dir),
        socket_path=socket_path,
        project_dir=project_dir,
    )

    mock_daemon_startup(daemon)

    # Synchronize with complete watcher iterations, including no-op checks.
    checked = asyncio.Event()
    check = daemon._republish_if_missing

    def observe_check() -> None:
        try:
            check()
        finally:
            checked.set()

    async def next_check() -> None:
        checked.clear()
        await asyncio.wait_for(checked.wait(), timeout=5)

    monkeypatch.setattr(daemon, "_republish_if_missing", observe_check)
    run_task = asyncio.create_task(daemon.run())
    try:
        await next_check()
        yield daemon._discovery, next_check
    finally:
        daemon._shutdown_event.set()
        await asyncio.wait_for(run_task, timeout=15)


@pytest.mark.asyncio
async def test_serving_daemon_republishes_deleted_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with serving_daemon(tmp_path, monkeypatch) as (discovery, next_check):
        lock_path = discovery.get_lock_path()
        registry_path = discovery.get_registry_entry_path()
        original = discovery.read_lock()
        assert original is not None and original["auth_token"]

        def assert_published() -> None:
            lock = discovery.read_lock()
            assert lock is not None
            assert lock["pid"] == os.getpid()
            assert lock["socket_path"] == original["socket_path"]
            assert lock["auth_token"] == original["auth_token"]
            entry = json.loads(registry_path.read_text())
            assert entry["pid"] == os.getpid()
            assert entry["socket_path"] == original["socket_path"]
            assert entry["lock_path"] == str(lock_path)
            assert "auth_token" not in entry

        lock_path.unlink()
        registry_path.unlink()
        await next_check()
        assert_published()

        stale_pid = os.getpid() + 1
        monkeypatch.setattr(daemon_server, "pid_alive", lambda pid: pid != stale_pid)
        discovery.write_lock(stale_pid, "stale")
        registry_path.write_text("{")
        await next_check()
        assert_published()

        discovery.write_registry_entry(os.getppid(), original["socket_path"])
        await next_check()
        assert_published()

    assert not lock_path.exists()
    assert not registry_path.exists()


@pytest.mark.asyncio
async def test_running_owner_keeps_both_files_through_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async with serving_daemon(tmp_path, monkeypatch) as (discovery, next_check):
        lock_path = discovery.get_lock_path()
        registry_path = discovery.get_registry_entry_path()
        discovery.write_lock(os.getppid(), "other", auth_token="other")
        discovery.write_registry_entry(os.getppid(), "other")
        lock = lock_path.read_bytes()
        entry = registry_path.read_bytes()
        await next_check()
        await next_check()
        assert lock_path.read_bytes() == lock
        assert registry_path.read_bytes() == entry
        assert capsys.readouterr().err.count("another live daemon") == 1

    assert lock_path.read_bytes() == lock
    assert registry_path.read_bytes() == entry


@pytest.mark.asyncio
async def test_registry_respects_another_runtime_with_a_matching_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with serving_daemon(tmp_path, monkeypatch) as (discovery, next_check):
        registry_path = discovery.get_registry_entry_path()
        with monkeypatch.context() as other:
            other.setenv("CHUNKHOUND_DAEMON_RUNTIME_DIR", str(tmp_path / "other"))
            discovery.write_lock(os.getppid(), "other", auth_token="other")
            discovery.write_registry_entry(os.getppid(), "other")
        entry = registry_path.read_bytes()
        await next_check()
        assert registry_path.read_bytes() == entry

    assert registry_path.read_bytes() == entry


@pytest.mark.asyncio
async def test_failed_publication_retries_and_warns_again_after_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async with serving_daemon(tmp_path, monkeypatch) as (discovery, next_check):
        registry_path = discovery.get_registry_entry_path()
        replace = Path.replace
        attempts = 0

        def fail_registry_write(source: Path, target: Path) -> Path:
            nonlocal attempts
            if target == registry_path:
                attempts += 1
                raise OSError("registry unavailable")
            return replace(source, target)

        for _ in range(2):
            attempts = 0
            registry_path.write_text("{")
            with monkeypatch.context() as failed:
                failed.setattr(Path, "replace", fail_registry_write)
                await next_check()
                await next_check()
                assert attempts >= 2
                assert registry_path.read_text() == "{"
                assert capsys.readouterr().err.count("WARNING: daemon registry") == 1
            await next_check()
            assert json.loads(registry_path.read_text())["pid"] == os.getpid()
            capsys.readouterr()
