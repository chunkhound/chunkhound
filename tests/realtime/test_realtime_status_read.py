"""A status read reports the realtime state as of now.

The realtime service publishes its snapshot only when it records something.
Between publishes the event queue can drain and time can pass, so a status read
that served the published snapshot would show a drained queue as `busy` until
the next filesystem event, and could never show a stall past the threshold.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from chunkhound.core.config.config import Config
from chunkhound.daemon import ipc
from chunkhound.daemon.server import ChunkHoundDaemon
from chunkhound.database_factory import create_services
from chunkhound.mcp_server.base import MCPServerBase
from chunkhound.mcp_server.status import derive_daemon_status
from chunkhound.mcp_server.tools import execute_tool
from chunkhound.providers.database.serial_database_provider import (
    SerialDatabaseProvider,
)
from chunkhound.services.realtime.service import RealtimeIndexingService
from chunkhound.utils import rust_ignore_matcher


class _Server(MCPServerBase):
    def _register_tools(self) -> None:
        pass

    async def run(self) -> None:
        pass


async def _started() -> None:
    pass


@pytest.fixture
async def server_and_service(
    tmp_path: Path,
) -> AsyncIterator[tuple[_Server, RealtimeIndexingService, Path]]:
    root = tmp_path / "repo"
    root.mkdir()
    db_path = tmp_path / "db.duckdb"
    config = Config(
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={"realtime_backend": "watchdog"},
        target_dir=root,
    )
    server = _Server(config)
    services = create_services(db_path, config)
    services.provider.connect()
    service = RealtimeIndexingService(
        services, config, status_callback=server._update_realtime_status
    )
    # A service whose start completed with monitoring up, as after query_ready.
    service._service_state = "running"
    service._effective_backend = "watchdog"
    service.monitoring_ready.set()
    server.realtime_indexing = service
    server._realtime_start_task = asyncio.create_task(_started())
    await server._realtime_start_task
    try:
        yield server, service, root
    finally:
        await service.stop()
        services.provider.disconnect()


def _realtime(server: _Server) -> dict:
    """What the daemon_status tool is given, as both tool dispatchers pass it."""
    return server._scan_progress_for_tool("daemon_status")["realtime"]


class _FakeRustConsumer:
    """A stand-in native consumer with a mutable status snapshot."""

    def __init__(self, pending: int) -> None:
        self.snapshot: dict = {
            "state": "collecting" if pending else "idle",
            "started": True,
            "stopped": False,
            "pending": pending,
            "pending_changes": pending,
            "pending_deletes": 0,
            "pending_folders": 0,
            "in_flight": 0,
            "failed": 0,
            "failed_paths": [],
            "suppressed_duplicates": 0,
            "retries": 0,
            "batches_run": 0,
            "last_batch_size": 0,
            "last_batch_duration_seconds": None,
            "last_batch_outcome": None,
            "oldest_pending_age_seconds": 1.0 if pending else None,
            "event_buffer_len": pending,
            "accepted_events": pending,
            "dropped_events": 0,
            "last_error": None,
            "overflow": {"state": "idle", "burst_count": 0},
        }

    def status(self) -> dict:
        return dict(self.snapshot)

    def stop(self) -> bool:
        return True


@pytest.mark.asyncio
async def test_status_read_reflects_state_since_the_last_publish(
    server_and_service: tuple[_Server, RealtimeIndexingService, Path],
) -> None:
    server, service, root = server_and_service
    path = root / "module.py"
    # A change is pending in the Rust consumer and published; then nothing
    # processes it.
    service.rust_consumer = _FakeRustConsumer(pending=1)
    service._handle_queue_result("modified", path, True, None)
    assert server._scan_progress["realtime"]["live_indexing_state"] == "busy"

    # Time passes past the stall threshold with no publish.
    stale = datetime.now(UTC) - timedelta(seconds=service._STALL_THRESHOLD_SECONDS + 30)
    service._last_accepted_event_at = stale.replace(microsecond=0).isoformat()
    realtime = _realtime(server)
    assert realtime["live_indexing_state"] == "stalled"
    assert realtime["event_queue"]["size"] == 1

    # The consumer's backlog drains with no publish.
    service.rust_consumer = _FakeRustConsumer(pending=0)  # type: ignore[assignment]
    realtime = _realtime(server)
    assert realtime["live_indexing_state"] == "idle"
    assert realtime["event_queue"]["size"] == 0


@pytest.mark.asyncio
async def test_status_read_keeps_a_recorded_realtime_failure(
    server_and_service: tuple[_Server, RealtimeIndexingService, Path],
) -> None:
    server, _service, _root = server_and_service
    server._record_realtime_failure("watcher lost")

    realtime = _realtime(server)
    assert realtime["service_state"] == "degraded"
    assert realtime["last_error"] == "watcher lost"


def _scan_progress_after(
    server: _Server, monkeypatch: pytest.MonkeyPatch, seconds: float
) -> dict:
    """Read the daemon_status scan progress as if ``seconds`` had passed."""
    real = time.monotonic
    with monkeypatch.context() as patch:
        patch.setattr(time, "monotonic", lambda: real() + seconds)
        return server._scan_progress_for_tool("daemon_status")


@pytest.mark.asyncio
async def test_hung_rust_hold_reads_stalled(
    server_and_service: tuple[_Server, RealtimeIndexingService, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Rust run holding the database without progress reads stalled.

    The initial scan's hold leaves the backlog empty, which read idle.
    """
    server, service, _root = server_and_service
    provider = service.services.provider
    assert isinstance(provider, SerialDatabaseProvider)
    provider.set_rust_pipeline_in_progress(True)
    try:
        provider.note_rust_pipeline_progress("write-data")
        progress = _scan_progress_after(server, monkeypatch, 601)
        realtime = progress["realtime"]
        assert realtime["live_indexing_state"] == "stalled"
        assert "holding the database" in realtime["live_indexing_hint"]
        assert "last phase: write-data" in realtime["live_indexing_hint"]
        assert derive_daemon_status(progress)["status"] == "degraded"

        progress = _scan_progress_after(server, monkeypatch, 590)
        assert progress["realtime"]["live_indexing_state"] == "idle"

        # A single native step reports nothing until it ends.
        provider.note_rust_pipeline_progress("write-compact")
        progress = _scan_progress_after(server, monkeypatch, 700)
        assert progress["realtime"]["live_indexing_state"] == "idle"
    finally:
        provider.set_rust_pipeline_in_progress(False)


@pytest.mark.asyncio
async def test_late_main_report_keeps_the_store_step_ceiling(
    server_and_service: tuple[_Server, RealtimeIndexingService, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parse report after the store starts an index build keeps its ceiling.

    After a disk-limit trip the store thread starts building indexes while the
    parse and embed threads can still report their in-flight batch.
    """
    server, service, _root = server_and_service
    provider = service.services.provider
    assert isinstance(provider, SerialDatabaseProvider)
    provider.set_rust_pipeline_in_progress(True)
    try:
        provider.note_rust_pipeline_progress("write-index")
        provider.note_rust_pipeline_progress("parse")
        progress = _scan_progress_after(server, monkeypatch, 700)
        assert progress["realtime"]["live_indexing_state"] == "idle"
    finally:
        provider.set_rust_pipeline_in_progress(False)


@pytest.mark.asyncio
async def test_hold_before_the_store_reports_uses_the_long_ceiling(
    server_and_service: tuple[_Server, RealtimeIndexingService, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hold whose store thread has not reported gets the single-step ceiling.

    The store thread opens the database first, which can rebuild missing
    vector indexes without reporting.
    """
    server, service, _root = server_and_service
    provider = service.services.provider
    assert isinstance(provider, SerialDatabaseProvider)
    provider.set_rust_pipeline_in_progress(True)
    try:
        provider.note_rust_pipeline_progress("parse")
        provider.note_rust_pipeline_progress("embed")
        progress = _scan_progress_after(server, monkeypatch, 700)
        assert progress["realtime"]["live_indexing_state"] == "idle"

        progress = _scan_progress_after(server, monkeypatch, 1321)
        realtime = progress["realtime"]
        assert realtime["live_indexing_state"] == "stalled"
        assert "last phase: embed" in realtime["live_indexing_hint"]
    finally:
        provider.set_rust_pipeline_in_progress(False)


@pytest.mark.asyncio
async def test_daemon_serves_search_with_a_native_too_old_for_realtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older chunkhound-native turns off realtime only, even with Watchman."""

    class OldNativeIgnoreMatcher:
        def __init__(self, *_args: object) -> None: ...

        def matches(self, _path: str, _is_dir: bool) -> bool:
            return False

        def should_index(self, _path: str) -> bool:
            return True

    monkeypatch.setattr(
        rust_ignore_matcher, "_NativeIgnoreMatcher", OldNativeIgnoreMatcher
    )
    root = tmp_path / "repo"
    root.mkdir()
    (root / "module.py").write_text("def calculate_tax(income):\n    return income\n")
    config = Config(
        database={"path": str(tmp_path / "db.duckdb"), "provider": "duckdb"},
        indexing={"realtime_backend": "watchman"},
        target_dir=root,
    )
    daemon = ChunkHoundDaemon(
        config,
        args=SimpleNamespace(path=str(root)),
        socket_path=str(tmp_path / "daemon.sock"),
        project_dir=root,
    )
    discovery = MagicMock()
    discovery.read_lock.return_value = {"pid": os.getpid()}
    discovery.lock_owner_pid.return_value = os.getpid()
    monkeypatch.setattr(daemon, "_discovery", discovery)
    monkeypatch.setattr(
        ipc,
        "create_server",
        AsyncMock(return_value=(MagicMock(spec=asyncio.Server), "daemon.sock")),
    )

    async def call(tool: str, arguments: dict) -> dict | str:
        return await execute_tool(
            tool,
            daemon.services,
            daemon.embedding_manager,
            arguments,
            scan_progress=daemon._scan_progress_for_tool(tool),
            config=config,
        )

    run = asyncio.create_task(daemon.run())
    try:
        deadline = time.monotonic() + 60
        while daemon._scan_progress["query_ready_at"] is None and not run.done():
            assert time.monotonic() < deadline, daemon._scan_progress
            await asyncio.sleep(0.05)
        if run.done():
            await run
        assert not run.done()

        found = await call("search", {"type": "regex", "query": "calculate_tax"})
        assert "def calculate_tax(income):" in found

        status = await call("daemon_status", {})
        assert isinstance(status, dict)
        assert status["status"] == "degraded"
        assert status["query_ready"] is True
        realtime = status["scan_progress"]["realtime"]
        assert realtime["service_state"] == "degraded"
        assert realtime["monitoring_ready"] is False
        with pytest.raises(rust_ignore_matcher.RealtimeNativeError) as guard:
            rust_ignore_matcher.require_realtime_native()
        assert realtime["last_error"] == str(guard.value)
        for expected in (version("chunkhound-native"), "realtime_target", "walk_files"):
            assert expected in realtime["last_error"]
    finally:
        daemon._shutdown_event.set()
        await asyncio.wait({run})
