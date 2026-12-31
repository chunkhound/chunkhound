"""Focused tests for the opt-in Rust realtime consumer (Milestone 2).

Covers the config flag, the native `chunkhound_native.RustRealtimeConsumer`
surface, and the producer hookup in `SimpleEventHandler` — without standing up a
real daemon or running a real indexing batch.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest

# Native-module import policy: both the unit and integration Rust-consumer test
# modules require the compiled extension. Skip the whole module at collection
# time before any project import can pull in the native module, so the skip
# fires when the extension is absent. A CI run with the native build present
# always executes these tests.
pytest.importorskip("chunkhound_native")


def _native():
    """Return the live ``chunkhound_native`` module from sys.modules.

    Other test modules reload and re-import ``chunkhound_native`` (the DuckDB
    load-diagnostics tests), which replaces the module object. Resolving it
    per call keeps monkeypatches on the same module the code under test
    imports at call time.
    """
    return sys.modules["chunkhound_native"]


from chunkhound.core.config.indexing_config import IndexingConfig  # noqa: E402
from chunkhound.services.realtime.events import (  # noqa: E402
    SimpleEventHandler,
)
from chunkhound.services.realtime.pipeline import (  # noqa: E402
    RealtimePipelineMixin,
)


def _install_capturing_native(monkeypatch) -> dict[str, Any]:
    """Install a fake native consumer that captures the wrapper's callbacks.

    The native extension calls the Python runner and folder-discovery
    callbacks it was constructed with. Capturing them at that boundary lets
    tests drive the public wrapper wiring instead of private methods.
    """
    captured: dict[str, Any] = {}

    class _CapturingNativeConsumer:
        def __init__(self, runner, **kwargs):
            captured["runner"] = runner
            captured["folder_discovery"] = kwargs.get("folder_discovery")
            captured["resync_callback"] = kwargs.get("resync_callback")
            self._started = False
            self._stopped = False

        def start(self) -> None:
            self._started = True

        def stop(self) -> None:
            self._stopped = True

        def submit_event(self, event_type: str, path: str):
            return (True, None)

        def status(self) -> dict[str, Any]:
            return {
                "state": "collecting",
                "started": self._started,
                "stopped": self._stopped,
                "pending": 0,
                "in_flight": 0,
            }

        def complete_overflow_burst(self, success: bool) -> None:
            return None

    monkeypatch.setattr(_native(), "RustRealtimeConsumer", _CapturingNativeConsumer)
    return captured


# ── config flag ─────────────────────────────────────────────────────


def test_indexing_config_defaults_realtime_consumer_to_rust():
    # Milestone 4a: Rust is the default; "python" remains selectable as the
    # rollback path until Milestone 4b.
    assert IndexingConfig().realtime_consumer == "rust"
    assert IndexingConfig(realtime_consumer="python").realtime_consumer == "python"


def test_indexing_config_loads_realtime_consumer_from_env(monkeypatch):
    monkeypatch.setenv("CHUNKHOUND_INDEXING__REALTIME_CONSUMER", "rust")
    config = IndexingConfig.load_from_env()
    assert config["realtime_consumer"] == "rust"


def test_indexing_config_rejects_unknown_realtime_consumer():
    with pytest.raises(Exception):
        IndexingConfig(realtime_consumer="java")  # type: ignore[arg-type]


def test_cli_flag_and_override_for_realtime_consumer():
    import argparse

    parser = argparse.ArgumentParser()
    IndexingConfig.add_cli_arguments(parser)
    args = parser.parse_args(["--realtime-consumer", "rust"])
    assert args.realtime_consumer == "rust"
    assert IndexingConfig.extract_cli_overrides(args)["realtime_consumer"] == "rust"


# ── native consumer surface ─────────────────────────────────────────


def test_native_consumer_submit_event_and_status():
    runs: list[dict] = []

    def runner(batch):  # pragma: no cover - never runs without a flush
        runs.append(batch)
        return "done"

    consumer = _native().RustRealtimeConsumer(runner, max_files=100, max_wait_seconds=10.0)
    accepted, reason = consumer.submit_event("modified", "/tmp/does-not-matter.rs")
    assert accepted is True
    assert reason is None

    status = consumer.status()
    # The compact snapshot exposes the counters daemon_status needs.
    for key in (
        "pending",
        "in_flight",
        "retries",
        "failed",
        "event_buffer_len",
        "accepted_events",
        "dropped_events",
        "overflow_bursts",
        "batches_run",
        "started",
        "stopped",
    ):
        assert key in status
    assert status["event_buffer_len"] == 1


def test_native_consumer_ignores_unknown_event_type():
    consumer = _native().RustRealtimeConsumer(lambda batch: "done")
    accepted, reason = consumer.submit_event("moved", "/tmp/x.rs")
    # Unknown producer event types are accepted no-ops.
    assert accepted is True
    assert consumer.status()["event_buffer_len"] == 0


def test_native_consumer_start_stop_roundtrip():
    consumer = _native().RustRealtimeConsumer(lambda batch: "done", poll_interval_seconds=0.01)
    consumer.start()
    try:
        assert consumer.status()["started"] is True
    finally:
        consumer.stop()
    assert consumer.status()["stopped"] is True


# ── overflow resync dispatch and retry behavior ─────────────────────


def test_native_consumer_overflow_dispatches_resync_and_completes_burst():
    requests: list[dict] = []
    consumer = _native().RustRealtimeConsumer(
        lambda batch: "done",
        resync_callback=requests.append,
        event_buffer_capacity=2,
    )
    assert consumer.submit_event("modified", "/tmp/a.py")[0] is True
    assert consumer.submit_event("modified", "/tmp/b.py")[0] is True
    assert consumer.submit_event("modified", "/tmp/c.py") == (False, "queue_full")
    assert consumer.submit_event("modified", "/tmp/d.py") == (False, "queue_full")

    assert consumer.run_pending() is False
    assert requests == [
        {
            "reason": "event_queue_overflow",
            "dropped_events": 1,
            "overflow_burst": 1,
            "sample_event": "modified",
            "sample_path": "/tmp/c.py",
        }
    ]
    status = consumer.status()
    assert status["overflow"]["state"] == "reconciling"
    assert status["overflow"]["burst_count"] == 1
    assert status["overflow"]["current_burst_dropped"] == 2
    assert status["dropped_events"] == 2

    consumer.complete_overflow_burst(True)
    status = consumer.status()
    assert status["overflow"]["state"] == "idle"
    assert status["overflow"]["last_burst_dropped"] == 2
    assert status["overflow"]["last_cleared_at"] is not None


def test_native_consumer_take_resync_requests_drains_without_callback():
    consumer = _native().RustRealtimeConsumer(
        lambda batch: "done", event_buffer_capacity=1
    )
    assert consumer.submit_event("modified", "/tmp/a.py")[0] is True
    assert consumer.submit_event("modified", "/tmp/b.py") == (False, "queue_full")

    drained = consumer.take_resync_requests()
    assert len(drained) == 1
    assert drained[0]["reason"] == "event_queue_overflow"
    assert drained[0]["sample_path"] == "/tmp/b.py"
    assert consumer.take_resync_requests() == []


def test_native_consumer_runner_exception_is_retained_in_last_error():

    def runner(batch):
        raise RuntimeError("runner exploded")

    consumer = _native().RustRealtimeConsumer(
        runner, max_files=1, max_wait_seconds=0.0
    )
    accepted, _reason = consumer.submit_event("deleted", "/tmp/gone.py")
    assert accepted is True
    assert consumer.run_pending() is True
    status = consumer.status()
    assert status["last_batch_outcome"] == "failed"
    assert "runner exploded" in (status["last_error"] or "")


def test_native_consumer_unknown_runner_outcome_maps_to_failed():
    """PR #831 review issue 2: an unrecognized runner result is a failure, not
    a silently dropped batch reported as done."""
    consumer = _native().RustRealtimeConsumer(
        lambda batch: "ok", max_files=1, max_wait_seconds=0.0
    )
    accepted, _reason = consumer.submit_event("deleted", "/tmp/unknown.py")
    assert accepted is True
    assert consumer.run_pending() is True
    status = consumer.status()
    assert status["last_batch_outcome"] == "failed"
    assert "ok" in (status["last_error"] or "")


def test_native_consumer_failed_resync_callback_marks_overflow_failed():
    """PR #831 review issue 4: a resync callback failure completes the overflow
    burst as failed instead of leaving it reconciling forever."""
    calls: list[dict] = []

    def failing_resync_callback(request: dict) -> None:
        calls.append(request)
        raise RuntimeError("resync callback exploded")

    consumer = _native().RustRealtimeConsumer(
        lambda batch: "done",
        resync_callback=failing_resync_callback,
        event_buffer_capacity=2,
    )
    assert consumer.submit_event("modified", "/tmp/a.py")[0] is True
    assert consumer.submit_event("modified", "/tmp/b.py")[0] is True
    assert consumer.submit_event("modified", "/tmp/c.py") == (False, "queue_full")
    assert consumer.submit_event("modified", "/tmp/d.py") == (False, "queue_full")

    assert consumer.run_pending() is False
    assert len(calls) == 1
    assert calls[0]["reason"] == "event_queue_overflow"
    status = consumer.status()
    assert status["overflow"]["state"] == "failed"
    assert status["overflow"]["last_burst_dropped"] == 2


@pytest.mark.asyncio
async def test_rust_resync_requests_coalesce_and_retry_through_dispatcher(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime.service import RealtimeIndexingService

    class _Provider:
        def rust_pipeline_store_phase(self):
            return None

        def rust_pipeline_progress(self):
            return None

        def is_rust_pipeline_in_progress(self):
            return False

        def is_compaction_in_progress(self):
            return False

    class _OverflowRustConsumer:
        def __init__(self) -> None:
            self.completions: list[bool] = []
            self.state = "reconciling"
            self.dropped = 2
            self.last_burst_dropped = 0

        def status(self) -> dict:
            return {
                "state": "running",
                "started": True,
                "stopped": False,
                "pending": 0,
                "in_flight": 0,
                "overflow": {
                    "state": self.state,
                    "burst_count": 1,
                    "current_burst_dropped": self.dropped,
                    "last_burst_dropped": self.last_burst_dropped,
                },
            }

        def complete_overflow_burst(self, success: bool) -> None:
            self.completions.append(bool(success))
            self.last_burst_dropped = self.dropped
            self.state = "idle" if success else "failed"
            if success:
                self.dropped = 0

    config = Config(
        target_dir=tmp_path,
        indexing={"realtime_backend": "watchdog", "realtime_consumer": "rust"},
    )
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=_Provider())), config
    )
    service._realtime_loop = asyncio.get_running_loop()
    service._service_state = "running"
    service._effective_backend = "watchdog"
    service.monitoring_ready.set()
    rust_consumer = _OverflowRustConsumer()
    service.rust_consumer = rust_consumer

    monkeypatch.setattr(service, "_RESYNC_DEBOUNCE_SECONDS", 0.05)
    monkeypatch.setattr(service, "_RESYNC_RETRY_DELAYS_SECONDS", (0.02, 0.03, 0.04))
    calls: list[tuple[str, dict | None]] = []

    async def resync_callback(reason, details):
        calls.append((reason, details))
        if len(calls) < 3:
            raise RuntimeError(f"scan failed {len(calls)}")

    service._resync_callback = resync_callback

    first_details = {
        "event_type": "modified",
        "file_path": "/tmp/a.py",
        "drop_reason": "queue_full",
        "overflow_burst": 1,
        "dropped_events": 1,
    }
    latest_details = {
        "event_type": "modified",
        "file_path": "/tmp/b.py",
        "drop_reason": "queue_full",
        "overflow_burst": 1,
        "dropped_events": 3,
    }
    service._schedule_rust_resync_request("event_queue_overflow", first_details)
    await asyncio.sleep(0.02)
    service._schedule_rust_resync_request("event_queue_overflow", latest_details)

    async def wait_for_completed():
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            health = service.health_snapshot()
            if health["resync"]["performed_count"] == 1:
                return health
            await asyncio.sleep(0.02)
        raise AssertionError("timed out waiting for the resync callback to succeed")

    health = await asyncio.wait_for(wait_for_completed(), timeout=5.0)
    # Trailing debounce coalesced both requests into the latest one; the first
    # two failed scans were retried on the 5/15/45-second (patched) delays.
    assert len(calls) == 3
    assert calls[0] == ("event_queue_overflow", latest_details)
    assert calls[1][0] == "event_queue_overflow"
    assert calls[2][0] == "event_queue_overflow"
    assert rust_consumer.completions == [False, False, True]
    assert health["resync"]["last_reason"] == "event_queue_overflow"
    assert health["resync"]["last_details"] == latest_details
    assert health["resync"]["last_error"] is None
    assert health["resync"]["request_count"] == 2
    assert health["resync"]["performed_count"] == 1
    assert health["resync"]["needs_resync"] is False
    assert health["event_queue"]["overflow"]["state"] == "idle"
    assert health["event_queue"]["overflow"]["last_burst_dropped"] == 2


# ── producer hookup ─────────────────────────────────────────────────


def test_event_handler_routes_kept_events_to_submit_callback():
    seen: list[tuple[str, Path]] = []

    def submit(event_type: str, path: Path):
        seen.append((event_type, path))
        return (True, None)

    handler = SimpleEventHandler(
        None,
        None,
        None,
        submit_callback=submit,
    )
    handler._queue_event("modified", Path("/tmp/a.rs"))

    assert seen == [("modified", Path("/tmp/a.rs"))]


def test_event_handler_falls_back_to_queue_without_submit_callback():
    queue: asyncio.Queue = asyncio.Queue(maxsize=10)
    loop = asyncio.new_event_loop()
    try:
        handler = SimpleEventHandler(queue, None, loop)
        handler._queue_event("modified", Path("/tmp/a.rs"))
        loop.run_until_complete(asyncio.sleep(0))
        assert queue.get_nowait() == ("modified", Path("/tmp/a.rs"))
    finally:
        loop.close()


# ── adapter folder reconciliation ───────────────────────────────────


class _FakeProvider:
    def __init__(self, db_paths: list[str]) -> None:
        self._db_paths = db_paths
        self.list_calls: list[str] = []

    @property
    def db_path(self) -> str:
        return "/tmp/fake.duckdb"

    def list_file_paths_under_directory(self, prefix: str) -> list[str]:
        self.list_calls.append(prefix)
        return [
            p
            for p in self._db_paths
            if p == prefix or p.startswith(f"{prefix}/")
        ]


class _FakeServices:
    def __init__(self, provider: Any) -> None:
        self.provider = provider


def test_adapter_folder_reconcile_reports_deletes(tmp_path, monkeypatch):
    from chunkhound.services.realtime.rust_consumer import RustRealtimeConsumer

    subdir = tmp_path / "sub"
    subdir.mkdir()
    keep = subdir / "keep.rs"
    keep.write_text("x")

    provider = _FakeProvider(["sub/keep.rs", "sub/gone.rs"])
    captured = _install_capturing_native(monkeypatch)
    consumer = RustRealtimeConsumer(
        services=_FakeServices(provider),
        config=None,
        project_root=tmp_path,
        folder_discovery=lambda d: [keep],
    )
    consumer.start()

    result = captured["folder_discovery"](str(subdir))
    assert result == {"files": [str(keep)], "deletes": ["sub/gone.rs"]}
    # The row still in the database but gone from disk is a delete; existing
    # database keys pass through reconciliation unchanged.


def test_adapter_folder_reconcile_skips_deletes_when_discovery_incomplete(
    tmp_path, monkeypatch
):
    from chunkhound.services.indexing_coordinator import DiscoveryResult
    from chunkhound.services.realtime.rust_consumer import RustRealtimeConsumer

    subdir = tmp_path / "sub"
    (subdir / "locked").mkdir(parents=True)
    visible = subdir / "visible.rs"
    visible.write_text("x")

    provider = _FakeProvider(["sub/visible.rs", "sub/locked/deep.rs"])
    captured = _install_capturing_native(monkeypatch)
    consumer = RustRealtimeConsumer(
        services=_FakeServices(provider),
        config=None,
        project_root=tmp_path,
        # Discovery tolerated a walk error: the visible subset is not a
        # complete listing, so the reconcile must not delete `sub/locked/deep.rs`.
        folder_discovery=lambda d: DiscoveryResult([visible], incomplete=True),
    )
    consumer.start()

    result = captured["folder_discovery"](str(subdir))
    assert result == {"files": [str(visible)], "deletes": []}
    assert provider.list_calls == []


def test_collect_supported_files_marks_suppressed_file_error_incomplete(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime.service import RealtimeIndexingService

    root = tmp_path / "root"
    locked = root / "locked"
    locked.mkdir(parents=True)
    keep = root / "keep.py"
    hidden = locked / "hidden.py"
    keep.write_text("x")
    hidden.write_text("y")

    config = Config(
        target_dir=root,
        indexing={"include": ["*.py"], "realtime_backend": "watchdog"},
    )
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=None)), config
    )
    original = SimpleEventHandler._should_index

    def failing_should_index(self, file_path):
        if file_path.name == "hidden.py":
            raise PermissionError("permission denied")
        return original(self, file_path)

    monkeypatch.setattr(
        SimpleEventHandler, "_should_index", failing_should_index
    )
    result = service._collect_supported_files(root)

    assert keep in result
    assert hidden not in result
    assert result.incomplete is True


def test_collect_supported_files_marks_stat_error_incomplete(tmp_path, monkeypatch):
    """A per-file metadata failure must mark discovery incomplete.

    ``Path.is_file()`` swallows OSError and returns False, so a stat failure
    would otherwise look like "not a file" and leave the scan looking complete.
    """
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime.service import RealtimeIndexingService

    root = tmp_path / "root"
    root.mkdir()
    keep = root / "keep.py"
    frozen = root / "frozen.py"
    keep.write_text("x")
    frozen.write_text("y")

    config = Config(
        target_dir=root,
        indexing={"include": ["*.py"], "realtime_backend": "watchdog"},
    )
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=None)), config
    )
    import os

    real_os_stat = os.stat

    def failing_os_stat(path, *args, **kwargs):
        if os.fspath(path) == str(frozen):
            raise PermissionError(f"permission denied: {path}")
        return real_os_stat(path, *args, **kwargs)

    # Simulate a metadata lookup failure below pathlib: ``Path.is_file()`` in
    # Python 3.14 routes through ``os.path.isfile`` which swallows OSError.
    monkeypatch.setattr(os, "stat", failing_os_stat)
    result = service._collect_supported_files(root)

    assert keep in result
    assert frozen not in result
    assert result.incomplete is True


def test_collect_supported_files_marks_walk_error_incomplete(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime.service import RealtimeIndexingService

    root = tmp_path / "root"
    locked = root / "locked"
    locked.mkdir(parents=True)
    keep = root / "keep.py"
    keep.write_text("x")
    (locked / "hidden.py").write_text("y")

    config = Config(
        target_dir=root,
        indexing={"include": ["*.py"], "realtime_backend": "watchdog"},
    )
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=None)), config
    )
    real_scandir = os.scandir

    def guarded_scandir(path):
        if Path(path).name == "locked":
            raise PermissionError("permission denied")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", guarded_scandir)
    result = service._collect_supported_files(root)

    assert keep in result
    assert result.incomplete is True


# ── Milestone 2 follow-up: every producer routes through Rust when opted in ──


class _StubWatchmanService:
    """The service surface ``RealtimeServiceContext.ingest_realtime_event`` uses.

    ``submit_producer_event`` returns the configured verdict — ``True``/``False``
    when the Rust consumer took the event, ``None`` when the flag is off.
    """

    def __init__(self, *, routed: bool | None) -> None:
        self.event_queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        self._routed = routed
        self.routed_calls: list[tuple[str, Path]] = []
        self.queue_results: list[tuple[str, Path, bool, str | None]] = []

    def _record_source_event(self, event_type: str, file_path: Path) -> None:
        return None

    def _should_admit_realtime_event(
        self, event_type: str, file_path: Path, *, should_index: bool
    ) -> bool:
        return True

    def _record_filtered_event(self, event_type: str, file_path: Path) -> None:
        return None

    def submit_producer_event(self, event_type: str, file_path: Path) -> bool | None:
        self.routed_calls.append((event_type, file_path))
        return self._routed

    def _handle_queue_result(
        self, event_type: str, file_path: Path, accepted: bool, reason: str | None
    ) -> None:
        self.queue_results.append((event_type, file_path, accepted, reason))


def _watchman_context(service: _StubWatchmanService):
    from chunkhound.services.realtime.context import RealtimeServiceContext

    return RealtimeServiceContext(
        service,
        sidecar_factory=cast(Any, None),
        session_factory=cast(Any, None),
        nested_mount_discoverer=cast(Any, None),
        junction_scope_discoverer=cast(Any, None),
        scope_plan_builder=cast(Any, None),
        subscription_name_builder=cast(Any, None),
        subscription_names_builder=cast(Any, None),
    )


def test_watchman_ingest_routes_to_rust_consumer_when_enabled():
    service = _StubWatchmanService(routed=True)
    context = _watchman_context(service)

    accepted = context.ingest_realtime_event(
        "modified", Path("/tmp/a.rs"), should_index=True
    )

    assert accepted is True
    assert service.routed_calls == [("modified", Path("/tmp/a.rs"))]
    # The Python event queue is bypassed when the Rust consumer takes it.
    assert service.event_queue.qsize() == 0


def test_watchman_ingest_keeps_python_queue_when_disabled():
    service = _StubWatchmanService(routed=None)
    context = _watchman_context(service)

    accepted = context.ingest_realtime_event(
        "modified", Path("/tmp/a.rs"), should_index=True
    )

    assert accepted is True
    assert service.event_queue.get_nowait() == ("modified", Path("/tmp/a.rs"))


class _StubPipeline(RealtimePipelineMixin):
    """A pipeline carrying only what ``_route_polling_event`` touches."""

    def __init__(self, *, routed: bool | None) -> None:
        self._routed = routed
        self.calls: list[tuple[str, Path]] = []

    def submit_producer_event(self, event_type: str, file_path: Path) -> bool | None:
        self.calls.append((event_type, file_path))
        return self._routed


def test_polling_event_routes_to_rust_consumer_when_enabled():
    stub = _StubPipeline(routed=True)
    assert stub._route_polling_event("created", Path("/tmp/a.rs")) is True
    assert stub.calls == [("created", Path("/tmp/a.rs"))]


def test_polling_event_keeps_python_path_when_disabled():
    stub = _StubPipeline(routed=None)
    assert stub._route_polling_event("created", Path("/tmp/a.rs")) is False


# ── Milestone 2 follow-up: cancellation, progress and status ────────


class _HandoverProvider:
    """Provider stub with the database-handover + progress surface."""

    def __init__(self) -> None:
        self.flag: bool | None = None
        self.phases: list[str] = []

    @property
    def db_path(self) -> str:
        return "/tmp/fake.duckdb"

    def set_rust_pipeline_in_progress(self, value: bool) -> None:
        self.flag = value

    def release_for_rust_pipeline(self) -> None:
        return None

    def connect(self) -> None:
        return None

    def delete_files_batch(self, keys: list[str]) -> None:
        return None

    def note_rust_pipeline_progress(self, phase: str) -> None:
        self.phases.append(phase)


def test_runner_forwards_token_and_maps_cancellation(monkeypatch, tmp_path):
    from chunkhound.services.realtime import rust_consumer as rc

    seen: dict[str, object] = {}

    def fake_run(files, **kwargs):
        seen["token"] = kwargs.get("cancellation_token")
        raise _native().PipelineCancelledError("stopped")

    monkeypatch.setattr(rc, "run_rust_pipeline_sync", fake_run)

    provider = _HandoverProvider()
    captured = _install_capturing_native(monkeypatch)
    consumer = rc.RustRealtimeConsumer(
        services=_FakeServices(provider), config=None, project_root=tmp_path
    )
    consumer.start()
    target = tmp_path / "a.rs"
    target.write_text("x")
    token = object()

    outcome = captured["runner"](
        {"files_to_change": [str(target)], "cancellation_token": token}
    )

    assert outcome == "cancelled"
    # The native single-use token reached the shared pipeline run core.
    assert seen["token"] is token
    # The database hold and the `releasing` state are cleared after the run.
    assert consumer.status()["state"] != "releasing"
    assert provider.flag is False


def test_runner_feeds_progress_phases_to_the_provider(monkeypatch, tmp_path):
    from chunkhound.services.realtime import rust_consumer as rc

    provider = _HandoverProvider()

    def fake_run(files, **kwargs):
        kwargs["progress_callback"]("parse", 1, 2)
        return {"skipped_paths": [], "errors": []}

    monkeypatch.setattr(rc, "run_rust_pipeline_sync", fake_run)

    captured = _install_capturing_native(monkeypatch)
    consumer = rc.RustRealtimeConsumer(
        services=_FakeServices(provider), config=None, project_root=tmp_path
    )
    consumer.start()
    target = tmp_path / "b.rs"
    target.write_text("x")

    assert captured["runner"]({"files_to_change": [str(target)]}) == "done"
    assert provider.phases == ["parse"]


def test_runner_returns_error_dict_on_pipeline_failure(monkeypatch, tmp_path):
    from chunkhound.services.realtime import rust_consumer as rc

    provider = _HandoverProvider()

    def fake_run(files, **kwargs):
        raise RuntimeError("pipeline exploded")

    monkeypatch.setattr(rc, "run_rust_pipeline_sync", fake_run)

    captured = _install_capturing_native(monkeypatch)
    consumer = rc.RustRealtimeConsumer(
        services=_FakeServices(provider), config=None, project_root=tmp_path
    )
    consumer.start()
    target = tmp_path / "failing.rs"
    target.write_text("x")

    result = captured["runner"]({"files_to_change": [str(target)]})

    assert result == {"outcome": "failed", "error": "pipeline exploded"}
    assert consumer.status()["state"] != "releasing"
    assert provider.flag is False


def test_consumer_status_passes_through_native_state_and_layers_releasing(
    monkeypatch, tmp_path
):
    import threading

    from chunkhound.services.realtime import rust_consumer as rc

    entered = threading.Event()
    release = threading.Event()

    def blocking_run(files, **kwargs):
        entered.set()
        assert release.wait(10.0), "test never released the batch"
        return {"skipped_paths": [], "errors": []}

    monkeypatch.setattr(rc, "run_rust_pipeline_sync", blocking_run)
    provider = _HandoverProvider()
    captured = _install_capturing_native(monkeypatch)
    consumer = rc.RustRealtimeConsumer(
        services=_FakeServices(provider), config=None, project_root=tmp_path
    )
    consumer.start()
    # The native derived state is surfaced verbatim.
    assert consumer.status()["state"] == "collecting"

    target = tmp_path / "held.rs"
    target.write_text("x")
    outcome: list[object] = []
    batch = threading.Thread(
        target=lambda: outcome.append(
            captured["runner"]({"files_to_change": [str(target)]})
        ),
        daemon=True,
    )
    batch.start()
    try:
        assert entered.wait(10.0), "batch never entered the pipeline run"
        assert consumer.status()["state"] == "releasing"
    finally:
        release.set()
    batch.join(10.0)
    assert outcome == ["done"]
    assert consumer.status()["state"] == "collecting"


def test_service_reports_rust_backlog_as_busy(tmp_path):
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime.service import RealtimeIndexingService

    class _Provider:
        def rust_pipeline_store_phase(self):
            return None

        def rust_pipeline_progress(self):
            return None

    class _Rust:
        def __init__(self, snapshot: dict) -> None:
            self._snapshot = snapshot

        def status(self) -> dict:
            return dict(self._snapshot)

    config = Config(target_dir=tmp_path, indexing={"realtime_backend": "watchdog"})
    service = RealtimeIndexingService(cast(Any, SimpleNamespace(provider=_Provider())), config)
    service._service_state = "running"
    service._effective_backend = "watchdog"
    service.monitoring_ready.set()
    service.rust_consumer = _Rust(
        {"state": "running", "started": True, "stopped": False, "pending": 0, "in_flight": 1}
    )

    # A Rust-only in-flight batch reads busy even with empty Python queues.
    state, _hint = service._derive_live_indexing_state({})
    assert state == "busy"

    # And an opted-in consumer never reads `uninitialized` while it is running.
    service._effective_backend = "uninitialized"
    service.monitoring_ready.clear()
    state, _hint = service._derive_live_indexing_state({})
    assert state == "busy"


def test_service_health_snapshot_reports_rust_full_status(tmp_path):
    """Milestone 4a full status model: with the Rust consumer running, the
    common backlog shapes describe its pending work (no `embed` operation,
    no Python-internal `event_pressure`), and a batch holding the database
    is reported as an expected window, not degradation."""
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.mcp_server.status import derive_daemon_status
    from chunkhound.services.realtime.service import RealtimeIndexingService

    class _Provider:
        def rust_pipeline_store_phase(self):
            return None

        def rust_pipeline_progress(self):
            return None

    class _Rust:
        def __init__(self, snapshot: dict) -> None:
            self._snapshot = snapshot

        def status(self) -> dict:
            return dict(self._snapshot)

    config = Config(target_dir=tmp_path, indexing={"realtime_backend": "watchdog"})
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=_Provider())), config
    )
    service._service_state = "running"
    service._effective_backend = "watchdog"
    service.monitoring_ready.set()
    service.rust_consumer = _Rust(
        {
            "state": "releasing",
            "started": True,
            "stopped": False,
            "pending": 3,
            "pending_changes": 2,
            "pending_deletes": 1,
            "pending_folders": 1,
            "in_flight": 2,
            "failed": 2,
            "failed_paths": ["/repo/a.py", "/repo/b.py"],
            "suppressed_duplicates": 4,
            "retries": 1,
            "batches_run": 7,
            "last_batch_size": 5,
            "last_batch_duration_seconds": 1.25,
            "last_batch_outcome": "done",
            "oldest_pending_age_seconds": 3.0,
            "event_buffer_len": 6,
            "accepted_events": 10,
            "dropped_events": 0,
            "last_error": None,
        }
    )

    health = service.health_snapshot()
    assert health["rust_consumer"]["state"] == "releasing"
    assert health["rust_consumer"]["batches_run"] == 7
    assert health["rust_consumer"]["last_batch_duration_seconds"] == 1.25
    assert health["queue_size"] == 3
    assert health["pending_files"] == 3
    assert health["failed_files"] == 2
    counts = health["pending_mutations"]["counts_by_operation"]
    assert counts == {"change": 2, "delete": 1, "dir_reconcile": 1}
    assert "embed" not in counts
    assert health["pending_mutations"]["total"] == 4
    assert health["pipeline"]["suppressed_duplicate_count"] == 4
    assert "event_pressure" not in health
    assert health["database_held_by"] == "realtime_batch"

    # query_ready decision (wiki section 9): an established index stays
    # query-ready while a batch holds the database.
    status = derive_daemon_status(
        {
            "query_ready_at": "2026-01-01T00:00:00+00:00",
            "realtime": health,
        }
    )
    assert status["query_ready"] is True
    assert status["status"] == "ready"

    # Idle again: no database hold is reported.
    service.rust_consumer = _Rust(
        {"state": "idle", "started": True, "stopped": False, "pending": 0, "in_flight": 0}
    )
    assert service.health_snapshot()["database_held_by"] is None


@pytest.mark.asyncio
async def test_rust_batch_completion_wakes_file_indexed_waiters(tmp_path):
    """Lifecycle parity (M4a): when a Rust batch completes, the service's
    file-tracking records update like the Python consumer's, so
    ``wait_for_file_indexed`` / ``wait_for_file_removed`` resolve."""
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime.service import RealtimeIndexingService

    class _Provider:
        def get_base_directory(self):
            return tmp_path

    config = Config(target_dir=tmp_path, indexing={"realtime_backend": "watchdog"})
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=_Provider())), config
    )
    service._realtime_loop = asyncio.get_running_loop()

    created = tmp_path / "a.py"
    deleted = tmp_path / "b.py"
    service.reset_file_tracking(created)
    service.reset_file_tracking(deleted)
    service._on_rust_batch_completed(
        {
            "files_to_change": [str(created)],
            "files_to_delete": [str(deleted)],
            "dirs_to_index": [],
            "dirs_to_delete": [],
        },
        "done",
    )
    assert await service.wait_for_file_indexed(created, timeout=5.0)
    assert await service.wait_for_file_removed(deleted, timeout=5.0)

    # A failed batch records the path failed, not indexed.
    failed = tmp_path / "c.py"
    service.reset_file_tracking(failed)
    service._on_rust_batch_completed(
        {"files_to_change": [str(failed)], "files_to_delete": []}, "failed"
    )
    assert not await service.wait_for_file_indexed(failed, timeout=5.0)



# ── PR #831 review: busy detection, loop forwarding, shutdown, missing root ──


def test_runner_maps_busy_exception_family_to_database_busy(monkeypatch, tmp_path):
    from chunkhound.providers.database.serial_executor import (
        DatabaseCompactionInProgressError,
        DatabaseRustPipelineInProgressError,
        DatabaseTemporarilyUnavailableError,
    )
    from chunkhound.services.realtime import rust_consumer as rc

    current: dict[str, Exception] = {}

    def fake_run(files, **kwargs):
        raise current["error"]

    monkeypatch.setattr(rc, "run_rust_pipeline_sync", fake_run)
    provider = _HandoverProvider()
    captured = _install_capturing_native(monkeypatch)
    consumer = rc.RustRealtimeConsumer(
        services=_FakeServices(provider), config=None, project_root=tmp_path
    )
    consumer.start()
    target = tmp_path / "busy.rs"
    target.write_text("x")

    cases: list[tuple[Exception, str]] = [
        (DatabaseTemporarilyUnavailableError("busy"), "database_busy"),
        (DatabaseCompactionInProgressError("compacting"), "database_busy"),
        (DatabaseRustPipelineInProgressError("rust pipeline"), "database_busy"),
        (RuntimeError("hard failure"), "failed"),
    ]
    for error, expected_outcome in cases:
        current["error"] = error
        result = captured["runner"]({"files_to_change": [str(target)]})
        assert result == {"outcome": expected_outcome, "error": str(error)}
        assert consumer.status()["state"] != "releasing"


def test_submit_queue_result_is_forwarded_to_the_owning_loop():
    loop = asyncio.new_event_loop()
    try:
        results: list[tuple[str, Path, bool, str | None]] = []

        def record(event_type, file_path, accepted, reason):
            results.append((event_type, file_path, accepted, reason))

        handler = SimpleEventHandler(
            None,
            None,
            loop,
            queue_result_callback=record,
            submit_callback=lambda event_type, path: (True, None),
        )
        handler._queue_event("modified", Path("/tmp/a.rs"))
        # Not invoked inline on the watchdog thread: scheduled on the loop.
        assert results == []
        loop.run_until_complete(asyncio.sleep(0))
        assert results == [("modified", Path("/tmp/a.rs"), True, None)]
    finally:
        loop.close()


def test_stop_takes_native_outside_lock_and_join_is_bounded(monkeypatch):
    import threading

    from chunkhound.services.realtime.rust_consumer import RustRealtimeConsumer

    entered = threading.Event()
    release = threading.Event()

    class _BlockingNative:
        def __init__(self, runner, **kwargs) -> None:
            return None

        def start(self) -> None:
            return None

        def stop(self) -> None:
            entered.set()
            assert release.wait(10.0), "test never released the native stop"

        def status(self) -> dict:
            return {"state": "stopped"}

    monkeypatch.setattr(_native(), "RustRealtimeConsumer", _BlockingNative)
    consumer = RustRealtimeConsumer(
        services=None, config=None, project_root=Path("/tmp")
    )
    consumer.start()
    outcome: list[bool] = []
    stopper = threading.Thread(
        target=lambda: outcome.append(consumer.stop(timeout=10.0)), daemon=True
    )
    stopper.start()
    probe_result: dict[str, object] = {}
    probe_done = threading.Event()

    def probe_status() -> None:
        try:
            probe_result["snapshot"] = consumer.status()
        except BaseException as error:  # pragma: no cover - surfaced below
            probe_result["error"] = error
        finally:
            probe_done.set()

    try:
        assert entered.wait(10.0)
        # status() keeps answering while the native join is in flight: the
        # probe must finish before the test releases the blocked native stop.
        threading.Thread(target=probe_status, daemon=True).start()
        assert probe_done.wait(10.0), (
            "status() blocked while the native stop held the wrapper lock"
        )
        assert "error" not in probe_result
        snapshot = cast(dict[str, Any], probe_result["snapshot"])
        assert snapshot["state"] == "stopped"
        assert stopper.is_alive()
        assert not release.is_set()
    finally:
        release.set()
        stopper.join(10.0)
    assert outcome == [True]


def test_stop_join_is_bounded_by_timeout(monkeypatch):
    import threading

    from chunkhound.services.realtime.rust_consumer import RustRealtimeConsumer

    release = threading.Event()
    finished = threading.Event()

    class _StuckNative:
        def __init__(self, runner, **kwargs) -> None:
            return None

        def start(self) -> None:
            return None

        def stop(self) -> None:
            try:
                assert release.wait(10.0), "test never released the stuck native stop"
            finally:
                finished.set()

        def status(self) -> dict:
            return {"state": "running"}

    monkeypatch.setattr(_native(), "RustRealtimeConsumer", _StuckNative)
    consumer = RustRealtimeConsumer(
        services=None, config=None, project_root=Path("/tmp")
    )
    consumer.start()
    try:
        # The native stop is held open until this call returns, so a False
        # result proves the wrapper's timeout bound fired, not elapsed timing.
        assert consumer.stop(timeout=0.05) is False
    finally:
        release.set()
    assert finished.wait(10.0)


def test_stopping_service_never_builds_a_rust_consumer(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime import rust_consumer as rc
    from chunkhound.services.realtime.service import RealtimeIndexingService

    class _Provider:
        def get_base_directory(self):
            return tmp_path

    config = Config(
        target_dir=tmp_path,
        indexing={"realtime_backend": "watchdog", "realtime_consumer": "rust"},
    )
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=_Provider())), config
    )
    built: list[object] = []

    class _ExplodingConsumer:
        def __init__(self, *args, **kwargs):
            built.append(kwargs)
            raise AssertionError("late producer built a Rust consumer")

    monkeypatch.setattr(rc, "RustRealtimeConsumer", _ExplodingConsumer)

    # Nothing is constructed lazily before start() either.
    assert service.ensure_rust_consumer() is None
    assert service.rust_consumer_submit() is None
    assert service.submit_producer_event("created", tmp_path / "a.rs") is None

    service._stopping = True
    assert service.start_rust_consumer() is None
    assert service.ensure_rust_consumer() is None
    assert service.rust_consumer_submit() is None
    assert service.submit_producer_event("created", tmp_path / "a.rs") is None
    assert built == []

    # The getter hands back an already-started consumer unchanged.
    sentinel = SimpleNamespace(submit_event=None)
    service._stopping = False
    service.rust_consumer = sentinel
    assert service.ensure_rust_consumer() is sentinel


def test_explicit_python_consumer_never_builds_or_starts_a_native_consumer(
    monkeypatch, tmp_path
):
    """PR #831 review issue 11: with realtime_consumer="python", the Rust
    path is never entered — on the constructor/start surface itself, not only
    on the resulting status. (Milestone 4a made Rust the default, so the
    flag is now set explicitly.)"""
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime import rust_consumer as rc
    from chunkhound.services.realtime.service import RealtimeIndexingService

    class _Provider:
        def get_base_directory(self):
            return tmp_path

    config = Config(
        target_dir=tmp_path,
        indexing={"realtime_backend": "watchdog", "realtime_consumer": "python"},
    )
    assert config.indexing.realtime_consumer == "python"

    built: list[dict[str, Any]] = []
    started: list[bool] = []

    class _TrackingConsumer:
        def __init__(self, *args, **kwargs):
            built.append(dict(kwargs))

        def start(self):
            started.append(True)

    monkeypatch.setattr(rc, "RustRealtimeConsumer", _TrackingConsumer)
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=_Provider())), config
    )

    assert service._rust_realtime_consumer_enabled() is False
    assert service.start_rust_consumer() is None
    assert service.ensure_rust_consumer() is None
    assert service.rust_consumer_submit() is None
    assert service.submit_producer_event("created", tmp_path / "a.rs") is None
    assert service.rust_consumer is None
    assert built == []
    assert started == []


def test_delete_only_batch_forwards_cancellation_token(
    monkeypatch, tmp_path
):
    """PR #831 review issue 10: the delete-only path forwards the batch token,
    so a cancelled delete-only batch reports cancelled rather than done."""
    from chunkhound.services.realtime import rust_consumer as rc

    calls: list[tuple[Any, ...]] = []

    def fake_delete_paths(
        db_path: str,
        paths: list[str],
        directory_prefixes: list[str] | None = None,
        cancellation_token: Any = None,
    ) -> int:
        calls.append((db_path, paths, directory_prefixes, cancellation_token))
        raise _native().PipelineCancelledError("delete cancelled")

    monkeypatch.setattr(_native(), "delete_paths", fake_delete_paths)
    provider = _HandoverProvider()
    captured = _install_capturing_native(monkeypatch)
    consumer = rc.RustRealtimeConsumer(
        services=_FakeServices(provider), config=None, project_root=tmp_path
    )
    consumer.start()
    token = _native().PipelineCancellationToken()
    token.cancel()

    outcome = captured["runner"](
        {
            "files_to_change": [],
            "files_to_delete": ["sub/a.py"],
            "cancellation_token": token,
        }
    )

    assert outcome == "cancelled"
    assert calls == [(str(provider.db_path), ["sub/a.py"], [], token)]
    assert consumer.status()["state"] != "releasing"


def test_collect_supported_files_missing_root_is_complete_empty_scan(tmp_path):
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime.service import RealtimeIndexingService

    root = tmp_path / "root"
    root.mkdir()
    config = Config(
        target_dir=root,
        indexing={"include": ["*.py"], "realtime_backend": "watchdog"},
    )
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=None)), config
    )

    result = service._collect_supported_files(root / "gone")

    assert list(result) == []
    assert result.incomplete is False


def test_collect_supported_files_treats_vanished_entry_as_absent(
    tmp_path, monkeypatch
):
    import os
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime.service import RealtimeIndexingService

    root = tmp_path / "root"
    root.mkdir()
    keep = root / "keep.py"
    vanished = root / "vanished.py"
    keep.write_text("x")
    vanished.write_text("y")

    dangling = root / "dangling.py"
    try:
        os.symlink(root / "missing.py", dangling)
    except (OSError, NotImplementedError):
        dangling = None

    config = Config(
        target_dir=root,
        indexing={"include": ["*.py"], "realtime_backend": "watchdog"},
    )
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=None)), config
    )
    real_os_stat = os.stat

    def failing_os_stat(path, *args, **kwargs):
        if os.fspath(path) == str(vanished):
            raise FileNotFoundError(f"vanished: {path}")
        return real_os_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", failing_os_stat)
    result = service._collect_supported_files(root)

    assert keep in result
    assert vanished not in result
    if dangling is not None:
        assert dangling not in result
    # A dangling symlink or an entry that vanished mid-scan is "not present",
    # not a partial scan: reconciliation may still delete the rest of the folder.
    assert result.incomplete is False


def test_adapter_folder_reconcile_missing_root_still_deletes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from chunkhound.core.config.config import Config
    from chunkhound.services.realtime.rust_consumer import RustRealtimeConsumer
    from chunkhound.services.realtime.service import RealtimeIndexingService

    root = tmp_path / "root"
    root.mkdir()
    config = Config(
        target_dir=root,
        indexing={"include": ["*.py"], "realtime_backend": "watchdog"},
    )
    service = RealtimeIndexingService(
        cast(Any, SimpleNamespace(provider=None)), config
    )
    provider = _FakeProvider(["sub/gone.py", "sub/nested/gone.py"])
    captured = _install_capturing_native(monkeypatch)
    consumer = RustRealtimeConsumer(
        services=_FakeServices(provider),
        config=config,
        project_root=root,
        folder_discovery=service._collect_supported_files,
    )
    consumer.start()

    result = captured["folder_discovery"](str(root / "sub"))

    assert result == {
        "files": [],
        "deletes": ["sub/gone.py", "sub/nested/gone.py"],
    }
    assert provider.list_calls == ["sub"]
