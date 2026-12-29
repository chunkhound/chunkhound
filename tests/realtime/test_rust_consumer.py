"""Focused tests for the opt-in Rust realtime consumer (Milestone 2).

Covers the config flag, the native `chunkhound_native.RustRealtimeConsumer`
surface, and the producer hookup in `SimpleEventHandler` — without standing up a
real daemon or running a real indexing batch.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest

from chunkhound.core.config.indexing_config import IndexingConfig
from chunkhound.services.realtime.events import SimpleEventHandler
from chunkhound.services.realtime.pipeline import RealtimePipelineMixin


# ── config flag ─────────────────────────────────────────────────────


def test_indexing_config_defaults_realtime_consumer_to_python():
    assert IndexingConfig().realtime_consumer == "python"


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
    native_mod = pytest.importorskip("chunkhound_native")
    runs: list[dict] = []

    def runner(batch):  # pragma: no cover - never runs without a flush
        runs.append(batch)
        return "done"

    consumer = native_mod.RustRealtimeConsumer(runner, max_files=100, max_wait_seconds=10.0)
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
    native_mod = pytest.importorskip("chunkhound_native")
    consumer = native_mod.RustRealtimeConsumer(lambda batch: "done")
    accepted, reason = consumer.submit_event("moved", "/tmp/x.rs")
    # Unknown producer event types are accepted no-ops.
    assert accepted is True
    assert consumer.status()["event_buffer_len"] == 0


def test_native_consumer_start_stop_roundtrip():
    native_mod = pytest.importorskip("chunkhound_native")
    consumer = native_mod.RustRealtimeConsumer(lambda batch: "done", poll_interval_seconds=0.01)
    consumer.start()
    try:
        assert consumer.status()["started"] is True
    finally:
        consumer.stop()
    assert consumer.status()["stopped"] is True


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

    @property
    def db_path(self) -> str:
        return "/tmp/fake.duckdb"

    def list_file_paths_under_directory(self, prefix: str) -> list[str]:
        return [
            p
            for p in self._db_paths
            if p == prefix or p.startswith(f"{prefix}/")
        ]


class _FakeServices:
    def __init__(self, provider: Any) -> None:
        self.provider = provider


def test_adapter_folder_reconcile_reports_deletes(tmp_path):
    from chunkhound.services.realtime.rust_consumer import RustRealtimeConsumer

    subdir = tmp_path / "sub"
    subdir.mkdir()
    keep = subdir / "keep.rs"
    keep.write_text("x")

    provider = _FakeProvider(["sub/keep.rs", "sub/gone.rs"])
    consumer = RustRealtimeConsumer(
        services=_FakeServices(provider),
        config=None,
        project_root=tmp_path,
        folder_discovery=lambda d: [keep],
    )

    result = consumer._discover_folder(str(subdir))
    assert result["files"] == [str(keep)]
    # The row still in the database but gone from disk is a delete.
    assert result["deletes"] == ["sub/gone.rs"]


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


def test_run_batch_forwards_token_and_maps_cancellation(monkeypatch, tmp_path):
    from chunkhound.services.realtime import rust_consumer as rc

    native_mod = pytest.importorskip("chunkhound_native")
    seen: dict[str, object] = {}

    def fake_run(files, **kwargs):
        seen["token"] = kwargs.get("cancellation_token")
        raise native_mod.PipelineCancelledError("stopped")

    monkeypatch.setattr(rc, "run_rust_pipeline_sync", fake_run)

    provider = _HandoverProvider()
    consumer = rc.RustRealtimeConsumer(
        services=_FakeServices(provider), config=None, project_root=tmp_path
    )
    target = tmp_path / "a.rs"
    target.write_text("x")
    token = object()

    outcome = consumer._run_batch(
        {"files_to_change": [str(target)], "cancellation_token": token}
    )

    assert outcome == "cancelled"
    # The native single-use token reached the shared pipeline run core.
    assert seen["token"] is token
    # The database hold and the `releasing` state are cleared after the run.
    assert consumer._holding is False
    assert provider.flag is False


def test_run_batch_feeds_progress_phases_to_the_provider(monkeypatch, tmp_path):
    from chunkhound.services.realtime import rust_consumer as rc

    provider = _HandoverProvider()

    def fake_run(files, **kwargs):
        kwargs["progress_callback"]("parse", 1, 2)
        return {}

    monkeypatch.setattr(rc, "run_rust_pipeline_sync", fake_run)

    consumer = rc.RustRealtimeConsumer(
        services=_FakeServices(provider), config=None, project_root=tmp_path
    )
    target = tmp_path / "b.rs"
    target.write_text("x")

    assert consumer._run_batch({"files_to_change": [str(target)]}) == "done"
    assert provider.phases == ["parse"]


class _FakeNativeStatus:
    def __init__(self, snapshot: dict) -> None:
        self._snapshot = snapshot

    def status(self) -> dict:
        return dict(self._snapshot)


def test_consumer_status_passes_through_native_state_and_layers_releasing():
    from chunkhound.services.realtime.rust_consumer import RustRealtimeConsumer

    consumer = RustRealtimeConsumer(services=None, config=None, project_root=Path("/tmp"))
    consumer._native = _FakeNativeStatus({"state": "collecting", "stopped": False})
    # The native derived state is surfaced verbatim (no more running/stopped collapse).
    assert consumer.status()["state"] == "collecting"

    consumer._holding = True
    assert consumer.status()["state"] == "releasing"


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
