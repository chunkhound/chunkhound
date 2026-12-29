"""Focused tests for the opt-in Rust realtime consumer (Milestone 2).

Covers the config flag, the native `chunkhound_native.RustRealtimeConsumer`
surface, and the producer hookup in `SimpleEventHandler` — without standing up a
real daemon or running a real indexing batch.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from chunkhound.core.config.indexing_config import IndexingConfig
from chunkhound.services.realtime.events import SimpleEventHandler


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
    def __init__(self, provider: _FakeProvider) -> None:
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

