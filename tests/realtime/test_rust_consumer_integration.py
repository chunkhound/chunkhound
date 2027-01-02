"""Real-database integration tests for the opt-in Rust realtime consumer (M2).

Unlike ``test_rust_consumer.py`` (surface and wiring unit tests with stubs),
these stand up the real DuckDB provider, the shared Rust pipeline run core and
the database handover. They cover the Milestone 2 acceptance scenarios:

- create / modify / delete files and see them appear or disappear in search
- flush by count and by age
- a file edited during a running batch lands in the next batch
- the database fast-fails while a batch holds it and recovers afterwards
- a failed batch leaves the database connected and retains ``last_error``
- bulk ``run_rust_pipeline`` regression for the shared run-core extraction
- a file edited while the MCP startup scan writes: no edit lost, no damage
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import duckdb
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


from chunkhound.core.config.config import Config  # noqa: E402
from chunkhound.core.models import File  # noqa: E402
from chunkhound.core.types.common import Language  # noqa: E402
from chunkhound.database_factory import create_services  # noqa: E402
from chunkhound.mcp_server.base import MCPServerBase  # noqa: E402
from chunkhound.providers.database.duckdb_provider import (  # noqa: E402
    DuckDBProvider,
)
from chunkhound.providers.database.serial_executor import (  # noqa: E402
    DatabaseTemporarilyUnavailableError,
)
from chunkhound.services.indexing_coordinator import (  # noqa: E402
    IndexingCoordinator,
)
from chunkhound.services.realtime.rust_consumer import (  # noqa: E402
    RustRealtimeConsumer,
)
from chunkhound.services.realtime.service import (  # noqa: E402
    RealtimeIndexingService,
)
from chunkhound.services.rust_handover import (  # noqa: E402
    rust_database_handover,
)


def _install_capturing_native(monkeypatch) -> dict[str, Any]:
    """Install a fake native consumer that captures the wrapper's callbacks."""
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


def _make_config(tmp_path: Path) -> tuple[Path, Path, Config]:
    root = tmp_path / "project"
    root.mkdir()
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    config = Config(
        target_dir=root,
        database={"path": str(db_dir), "provider": "duckdb"},
        indexing={
            "include": ["*.py"],
            "exclude": ["*.log"],
            "realtime_backend": "watchdog",
        },
        embeddings_disabled=True,
    )
    return root, db_dir, config


@pytest.fixture
def real_env(tmp_path: Path):
    root, db_dir, config = _make_config(tmp_path)
    services = create_services(config.database.path, config)
    provider = services.provider
    provider.connect()
    consumers: list[RustRealtimeConsumer] = []

    def start_consumer(**kwargs: Any) -> RustRealtimeConsumer:
        options: dict[str, Any] = {
            "poll_interval_seconds": 0.02,
            "max_files": 100,
            "max_wait_seconds": 10.0,
        }
        options.update(kwargs)
        consumer = RustRealtimeConsumer(
            services=services,
            config=config,
            project_root=root,
            **options,
        )
        consumer.start()
        consumers.append(consumer)
        return consumer

    try:
        yield root, db_dir, config, services, provider, start_consumer
    finally:
        for consumer in consumers:
            try:
                consumer.stop()
            except Exception:
                pass
        try:
            provider.disconnect()
        except Exception:
            pass


def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 10.0,
    interval: float = 0.05,
    message: str = "condition",
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except DatabaseTemporarilyUnavailableError:
            pass
        time.sleep(interval)
    raise AssertionError(f"timed out waiting for {message}")


async def _wait_until_async(
    predicate: Callable[[], Any],
    *,
    timeout: float = 10.0,
    interval: float = 0.05,
    message: str = "condition",
) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            result = predicate()
            if asyncio.iscoroutine(result):
                result = await result
            if result:
                return result
        except DatabaseTemporarilyUnavailableError:
            pass
        await asyncio.sleep(interval)
    raise AssertionError(f"timed out waiting for {message}")


def _write(path: Path, content: str, *, advance_mtime: float = 2.0) -> None:
    path.write_text(content)
    # Force a distinct mtime so incremental diff never mistakes a rewrite for
    # the unchanged file when two writes land in the same timestamp tick.
    now = time.time() + advance_mtime
    os.utime(path, (now, now))


def _file_row(provider: Any, path: Path) -> dict[str, Any] | None:
    return provider.get_file_by_path(str(path))


def _seed_file(provider: Any, relative_path: str) -> int:
    return provider.insert_file(
        File(
            path=relative_path,
            mtime=1.0,
            language=Language.PYTHON,
            size_bytes=1,
        )
    )


def _text_hits(provider: Any, needle: str) -> list[dict[str, Any]]:
    try:
        return provider.search_text(needle)
    except DatabaseTemporarilyUnavailableError:
        return []


def test_real_consumer_create_modify_delete_roundtrip(real_env):
    root, _db_dir, _config, _services, provider, start_consumer = real_env
    consumer = start_consumer(max_files=100, max_wait_seconds=0.5)
    target = root / "alpha.py"
    _write(target, "def alpha_marker():\n    return 1\n")

    consumer.submit_event("created", str(target))
    _wait_until(
        lambda: _file_row(provider, target) is not None,
        message="created file row",
    )
    first = _file_row(provider, target)
    assert first is not None
    assert first["content_hash"]
    assert _text_hits(provider, "alpha_marker")

    _write(target, "def beta_marker_with_more_text():\n    return 2\n")
    consumer.submit_event("modified", str(target))
    _wait_until(
        lambda: (
            (row := _file_row(provider, target)) is not None
            and row["content_hash"] != first["content_hash"]
        ),
        message="modified file row",
    )
    assert _text_hits(provider, "beta_marker_with_more_text")
    assert not _text_hits(provider, "alpha_marker")

    target.unlink()
    consumer.submit_event("deleted", str(target))
    _wait_until(
        lambda: _file_row(provider, target) is None,
        message="deleted file row",
    )
    assert not _text_hits(provider, "beta_marker_with_more_text")


def test_real_consumer_directory_delete_removes_subtree(real_env):
    root, _db_dir, _config, _services, provider, start_consumer = real_env
    consumer = start_consumer(max_files=100, max_wait_seconds=0.5)
    sub = root / "sub"
    nested = sub / "nested"
    nested.mkdir(parents=True)
    inside = sub / "a.py"
    deeper = nested / "b.py"
    keep = root / "keep.py"
    _write(inside, "def inside_marker():\n    return 1\n")
    _write(deeper, "def deeper_marker():\n    return 2\n")
    _write(keep, "def keep_marker():\n    return 3\n")

    for path in (inside, deeper, keep):
        consumer.submit_event("created", str(path))
    _wait_until(
        lambda: all(
            _file_row(provider, path) is not None for path in (inside, deeper, keep)
        ),
        message="files before directory delete",
    )

    shutil.rmtree(sub)
    consumer.submit_event("dir_deleted", str(sub))
    _wait_until(
        lambda: (
            _file_row(provider, inside) is None and _file_row(provider, deeper) is None
        ),
        message="directory subtree deletion",
    )
    assert _file_row(provider, keep) is not None
    assert _text_hits(provider, "keep_marker")
    assert not _text_hits(provider, "inside_marker")
    assert not _text_hits(provider, "deeper_marker")


def test_real_consumer_folder_rename_reconciles_both_prefixes(real_env):
    """Folder rename (wiki section 9 open item, resolved for Milestone 4a):
    the producer reports a rename as a delete of the old folder plus a
    create of the new one. The expansion step must index the new prefix,
    remove the old prefix's rows, and leave no orphans."""
    root, _db_dir, config, services, provider, start_consumer = real_env
    service = RealtimeIndexingService(services, config)
    consumer = start_consumer(
        max_files=100,
        max_wait_seconds=0.5,
        folder_discovery=service._collect_supported_files,
    )
    sub = root / "sub"
    sub.mkdir(parents=True)
    inside = sub / "a.py"
    _write(inside, "def rename_marker():\n    return 1\n")
    consumer.submit_event("created", str(inside))
    _wait_until(
        lambda: _file_row(provider, inside) is not None,
        message="file indexed before rename",
    )

    renamed = root / "renamed"
    sub.rename(renamed)
    moved = renamed / "a.py"
    consumer.submit_event("dir_deleted", str(sub))
    consumer.submit_event("dir_created", str(renamed))

    _wait_until(
        lambda: _file_row(provider, moved) is not None
        and _file_row(provider, inside) is None,
        message="rename reconciled: new prefix indexed, old prefix gone",
    )
    assert _text_hits(provider, "rename_marker")
    assert consumer.status()["last_error"] is None


def test_real_consumer_directory_delete_respects_prefix_boundary(real_env):
    """PR #831 review issue 11: deleting prefix ``sub`` must not touch ``sub2``.

    Exercises the native LIKE escaping and the ``prefix/%`` boundary against
    real DuckDB rows indexed by the real consumer, not a mocked provider.
    """
    root, _db_dir, _config, _services, provider, start_consumer = real_env
    consumer = start_consumer(max_files=100, max_wait_seconds=0.5)
    sub = root / "sub"
    nested = sub / "nested"
    sibling = root / "sub2"
    nested.mkdir(parents=True)
    sibling.mkdir()

    inside = sub / "inside.py"
    deeper = nested / "deep.py"
    kept_sibling = sibling / "kept.py"
    _write(inside, "def inside_boundary_marker():\n    return 1\n")
    _write(deeper, "def deeper_boundary_marker():\n    return 2\n")
    _write(kept_sibling, "def sibling_boundary_marker():\n    return 3\n")

    for path in (inside, deeper, kept_sibling):
        consumer.submit_event("created", str(path))
    _wait_until(
        lambda: all(
            _file_row(provider, path) is not None
            for path in (inside, deeper, kept_sibling)
        ),
        message="boundary fixture rows indexed",
    )

    shutil.rmtree(sub)
    consumer.submit_event("dir_deleted", str(sub))

    _wait_until(
        lambda: (
            _file_row(provider, inside) is None and _file_row(provider, deeper) is None
        ),
        message="sub prefix deleted",
    )
    assert _file_row(provider, kept_sibling) is not None
    assert _text_hits(provider, "sibling_boundary_marker")
    assert not _text_hits(provider, "inside_boundary_marker")
    assert not _text_hits(provider, "deeper_boundary_marker")


def test_real_consumer_flushes_by_count(real_env):
    root, _db_dir, _config, _services, provider, start_consumer = real_env
    max_wait_seconds = 1000.0
    consumer = start_consumer(max_files=2, max_wait_seconds=max_wait_seconds)
    first = root / "one.py"
    second = root / "two.py"
    _write(first, "def one_marker():\n    return 1\n")
    _write(second, "def two_marker():\n    return 2\n")

    consumer.submit_event("created", str(first))
    consumer.submit_event("created", str(second))

    def count_flushed() -> bool:
        if _file_row(provider, first) is None or _file_row(provider, second) is None:
            return False
        status = consumer.status()
        return status["batches_run"] >= 1 and status["last_batch_size"] == 2

    # The age trigger is 1000 s, far beyond this 60 s polling budget, so rows
    # appearing proves the batch flushed on reaching max_files.
    _wait_until(count_flushed, timeout=60.0, message="count-triggered batch")


def test_real_consumer_flushes_by_age(real_env):
    root, _db_dir, _config, _services, provider, start_consumer = real_env
    consumer = start_consumer(max_files=100, max_wait_seconds=0.1)
    target = root / "aged.py"
    _write(target, "def aged_marker():\n    return 1\n")

    consumer.submit_event("created", str(target))
    _wait_until(
        lambda: (
            _file_row(provider, target) is not None
            and consumer.status()["last_batch_size"] == 1
        ),
        message="age-triggered batch",
    )


def test_real_consumer_edit_during_run_lands_next_batch_and_db_recovers(
    real_env, monkeypatch
):
    root, _db_dir, _config, _services, provider, start_consumer = real_env
    consumer = start_consumer(max_files=1, max_wait_seconds=1000.0)
    target = root / "during.py"
    _write(target, "def first_version():\n    return 1\n")

    original_note = provider.note_rust_pipeline_progress
    entered = threading.Event()
    release = threading.Event()
    blocked = {"done": False}
    lock = threading.Lock()

    def blocking_note(phase: str) -> None:
        should_block = False
        if phase == "write-data":
            with lock:
                if not blocked["done"]:
                    blocked["done"] = True
                    should_block = True
        if should_block:
            entered.set()
            assert release.wait(timeout=10.0), "test never released the store phase"
        original_note(phase)

    monkeypatch.setattr(provider, "note_rust_pipeline_progress", blocking_note)

    consumer.submit_event("created", str(target))
    assert entered.wait(timeout=10.0), "first batch never reached the store phase"

    # While the first batch owns the database, Python DB calls must fast-fail.
    assert provider.is_rust_pipeline_in_progress()
    assert consumer.status()["state"] == "releasing"
    with pytest.raises(DatabaseTemporarilyUnavailableError):
        provider.get_file_by_path(str(target))

    # Edit the file while the first batch is still running; the event is a
    # follow-up that must be indexed by the next batch.
    _write(target, "def second_version():\n    return 2\n")
    consumer.submit_event("modified", str(target))
    release.set()

    _wait_until(
        lambda: (
            provider.is_connected
            and not provider.is_rust_pipeline_in_progress()
            and consumer.status()["batches_run"] >= 2
            and bool(_text_hits(provider, "second_version"))
        ),
        message="follow-up batch after edit during run",
    )
    # Search works again after the handover, and the stale first version is gone.
    assert _file_row(provider, target) is not None
    assert not _text_hits(provider, "first_version")


def test_real_consumer_stop_mid_batch_is_bounded_and_responsive(real_env, monkeypatch):
    """Stopping during an in-flight batch is responsive and leaves the database
    consistent (no partial row, no held lease)."""
    root, _db_dir, _config, _services, provider, start_consumer = real_env
    consumer = start_consumer(max_files=1, max_wait_seconds=1000.0)
    target = root / "inflight.py"
    _write(target, "def inflight_marker():\n    return 1\n")

    original_note = provider.note_rust_pipeline_progress
    entered = threading.Event()
    release = threading.Event()
    blocked = {"done": False}
    guard = threading.Lock()

    def blocking_note(phase: str) -> None:
        should_block = False
        if phase == "write-data":
            with guard:
                if not blocked["done"]:
                    blocked["done"] = True
                    should_block = True
        if should_block:
            entered.set()
            assert release.wait(timeout=10.0), "test never released the in-flight batch"
        original_note(phase)

    monkeypatch.setattr(provider, "note_rust_pipeline_progress", blocking_note)

    consumer.submit_event("created", str(target))
    assert entered.wait(timeout=10.0), "batch never reached the in-flight store phase"
    assert consumer.status()["in_flight"] == 1

    stop_outcomes: list[bool] = []
    stop_returned = threading.Event()

    def run_stop() -> None:
        stop_outcomes.append(consumer.stop(timeout=30.0))
        stop_returned.set()

    stopper = threading.Thread(target=run_stop, daemon=True)
    stopper.start()
    try:
        _wait_until(
            lambda: consumer.status().get("stopped") is True,
            timeout=10.0,
            message="stop request visible in consumer status",
        )
        # While the native stop waits on the blocked batch, status and producer
        # calls must keep answering (the wrapper lock is not held). The probe
        # must finish before the test releases the blocked batch.
        probe: dict[str, Any] = {}
        probe_done = threading.Event()

        def probe_consumer() -> None:
            try:
                probe["snapshot"] = consumer.status()
                probe["accepted"], probe["reason"] = consumer.submit_event(
                    "modified", str(root / "late.py")
                )
            except BaseException as error:  # pragma: no cover - surfaced below
                probe["error"] = error
            finally:
                probe_done.set()

        threading.Thread(target=probe_consumer, daemon=True).start()
        assert probe_done.wait(timeout=10.0), (
            "status()/submit_event() blocked while stop() was in flight"
        )
        assert "error" not in probe
        probe_snapshot = cast(dict[str, Any], probe["snapshot"])
        assert probe_snapshot["stopped"] is True
        assert isinstance(probe["accepted"], bool)
        assert not stop_returned.is_set()
        assert stopper.is_alive()
    finally:
        release.set()

    assert stop_returned.wait(timeout=35.0), (
        "stop() did not return after the batch unwound"
    )
    stopper.join(timeout=10.0)
    assert not stopper.is_alive()
    assert stop_outcomes == [True]

    # The prepared replacement committed atomically before cancellation unwound:
    # the file row and its chunks are complete, and the database is reconnected
    # and no longer holds the Rust pipeline lease.
    _wait_until(
        lambda: provider.is_connected and not provider.is_rust_pipeline_in_progress(),
        message="database usable after stop",
    )
    row = _file_row(provider, target)
    assert row is not None
    chunks = provider.get_chunks_by_file_id(row["id"], as_model=False)
    assert len(chunks) == 1
    assert "inflight_marker" in chunks[0]["code"]
    assert _text_hits(provider, "inflight_marker")


@pytest.mark.asyncio
async def test_failed_batch_retains_error_and_reconnects_database(
    real_env, monkeypatch
):
    root, _db_dir, config, services, provider, start_consumer = real_env
    from chunkhound.services.realtime import rust_consumer as rc

    def failing_run(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("simulated pipeline failure")

    monkeypatch.setattr(rc, "run_rust_pipeline_sync", failing_run)

    service = RealtimeIndexingService(services, config)
    service._realtime_loop = asyncio.get_running_loop()
    service._service_state = "running"
    service._effective_backend = "watchdog"
    service.monitoring_ready.set()
    consumer = start_consumer(max_files=1, max_wait_seconds=0.05)
    service.rust_consumer = consumer

    target = root / "failing.py"
    _write(target, "def will_fail():\n    return 1\n")
    accepted = service.submit_producer_event("created", target)
    assert accepted is True

    def failed_health() -> dict[str, Any] | None:
        health = service.health_snapshot()
        snapshot = health.get("rust_consumer") or {}
        if snapshot.get("last_batch_outcome") == "failed":
            return health
        return None

    health = await _wait_until_async(
        failed_health, message="failed batch reflected in service status"
    )
    assert "simulated pipeline failure" in (health["last_error"] or "")
    assert "simulated pipeline failure" in (health["rust_consumer"]["last_error"] or "")
    assert health["rust_consumer"]["failed"] == 1
    assert str(target) in health["rust_consumer"]["failed_paths"]

    # The handover reconnects even after a failed run, leaving the provider
    # connected and usable (not holding the database).
    assert provider.is_connected
    assert not provider.is_rust_pipeline_in_progress()
    assert _file_row(provider, target) is None


@pytest.mark.asyncio
async def test_rust_overflow_reaches_service_resync_callback(real_env, monkeypatch):
    root, _db_dir, config, services, _provider, start_consumer = real_env
    service = RealtimeIndexingService(services, config)
    service._realtime_loop = asyncio.get_running_loop()
    service._service_state = "running"
    service._effective_backend = "watchdog"
    service.monitoring_ready.set()
    monkeypatch.setattr(service, "_RESYNC_DEBOUNCE_SECONDS", 0.02)
    monkeypatch.setattr(service, "_RESYNC_RETRY_DELAYS_SECONDS", (0.02, 0.02, 0.02))
    called = asyncio.Event()
    calls: list[tuple[str, dict | None]] = []

    async def resync_callback(reason, details):
        calls.append((reason, details))
        called.set()

    service._resync_callback = resync_callback
    consumer = start_consumer(
        max_files=100,
        max_wait_seconds=100.0,
        # A slow CI gap between the submits below must not let the worker poll
        # and drain the buffer in the middle of the overflow burst. Let the
        # first tick finish during the sleep, then the next one is 2s away.
        poll_interval_seconds=2.0,
        event_buffer_capacity=2,
        resync_callback=service._schedule_rust_resync_request,
    )
    service.rust_consumer = consumer
    time.sleep(0.2)

    assert consumer.submit_event("modified", str(root / "a.py"))[0] is True
    assert consumer.submit_event("modified", str(root / "b.py"))[0] is True
    assert consumer.submit_event("modified", str(root / "overflow.py")) == (
        False,
        "queue_full",
    )
    assert consumer.submit_event("modified", str(root / "overflow2.py")) == (
        False,
        "queue_full",
    )

    await asyncio.wait_for(called.wait(), timeout=5.0)
    assert calls[0][0] == "event_queue_overflow"
    assert calls[0][1] is not None
    assert calls[0][1]["file_path"] == str(root / "overflow.py")
    assert calls[0][1]["event_type"] == "modified"
    assert calls[0][1]["drop_reason"] == "queue_full"

    def synced_health() -> dict[str, Any] | None:
        health = service.health_snapshot()
        if (
            health["resync"]["performed_count"] == 1
            and health["event_queue"]["overflow"]["state"] == "idle"
        ):
            return health
        return None

    health = await _wait_until_async(
        synced_health, message="overflow resync completion in service status"
    )
    assert health["event_queue"]["dropped"] == 2
    assert health["event_queue"]["overflow"]["last_burst_dropped"] == 2
    assert health["resync"]["last_reason"] == "event_queue_overflow"


def test_real_folder_reconcile_skips_deletes_when_discovery_incomplete(
    real_env, monkeypatch
):
    """An incomplete discovery must not delete indexed rows it could not see.

    Regression: folder discovery suppresses walk/stat errors, so a partial
    scan used to look complete and reconciled absent DB rows as deletes. The
    reconcile must index the visible files but skip deletes when the scan was
    incomplete (wiki section 5 / Milestone 2).
    """
    root, _db_dir, config, services, provider, start_consumer = real_env
    from chunkhound.services.realtime.events import SimpleEventHandler
    from chunkhound.services.realtime.service import RealtimeIndexingService

    service = RealtimeIndexingService(services, config)
    consumer = start_consumer(
        max_files=100,
        max_wait_seconds=0.5,
        folder_discovery=service._collect_supported_files,
    )

    sub = root / "sub"
    locked = sub / "locked"
    locked.mkdir(parents=True)
    visible = sub / "visible.py"
    deep = locked / "deep.py"
    _write(visible, "def visible_marker():\n    return 1\n")
    _write(deep, "def deep_marker():\n    return 2\n")

    for path in (visible, deep):
        consumer.submit_event("created", str(path))
    _wait_until(
        lambda: (
            _file_row(provider, deep) is not None
            and bool(_text_hits(provider, "deep_marker"))
        ),
        message="locked subdirectory file indexed",
    )

    # Discovery suppresses a PermissionError for the locked subdirectory: the
    # listing is partial, exactly the case that used to schedule a delete.
    original_should_index = SimpleEventHandler._should_index

    def failing_should_index(self, file_path):
        if "locked" in file_path.parts:
            raise PermissionError(f"permission denied: {file_path}")
        return original_should_index(self, file_path)

    monkeypatch.setattr(SimpleEventHandler, "_should_index", failing_should_index)

    delete_calls: list[tuple[Any, ...]] = []
    real_delete_paths = _native().delete_paths

    def recording_delete_paths(*args: Any, **kwargs: Any) -> Any:
        delete_calls.append(args)
        return real_delete_paths(*args, **kwargs)

    monkeypatch.setattr(_native(), "delete_paths", recording_delete_paths)

    fresh = sub / "fresh.py"
    _write(fresh, "def fresh_marker():\n    return 3\n")
    consumer.submit_event("dir_created", str(sub))

    _wait_until(
        lambda: (
            _file_row(provider, fresh) is not None
            and bool(_text_hits(provider, "fresh_marker"))
        ),
        message="folder reconcile indexed discoverable files",
    )

    # The indexed row under the unreadable subtree survives and stays
    # searchable, and the reconcile executed no delete pass at all.
    assert _file_row(provider, deep) is not None
    assert _text_hits(provider, "deep_marker")
    assert consumer.status()["last_error"] is None
    assert delete_calls == []


def test_real_folder_reconcile_skips_deletes_on_per_file_stat_error(
    real_env, monkeypatch
):
    """A per-file stat failure must not let a partial scan delete indexed rows.

    Regression: ``Path.is_file()`` suppresses OSError and returns False, so a
    file that ``os.walk`` listed but could not be statted looked like "not a
    file" and left discovery marked complete — letting folder reconciliation
    schedule its indexed row for deletion. The stat failure must mark the
    discovery incomplete, index what is readable, and run no delete pass.
    """
    root, _db_dir, config, services, provider, start_consumer = real_env
    from chunkhound.services.realtime.service import RealtimeIndexingService

    service = RealtimeIndexingService(services, config)
    consumer = start_consumer(
        max_files=100,
        max_wait_seconds=0.5,
        folder_discovery=service._collect_supported_files,
    )

    sub = root / "sub"
    sub.mkdir()
    frozen = sub / "frozen.py"
    _write(frozen, "def frozen_marker():\n    return 2\n")

    consumer.submit_event("created", str(frozen))
    _wait_until(
        lambda: (
            _file_row(provider, frozen) is not None
            and bool(_text_hits(provider, "frozen_marker"))
        ),
        message="frozen file indexed",
    )

    # A per-file metadata lookup fails during discovery: the entry is listed by
    # os.walk but its stat() raises PermissionError. Patch os.stat below
    # pathlib, because ``Path.is_file()`` in Python 3.14 routes through
    # ``os.path.isfile`` and swallows OSError.
    real_os_stat = os.stat

    def failing_os_stat(path, *args, **kwargs):
        if os.fspath(path) == str(frozen):
            raise PermissionError(f"permission denied: {path}")
        return real_os_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", failing_os_stat)

    delete_calls: list[tuple[Any, ...]] = []
    real_delete_paths = _native().delete_paths

    def recording_delete_paths(*args: Any, **kwargs: Any) -> Any:
        delete_calls.append(args)
        return real_delete_paths(*args, **kwargs)

    monkeypatch.setattr(_native(), "delete_paths", recording_delete_paths)

    fresh = sub / "fresh.py"
    _write(fresh, "def fresh_marker():\n    return 3\n")
    consumer.submit_event("dir_created", str(sub))

    _wait_until(
        lambda: (
            _file_row(provider, fresh) is not None
            and bool(_text_hits(provider, "fresh_marker"))
        ),
        message="folder reconcile indexed discoverable files",
    )

    # The unreadable file's indexed row survives and stays searchable, and the
    # reconcile executed no delete pass at all.
    assert _file_row(provider, frozen) is not None
    assert _text_hits(provider, "frozen_marker")
    assert consumer.status()["last_error"] is None
    assert delete_calls == []


def test_real_folder_reconcile_deletes_after_dangling_symlink_and_vanished_file(
    real_env, monkeypatch
):
    """A dangling symlink or an entry that vanishes mid-scan is "not present",
    not an incomplete discovery: folder reconciliation still deletes the stale
    rows for the rest of the folder."""
    root, _db_dir, config, services, provider, start_consumer = real_env
    from chunkhound.services.realtime.service import RealtimeIndexingService

    service = RealtimeIndexingService(services, config)
    consumer = start_consumer(
        max_files=100,
        max_wait_seconds=0.5,
        folder_discovery=service._collect_supported_files,
    )

    sub = root / "sub"
    sub.mkdir()
    keep = sub / "keep.py"
    stale = sub / "stale.py"
    vanished = sub / "vanished.py"
    _write(keep, "def keep_after_reconcile_marker():\n    return 1\n")
    _write(stale, "def stale_marker():\n    return 2\n")
    _write(vanished, "def vanished_marker():\n    return 3\n")

    _seed_file(provider, "sub/keep.py")
    _seed_file(provider, "sub/stale.py")
    _seed_file(provider, "sub/vanished.py")

    dangling = sub / "dangling.py"
    dangling_created = False
    try:
        os.symlink(sub / "missing.py", dangling)
    except (OSError, NotImplementedError):
        dangling = None
    else:
        dangling_created = True
        _seed_file(provider, "sub/dangling.py")

    # stale.py is gone from disk; vanished.py is listed by os.walk and vanishes
    # before its metadata lookup; a dangling symlink is listed and fails stat.
    stale.unlink()
    real_os_stat = os.stat

    def failing_os_stat(path, *args, **kwargs):
        if os.fspath(path) == str(vanished):
            raise FileNotFoundError(f"vanished mid-scan: {path}")
        return real_os_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", failing_os_stat)

    expected_deletes = {"sub/stale.py", "sub/vanished.py"}
    if dangling_created:
        expected_deletes.add("sub/dangling.py")

    consumer.submit_event("dir_created", str(sub))
    _wait_until(
        lambda: (
            all(provider.get_file_by_path(key) is None for key in expected_deletes)
            and bool(_text_hits(provider, "keep_after_reconcile_marker"))
        ),
        message="folder reconcile deleted stale rows after missing entries",
    )
    assert provider.get_file_by_path("sub/keep.py") is not None
    assert _text_hits(provider, "keep_after_reconcile_marker")
    assert consumer.status()["last_error"] is None


def test_real_native_delete_paths_returns_actual_deleted_row_count(real_env):
    """PR #831 review issues 10 and 11: delete_paths reports rows actually
    deleted and its LIKE prefix boundary keeps ``sub2`` rows."""
    _root, _db_dir, _config, _services, provider, _start_consumer = real_env
    _seed_file(provider, "alpha.py")
    _seed_file(provider, "sub/one.py")
    _seed_file(provider, "sub/two.py")
    _seed_file(provider, "sub2/three.py")

    with rust_database_handover(provider):
        removed = _native().delete_paths(
            str(provider.db_path),
            ["alpha.py", "missing.py"],
            ["sub/"],
        )

    assert removed == 3
    assert provider.get_file_by_path("alpha.py") is None
    assert provider.get_file_by_path("sub/one.py") is None
    assert provider.get_file_by_path("sub/two.py") is None
    assert provider.get_file_by_path("sub2/three.py") is not None


def test_real_cancelled_delete_only_batch_does_not_report_done(real_env, monkeypatch):
    """PR #831 review issue 10: a delete-only batch with a cancelled token must
    map to ``cancelled`` and leave the rows in place, never ``done``."""
    root, _db_dir, config, services, provider, _start_consumer = real_env
    _seed_file(provider, "sub/cancelled.py")
    captured = _install_capturing_native(monkeypatch)
    consumer = RustRealtimeConsumer(
        services=services,
        config=config,
        project_root=root,
    )
    consumer.start()
    token = _native().PipelineCancellationToken()
    token.cancel()

    outcome = captured["runner"](
        {
            "files_to_change": [],
            "files_to_delete": ["sub/cancelled.py"],
            "cancellation_token": token,
        }
    )

    assert outcome == "cancelled"
    assert provider.get_file_by_path("sub/cancelled.py") is not None
    assert consumer.status()["state"] != "releasing"


@pytest.mark.asyncio
async def test_bulk_run_core_regression_matches_python_chunking(tmp_path: Path):
    from chunkhound.pipeline_bridge import run_rust_pipeline

    root, db_dir, config = _make_config(tmp_path)
    source = root / "bulk_mod.py"
    _write(
        source,
        "def bulk_alpha():\n    return 1\n\ndef bulk_beta():\n    return 2\n",
    )
    db_path = db_dir / "chunks.db"

    first = await run_rust_pipeline(
        [(source, None)],
        db_path=db_path,
        project_root=root,
        cleanup_scope=None,
        force_reindex=False,
        skip_embeddings=True,
        config=config,
    )
    assert first["errors"] == []
    assert first["total_files"] == 1
    assert first["total_chunks"] > 0

    # Inspect the bulk result through the Python provider and compare its chunk
    # set to the Python realtime indexing path on a separate DB.
    bulk_services = create_services(db_dir, config)
    bulk_provider = bulk_services.provider
    bulk_provider.connect()
    try:
        row = bulk_provider.get_file_by_path(str(source))
        assert row is not None
        bulk_chunks = bulk_provider.get_chunks_by_file_id(row["id"], as_model=False)
        assert len(bulk_chunks) == first["total_chunks"]
        assert bulk_provider.search_text("bulk_alpha")
    finally:
        bulk_provider.disconnect()

    python_db_dir = tmp_path / "python_db"
    python_db_dir.mkdir()
    python_db = python_db_dir / "chunks.db"
    python_provider = DuckDBProvider(db_path=python_db, base_directory=root)
    python_provider.connect()
    try:
        coordinator = IndexingCoordinator(python_provider, root)
        processed = await coordinator.process_file(source, skip_embeddings=True)
        python_chunks = python_provider.get_chunks_by_file_id(
            processed["file_id"], as_model=False
        )
        assert len(python_chunks) == len(bulk_chunks)
        assert sorted(c["code"] for c in python_chunks) == sorted(
            c["code"] for c in bulk_chunks
        )
    finally:
        python_provider.disconnect()

    # A no-change incremental rerun is a no-op on the shared run core.
    second = await run_rust_pipeline(
        [(source, None)],
        db_path=db_path,
        project_root=root,
        cleanup_scope=None,
        force_reindex=False,
        skip_embeddings=True,
        config=config,
    )
    assert second["errors"] == []
    assert second["total_files"] == 0
    assert second["total_chunks"] == 0
    assert second["files_removed"] == 0


class _Server(MCPServerBase):
    def _register_tools(self) -> None:
        pass

    async def run(self) -> None:
        pass


@pytest.mark.asyncio
async def test_edit_during_startup_scan_is_kept_and_database_stays_readable(
    tmp_path: Path, monkeypatch
):
    """A file saved while the startup scan writes must not cost any edit.

    The scan is paused in its write phase until the realtime batch for the
    saved file is running, so both want the database at the same time.
    """
    root, db_dir, config = _make_config(tmp_path)
    edited = [root / f"edited_{i}.py" for i in range(20)]
    for i, path in enumerate(edited):
        _write(path, f"def original_{i}():\n    return {i}\n")

    first = _Server(config)
    await first.initialize()
    await first._deferred_start_task
    await first._scan_task
    await first.cleanup()

    for i, path in enumerate(edited):
        _write(path, f"def offline_edit_{i}():\n    return {i}\n", advance_mtime=10.0)

    server = _Server(config)
    during_scan = root / "during_scan.py"
    paused = threading.Event()
    batch_started = threading.Event()
    second_release = threading.Event()
    real_note = DuckDBProvider.note_rust_pipeline_progress
    real_release = DuckDBProvider.release_for_rust_pipeline

    def pausing_note(self: DuckDBProvider, phase: str) -> None:
        if phase == "write-data" and not paused.is_set():
            paused.set()
            during_scan.write_text("def saved_during_scan():\n    return 1\n")
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                if server.realtime_indexing.rust_consumer.status()["in_flight"]:
                    batch_started.set()
                    # Long enough for an overlapping release to close the file.
                    second_release.wait(timeout=2.0)
                    break
                time.sleep(0.02)
        real_note(self, phase)

    def recording_release(self: DuckDBProvider) -> None:
        real_release(self)
        if paused.is_set():
            second_release.set()

    monkeypatch.setattr(DuckDBProvider, "note_rust_pipeline_progress", pausing_note)
    monkeypatch.setattr(DuckDBProvider, "release_for_rust_pipeline", recording_release)

    await server.initialize()
    try:
        await server._deferred_start_task
        await server._scan_task
        assert batch_started.is_set(), "no realtime batch ran during the scan"
        provider = server.services.provider
        await _wait_until_async(
            lambda: _text_hits(provider, "saved_during_scan"),
            message="file saved during the scan",
        )
        missing = [
            i for i in range(20) if not _text_hits(provider, f"offline_edit_{i}(")
        ]
        assert missing == []
    finally:
        await server.cleanup()

    with duckdb.connect(str(db_dir / "chunks.db"), read_only=True) as conn:
        columns = conn.execute(
            "SELECT table_name, column_name FROM information_schema.columns"
        ).fetchall()
        assert columns
        for table, column in columns:
            conn.execute(f'SELECT sum(hash("{column}")) FROM "{table}"').fetchone()
