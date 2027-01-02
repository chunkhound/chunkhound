import asyncio
import itertools
import time
from pathlib import Path

import httpx
import openai
import pytest
import voyageai.error

from chunkhound.services.realtime import rust_consumer
from tests.contracts.mock_embed import MockEmbeddingProvider

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.parametrize("realtime_setup", [MockEmbeddingProvider], indirect=True),
]


async def _seed_unembedded(services, path: Path, name: str = "initial"):
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"def {name}():\n    return 1\n", encoding="utf-8")
    await services.indexing_coordinator.process_file(path, skip_embeddings=True)
    assert await services.embedding_service.count_chunks_missing_embeddings() > 0


def _record_provider_calls(services, monkeypatch, failures=()):
    """The text of each provider call. Each failure is raised once, in order."""
    provider = services.indexing_coordinator._embedding_provider
    embed = provider.embed
    sent, pending = [], list(failures)

    async def recording_embed(texts):
        sent.append("\n".join(texts))
        if pending:
            raise pending.pop(0)
        return await embed(texts)

    monkeypatch.setattr(provider, "embed", recording_embed)
    return sent


class _Clock:
    """The service's clock, which a test can move forward."""

    def __init__(self, service):
        self._ahead = 0.0
        service.now = self

    def __call__(self):
        return time.monotonic() + self._ahead

    def advance(self, seconds):
        self._ahead += seconds


def _skip_every_wait(service):
    """Make each wait of the service end at once: every clock reading is later."""
    service.now = itertools.count(step=1000.0).__next__


def _start_consumer(service):
    """Run the Rust consumer without a filesystem watcher."""
    service._realtime_loop = asyncio.get_running_loop()
    service.start_rust_consumer()


async def _wait_for_calls(sent, count):
    async def poll():
        while len(sent) < count:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout=20)


async def _wait_for_coverage(service, status, missing=None):
    async def poll():
        while True:
            health = await service.get_health()
            coverage = health["embedding_coverage"]
            if coverage["status"] == status and coverage["missing_chunks"] == missing:
                return health
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(poll(), timeout=20)


async def _wait_until_idle(service):
    """Wait until no pass runs and the coverage it left has been measured."""

    async def poll():
        while service._coverage_dirty or service._repair_wake.is_set():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout=20)


async def test_realtime_repair_sends_no_excluded_text_and_waits_for_a_scan(
    realtime_setup, monkeypatch
):
    service, root, base, services = realtime_setup
    # Index paths are relative to the database's base, not to the watched folder.
    service.watch_path = root
    await _seed_unembedded(services, root / "stored.py", "stored_text")
    # The watcher and the scan apply this pattern to a top-level folder as well.
    await _seed_unembedded(services, base / "private" / "cached.py", "excluded_text")
    service.config.indexing.exclude.append("**/private/**")
    sent = _record_provider_calls(services, monkeypatch)

    # Until a scan drops stale rows, only what the watcher indexed is sent.
    _start_consumer(service)
    service._start_embedding_repair()
    await _wait_for_coverage(service, "measured", 1)
    edited = root / "edited.py"
    edited.write_text("def edited_text():\n    return 1\n", encoding="utf-8")
    assert service.submit_producer_event("created", edited)
    await _wait_for_calls(sent, 1)
    await _wait_for_coverage(service, "measured", 1)
    await asyncio.sleep(0.1)
    assert len(sent) == 1
    assert "edited_text" in sent[0]
    assert "stored_text" not in sent[0]

    service.request_embedding_coverage_refresh(reconciled=True)
    await _wait_for_coverage(service, "measured", 0)
    assert len(sent) == 2
    assert "stored_text" in sent[1]
    assert "excluded_text" not in "".join(sent)


async def test_failed_edit_withholds_the_previous_text(realtime_setup, monkeypatch):
    service, root, _, services = realtime_setup
    edited = root / "edited.py"
    edited.write_text("def old_text():\n    return 1\n", encoding="utf-8")
    sent = _record_provider_calls(services, monkeypatch, [ValueError("rejected")])
    _start_consumer(service)
    service._start_embedding_repair()
    assert service.submit_producer_event("created", edited)
    await _wait_for_calls(sent, 1)
    await _wait_until_idle(service)
    assert "old_text" in sent[0]

    run_pipeline = rust_consumer.run_rust_pipeline_sync
    embeddings = services.embedding_service
    count = embeddings.count_chunks_missing_embeddings
    counts = 0

    def fail_edited(files, **kwargs):
        if edited in [path for path, _ in files]:
            raise RuntimeError("permission denied")
        return run_pipeline(files, **kwargs)

    async def recorded_count(*args):
        nonlocal counts
        counts += 1
        return await count(*args)

    monkeypatch.setattr(rust_consumer, "run_rust_pipeline_sync", fail_edited)
    monkeypatch.setattr(embeddings, "count_chunks_missing_embeddings", recorded_count)
    service.reset_file_tracking(edited)
    assert service.submit_producer_event("modified", edited)
    indexed = await service.wait_for_file_indexed(edited, timeout=20)
    # An edit that changed no rows does not start a count over the whole index.
    await asyncio.sleep(0.1)
    assert counts == 0

    # A real write releases the rejection and forces a pass over both files.
    other = root / "other.py"
    other.write_text("def other_text():\n    return 3\n", encoding="utf-8")
    assert service.submit_producer_event("created", other)
    await _wait_for_calls(sent, 2)
    assert "other_text" in sent[1]
    assert "old_text" not in sent[1]
    assert not indexed


async def test_watcher_retry_before_first_successful_scan(realtime_setup, monkeypatch):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "stored.py", "stored_text")
    edited = root / "edited.py"
    edited.write_text("def edited_text():\n    return 1\n", encoding="utf-8")
    sent = _record_provider_calls(services, monkeypatch, [ConnectionError("outage")])
    clock = _Clock(service)
    _start_consumer(service)
    service._start_embedding_repair()
    assert service.submit_producer_event("created", edited)
    await _wait_for_calls(sent, 1)
    await _wait_until_idle(service)
    clock.advance(5)
    service.request_embedding_coverage_refresh(reconciled=False)
    await _wait_for_coverage(service, "measured", 1)
    assert len(sent) == 2
    assert all("edited_text" in text and "stored_text" not in text for text in sent)
    assert await services.embedding_service.count_chunks_missing_embeddings() == 1


async def test_provider_retry_runs_when_due_and_a_later_outage_starts_at_five_seconds(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    clock = _Clock(service)
    gone, new = root / "gone.py", root / "new.py"
    await _seed_unembedded(services, gone)
    embeddings = services.embedding_service
    count = embeddings.count_chunks_missing_embeddings
    counting, release = asyncio.Event(), asyncio.Event()
    counts = []

    async def held_count(*args):
        counting.set()
        await release.wait()
        counts.append(await count(*args))
        return counts[-1]

    monkeypatch.setattr(embeddings, "count_chunks_missing_embeddings", held_count)
    failures = [ConnectionError("outage") for _ in range(3)]
    sent = _record_provider_calls(services, monkeypatch, failures)
    _start_consumer(service)
    service._start_embedding_repair()
    await asyncio.wait_for(counting.wait(), timeout=5)
    # A scan repair fails and plans its retry while the worker still counts.
    result = await service.repair_after_scan()
    assert len(result["retryable"]) == 1
    clock.advance(5)
    release.set()
    await _wait_for_calls(sent, 2)

    # The file is deleted before its second retry, so no pass ends the outage.
    gone.unlink()
    assert service.submit_producer_event("deleted", gone)
    await _wait_for_coverage(service, "measured", 0)
    clock.advance(10)
    counts.clear()
    service.request_embedding_coverage_refresh(reconciled=False)
    await _wait_for_calls(counts, 1)

    new.write_text("def new():\n    return 1\n", encoding="utf-8")
    assert service.submit_producer_event("created", new)
    await _wait_for_calls(sent, 3)
    await _wait_until_idle(service)
    clock.advance(5)
    service.request_embedding_coverage_refresh(reconciled=False)
    await _wait_for_calls(sent, 4)
    await _wait_for_coverage(service, "measured", 0)


@pytest.mark.parametrize("trigger", ["scan", "resync"])
async def test_scan_and_resync_repair_skip_files_with_an_unapplied_delete(
    realtime_setup, monkeypatch, trigger
):
    service, root, _, services = realtime_setup
    server = _daemon_server(service, services, root)
    service.watch_path = root
    deleted = root / "deleted.py"
    await _seed_unembedded(services, root / "kept.py", "kept_text")
    await _seed_unembedded(services, deleted, "deleted_text")
    sent = _record_provider_calls(services, monkeypatch)
    process_directory = services.indexing_coordinator.process_directory

    async def delete_once_scanned(*args, **kwargs):
        result = await process_directory(*args, **kwargs)
        deleted.unlink()
        assert service.submit_producer_event("deleted", deleted)
        return result

    monkeypatch.setattr(
        services.indexing_coordinator, "process_directory", delete_once_scanned
    )
    _start_consumer(service)
    if trigger == "scan":
        await server._run_directory_scan(root, trigger="initial")
    else:
        await _fresh_instance_resync(service)
    service._start_embedding_repair()
    await _wait_for_coverage(service, "measured", 0)
    assert len(sent) == 1
    assert "kept_text" in sent[0]
    assert "deleted_text" not in sent[0]


async def test_temporary_provider_failures_are_retried_without_a_file_event(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "late.py")
    offline = openai.APIConnectionError(request=httpx.Request("POST", "http://test"))
    # The Voyage provider wraps the SDK error.
    overloaded = RuntimeError("Voyage AI request failed")
    overloaded.__cause__ = voyageai.error.ServerError("overloaded")
    sent = _record_provider_calls(services, monkeypatch, [offline, overloaded])
    monkeypatch.setattr(service, "_EMBED_RETRY_BASE_SECONDS", 0.05)

    service.request_embedding_coverage_refresh(reconciled=True)
    started = time.monotonic()
    service._start_embedding_repair()
    await _wait_for_coverage(service, "measured", 0)
    assert len(sent) == 3
    assert time.monotonic() - started >= 0.1


async def test_rejected_chunk_is_not_resent_with_a_temporary_failure(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "bad.py", "bad_input")
    await _seed_unembedded(services, root / "slow.py", "slow_input")
    provider = services.indexing_coordinator._embedding_provider
    failures = [ValueError("input rejected"), ConnectionError("temporary outage")]
    sent = _record_provider_calls(services, monkeypatch, failures)
    monkeypatch.setattr(provider, "get_max_documents_per_batch", lambda: 1)
    monkeypatch.setattr(service, "_EMBED_RETRY_BASE_SECONDS", 0.05)

    service.request_embedding_coverage_refresh(reconciled=True)
    service._start_embedding_repair()
    # The rejected chunk stays reported as missing.
    await _wait_for_coverage(service, "measured", 1)
    await asyncio.sleep(0.1)
    assert ["bad_input" in text for text in sent] == [True, False, False]


async def test_writes_during_an_outage_share_one_attempt_and_one_retry_time(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    clock = _Clock(service)
    failures = [ConnectionError("temporary outage")]
    sent = _record_provider_calls(services, monkeypatch, failures)
    service.request_embedding_coverage_refresh(reconciled=True)

    async def write(name):
        path = root / f"{name}.py"
        path.write_text(f"def {name}():\n    return 1\n", encoding="utf-8")
        assert service.submit_producer_event("created", path)

    _start_consumer(service)
    for name in ("first", "second", "third"):
        await write(name)
    service._start_embedding_repair()
    await _wait_for_coverage(service, "measured", 3)
    await asyncio.sleep(0.1)
    assert len(sent) == 1

    # A later write is sent at once, without the chunks that wait for the retry.
    await write("later")
    await _wait_for_calls(sent, 2)
    await _wait_for_coverage(service, "measured", 3)
    assert len(sent) == 2
    assert "later" in sent[1]
    assert "first" not in sent[1]


async def test_busy_database_is_measured_again_without_queued_work(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "unembedded.py")
    monkeypatch.setattr(service, "_COVERAGE_RETRY_SECONDS", 0.01)
    executor = services.provider._executor
    service.request_embedding_coverage_refresh(reconciled=True)
    executor.set_compaction_in_progress(True)
    try:
        service._start_embedding_repair()
        await _wait_for_coverage(service, "unavailable")
    finally:
        executor.set_compaction_in_progress(False)
    await _wait_for_coverage(service, "measured", 0)
    assert await services.embedding_service.count_chunks_missing_embeddings() == 0


async def test_pass_blocked_by_a_busy_database_is_repeated(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "contended.py")
    sent = _record_provider_calls(services, monkeypatch)
    executor = services.provider._executor
    coordinator = services.indexing_coordinator
    generate = coordinator.generate_missing_embeddings
    passes = 0

    async def generate_under_brief_hold(**kwargs):
        nonlocal passes
        passes += 1
        executor.set_compaction_in_progress(passes == 1)
        try:
            return await generate(**kwargs)
        finally:
            executor.set_compaction_in_progress(False)

    monkeypatch.setattr(
        coordinator, "generate_missing_embeddings", generate_under_brief_hold
    )
    service.request_embedding_coverage_refresh(reconciled=True)
    service._start_embedding_repair()
    await _wait_for_coverage(service, "measured", 0)
    assert (passes, len(sent)) == (2, 1)


async def test_stop_ends_a_repair_task_that_was_just_asked_to_measure(
    realtime_setup,
):
    service, *_ = realtime_setup
    service._start_embedding_repair()
    await _wait_for_coverage(service, "measured", 0)
    await _wait_until_idle(service)
    # Both reach the waiting task in the same turn of the loop. No wait_for
    # here: its timeout would cancel the repair task a second time.
    stopping = asyncio.create_task(service.stop())
    service.request_embedding_coverage_refresh(reconciled=False)
    done, _ = await asyncio.wait({stopping}, timeout=5)
    assert done


async def test_restart_measures_coverage_again(realtime_setup):
    service, root, temp_dir, services = realtime_setup
    await service.start(root)
    await _wait_for_coverage(service, "measured", 0)
    await service.stop()

    # Outside the watched directory, so no file event can report it.
    await _seed_unembedded(services, temp_dir / "while_stopped.py")
    await service.start(root)
    await _wait_for_coverage(service, "measured", 1)
    service.request_embedding_coverage_refresh(reconciled=True)
    await _wait_for_coverage(service, "measured", 0)


async def test_idle_server_repairs_chunks_missing_vectors_and_reports_coverage(
    realtime_setup,
):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "unembedded.py")
    health = await service.get_health()
    assert health["embedding_coverage"]["status"] == "not_measured"
    service.request_embedding_coverage_refresh(reconciled=True)
    service._start_embedding_repair()
    health = await _wait_for_coverage(service, "measured", 0)
    assert health["embedding_coverage"]["checked_at"] is not None
    assert await services.embedding_service.count_chunks_missing_embeddings() == 0


async def test_refresh_during_embed_repairs_chunks_written_after_selection(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "first.py")
    provider = services.indexing_coordinator._embedding_provider
    embed = provider.embed
    started, release = asyncio.Event(), asyncio.Event()

    async def held_embed(texts):
        started.set()
        await release.wait()
        return await embed(texts)

    monkeypatch.setattr(provider, "embed", held_embed)
    service.request_embedding_coverage_refresh(reconciled=True)
    service._start_embedding_repair()
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await _seed_unembedded(services, root / "second.py")
        service.request_embedding_coverage_refresh(reconciled=True)
    finally:
        release.set()

    await _wait_for_coverage(service, "measured", 0)
    assert await services.embedding_service.count_chunks_missing_embeddings() == 0


async def test_chunks_an_embed_pass_cannot_fix_are_reported_not_retried_in_a_loop(
    realtime_setup,
    monkeypatch,
):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "unembedded.py")
    missing = await services.embedding_service.count_chunks_missing_embeddings()
    attempts = 0

    async def failed_pass(**_):
        nonlocal attempts
        attempts += 1
        return {
            "status": "error",
            "error": "embedding provider offline",
            "generated": 0,
        }

    monkeypatch.setattr(
        services.indexing_coordinator, "generate_missing_embeddings", failed_pass
    )
    service.request_embedding_coverage_refresh(reconciled=True)
    service._start_embedding_repair()
    await _wait_for_coverage(service, "measured", missing)
    await asyncio.sleep(0.1)
    health = await service.get_health()
    assert attempts == 1
    assert "embedding provider offline" in health["last_warning"]
    assert health["embedding_coverage"]["missing_chunks"] == missing


async def test_partial_pass_reports_the_gap_without_a_warning(
    realtime_setup,
    monkeypatch,
):
    service, root, _, services = realtime_setup
    first, second = root / "first.py", root / "second.py"
    await _seed_unembedded(services, first)
    await _seed_unembedded(services, second)
    total = await services.embedding_service.count_chunks_missing_embeddings()
    assert total >= 2

    provider = services.indexing_coordinator._embedding_provider
    embed = provider.embed
    calls = 0
    fail_next = True

    async def fail_once(texts):
        nonlocal calls, fail_next
        calls += 1
        if fail_next:
            fail_next = False
            raise RuntimeError("input rejected")
        return await embed(texts)

    monkeypatch.setattr(provider, "embed", fail_once)
    monkeypatch.setattr(provider, "get_max_documents_per_batch", lambda: 1)

    # The repair entry point used by `chunkhound index` and realtime.
    result = await services.indexing_coordinator.generate_missing_embeddings()
    assert result["status"] == "partial"
    assert (result["generated"], result["failed"]) == (total - 1, 1)
    assert await services.embedding_service.count_chunks_missing_embeddings() == 1

    # A partial pass completes. Only coverage reports the rejected chunk,
    # and idle repair does not send it again.
    fail_next, calls = True, 0
    service.request_embedding_coverage_refresh(reconciled=True)
    service._start_embedding_repair()
    await _wait_for_coverage(service, "measured", 1)
    await asyncio.sleep(0.1)
    health = await service.get_health()
    assert calls == 1
    assert health["last_warning"] is None
    assert await services.embedding_service.count_chunks_missing_embeddings() == 1


def _daemon_server(service, services, root):
    """An MCP server wired to the realtime service as a daemon start wires it."""
    from chunkhound.mcp_server.base import MCPServerBase

    class _Server(MCPServerBase):
        def _register_tools(self) -> None:
            pass

        async def run(self) -> None:
            pass

        def _realtime_startup_mode(self) -> str:
            # Only a daemon start reuses a fresh-instance resync as its scan.
            return "daemon"

    server = _Server(config=service.config)
    server.services = services
    server.realtime_indexing = service
    server._scan_target_path = root
    # What initialize() and the daemon publish record before the initial scan.
    server._warm_ready_started_monotonic = time.monotonic()
    server._startup_publish_complete.set()
    service._resync_callback = server._request_realtime_resync
    return server


async def _fresh_instance_resync(service):
    await service.request_resync(
        "realtime_loss_of_sync", {"loss_of_sync_reason": "fresh_instance"}
    )
    await asyncio.wait_for(asyncio.shield(service._resync_dispatch_task), timeout=10)
    return await service.get_health()


async def test_unchanged_resync_preserves_rejections(realtime_setup, monkeypatch):
    service, root, _, services = realtime_setup
    _daemon_server(service, services, root)
    await _seed_unembedded(services, root / "bad.py", "bad_input")
    sent = _record_provider_calls(services, monkeypatch, [ValueError("rejected")])
    monkeypatch.setattr(service, "_RESYNC_DEBOUNCE_SECONDS", 0.01)
    for count in (1, 2):
        resync = (await _fresh_instance_resync(service))["resync"]
        assert (resync["performed_count"], resync["last_error"]) == (count, None)
    assert len(sent) == 1
    assert "bad_input" in sent[0]

    (root / "new.py").write_text("def added():\n    return 1\n", encoding="utf-8")
    await _fresh_instance_resync(service)
    assert any("bad_input" in text for text in sent[1:])


async def test_runtime_resync_refreshes_coverage_without_file_events(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    server = _daemon_server(service, services, root)
    server._warm_ready_summary_emitted = True
    service._start_embedding_repair()
    await _wait_for_coverage(service, "measured", 0)

    (root / "new.py").write_text("def added():\n    return 1\n", encoding="utf-8")
    failures = [RuntimeError("input rejected"), RuntimeError("sent again")]
    sent = _record_provider_calls(services, monkeypatch, failures)
    await service.request_resync("realtime_loss_of_sync")
    await asyncio.wait_for(asyncio.shield(service._resync_dispatch_task), timeout=10)
    missing = await services.embedding_service.count_chunks_missing_embeddings()
    assert missing > 0
    await _wait_for_coverage(service, "measured", missing)
    # Idle repair does not repeat the attempt the resync just made.
    await asyncio.sleep(0.1)
    assert len(sent) == 1


@pytest.mark.parametrize("skip_scan", [False, True], ids=["scan", "skip"])
async def test_startup_scan_or_skip_refreshes_coverage_without_a_file_event(
    realtime_setup, monkeypatch, skip_scan
):
    service, root, _, services = realtime_setup
    server = _daemon_server(service, services, root)
    clock = _Clock(service)

    # The watcher has already indexed and embedded a file before the scan runs.
    old = root / "old.py"
    old.write_text("def old():\n    return 1\n", encoding="utf-8")
    _start_consumer(service)
    service._start_embedding_repair()
    assert service.submit_producer_event("created", old)
    assert await service.wait_for_file_indexed(old, timeout=20)
    await _wait_for_coverage(service, "measured", 0)

    scanned = root / "scanned.py"
    scanned.write_text("def scanned():\n    return 1\n", encoding="utf-8")
    if skip_scan:
        # A successful fresh-instance reconciliation indexes it; startup reuses it.
        resync = (await _fresh_instance_resync(service))["resync"]
        assert (resync["performed_count"], resync["last_error"]) == (1, None)
    else:
        # The provider is unavailable while the scan runs, so it leaves a gap.
        provider = services.indexing_coordinator._embedding_provider
        embed = provider.embed

        async def down_during_scan(texts):
            if server._scan_progress["is_scanning"]:
                rejected.append(len(texts))
                raise ConnectionError("provider unavailable")
            return await embed(texts)

        monkeypatch.setattr(provider, "embed", down_during_scan)

    rejected: list[int] = []
    service.monitoring_ready.set()
    monitoring_task = asyncio.get_running_loop().create_future()
    try:
        await server._coordinated_initial_scan(root, monitoring_task)
    finally:
        monitoring_task.cancel()

    # The skip path really skipped; the scan path really scanned and left a gap.
    skipped = server._warm_ready_initial_scan_skipped_monotonic is not None
    assert skipped == skip_scan
    assert bool(rejected) != skip_scan

    count_missing = services.embedding_service.count_chunks_missing_embeddings
    missing = await count_missing()
    assert bool(missing) != skip_scan
    await _wait_for_coverage(service, "measured", missing)
    # The retry the scan planned comes due.
    clock.advance(5)
    service.request_embedding_coverage_refresh(reconciled=False)
    await _wait_for_coverage(service, "measured", 0)
    assert await count_missing() == 0


async def test_partial_embeddings_allow_fresh_instance_resync_to_replace_scan(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    server = _daemon_server(service, services, root)
    (root / "unembedded.py").write_text("def f():\n    return 1\n", encoding="utf-8")

    async def offline(texts):
        raise RuntimeError("provider offline")

    provider = services.indexing_coordinator._embedding_provider
    monkeypatch.setattr(provider, "embed", offline)

    health = await _fresh_instance_resync(service)
    resync = health["resync"]
    assert resync["last_error"] is None
    assert resync["needs_resync"] is False
    assert resync["performed_count"] == 1
    assert resync["last_completed_at"] is not None
    assert health["service_state"] != "degraded"
    assert server._should_skip_initial_scan_for_startup_fresh_instance()
    assert await services.embedding_service.count_chunks_missing_embeddings() > 0


async def test_failed_coverage_check_publishes_warning_and_is_repeated(realtime_setup, monkeypatch):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "unembedded.py")
    _skip_every_wait(service)
    embeddings = services.embedding_service
    count = embeddings.count_chunks_missing_embeddings
    failures = [RuntimeError("count unavailable")]

    async def fail_once(*args):
        if failures:
            raise failures.pop()
        return await count(*args)

    monkeypatch.setattr(embeddings, "count_chunks_missing_embeddings", fail_once)
    statuses = []
    service._status_callback = lambda health: statuses.append(
        health["embedding_coverage"]["status"]
    )
    service.request_embedding_coverage_refresh(reconciled=True)
    service._start_embedding_repair()
    # No other work arrives, so the idle timer measures and repairs again.
    health = await _wait_for_coverage(service, "measured", 0)
    assert "error" in statuses
    assert "count unavailable" in health["last_warning"]
