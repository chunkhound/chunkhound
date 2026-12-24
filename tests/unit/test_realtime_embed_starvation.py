import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
import voyageai.error

from chunkhound.services.realtime import pipeline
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


async def _wait_for_coverage(service, status, missing=None):
    async def poll():
        while True:
            health = await service.get_health()
            coverage = health["embedding_coverage"]
            if coverage["status"] == status and coverage["missing_chunks"] == missing:
                return health
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(poll(), timeout=5)


@pytest.mark.parametrize("delete_operation", ["delete", "dir_delete"])
async def test_overdue_embed_runs_after_deletes_and_before_changes(
    realtime_setup, monkeypatch, delete_operation
):
    service, root, _, services = realtime_setup
    embedded, deleted = root / "embedded.py", root / "gone" / "deleted.py"
    await _seed_unembedded(services, embedded, "kept_text")
    await _seed_unembedded(services, deleted, "deleted_text")
    deleted.unlink()
    # Indexing an empty directory queues no embed that could hide a second pass.
    newer = root / "newer"
    newer.mkdir()
    sent = _record_provider_calls(services, monkeypatch)
    # The wall clock steps back while the embed waits its full interval.
    now = time.monotonic()
    clock = SimpleNamespace(monotonic=lambda: now, time=time.time)
    monkeypatch.setattr(pipeline, "time", clock)
    await service.add_file(embedded, priority="embed")
    now += service._EMBED_MAX_WAIT_SECONDS
    clock.time = lambda: 0.0
    await service.add_file(newer, priority="dir_index")
    removed = deleted if delete_operation == "delete" else deleted.parent
    await service.add_file(removed, priority=delete_operation)

    completed_paths = []

    def observe(health):
        path = health["pipeline"]["last_processing_completed_path"]
        if path and (not completed_paths or completed_paths[-1] != path):
            completed_paths.append(path)

    service._status_callback = observe
    task = service.process_task = asyncio.create_task(service._process_loop())
    try:
        # Coverage is measured only once every queued entry is handled.
        await _wait_for_coverage(service, "measured", 0)
    finally:
        await asyncio.wait_for(service.stop(), timeout=5)
    assert task.cancelled()
    # stop() reached its trailing cleanup.
    health = await service.get_health()
    assert health["service_state"] == "stopped"
    assert health["pending_mutations"]["total"] == 0
    order = [completed_paths.index(str(path)) for path in (removed, embedded, newer)]
    assert order == sorted(order)
    # The promoted pass also covers its own queue entry.
    assert completed_paths.count(str(embedded)) == 1
    assert len(sent) == 1
    assert "kept_text" in sent[0]
    assert "deleted_text" not in sent[0]


async def test_realtime_repair_sends_no_excluded_text_and_waits_for_a_scan(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    kept = root / "kept.py"
    await _seed_unembedded(services, kept, "kept_text")
    await _seed_unembedded(services, root / "secret.py", "excluded_text")
    service.config.indexing.exclude.append("**/secret.py")
    sent = _record_provider_calls(services, monkeypatch)

    # Until a scan drops stale rows, idle repair only reports the gap.
    service.process_task = asyncio.create_task(service._process_loop())
    await _wait_for_coverage(service, "measured", 1)
    await asyncio.sleep(0.1)
    assert sent == []

    await service.add_file(kept, priority="embed")
    await _wait_for_coverage(service, "measured", 0)
    assert len(sent) == 1
    assert "kept_text" in sent[0]
    assert "excluded_text" not in sent[0]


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
    service.process_task = asyncio.create_task(service._process_loop())
    await _wait_for_coverage(service, "measured", 0)
    assert len(sent) == 3
    assert time.monotonic() - started >= 0.1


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
        service.process_task = asyncio.create_task(service._process_loop())
        await _wait_for_coverage(service, "unavailable")
    finally:
        executor.set_compaction_in_progress(False)
    await _wait_for_coverage(service, "measured", 0)
    assert await services.embedding_service.count_chunks_missing_embeddings() == 0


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
    service.process_task = asyncio.create_task(service._process_loop())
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
    service.process_task = asyncio.create_task(service._process_loop())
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
    service.process_task = asyncio.create_task(service._process_loop())
    await _wait_for_coverage(service, "measured", missing)
    await asyncio.sleep(0.1)
    health = await service.get_health()
    assert attempts == 1
    assert "embedding provider offline" in health["last_warning"]
    assert health["embedding_coverage"]["missing_chunks"] == missing


async def test_failed_promoted_pass_leaves_embed_queued_for_retry(
    realtime_setup,
    monkeypatch,
):
    service, root, _, services = realtime_setup
    path = root / "unembedded.py"
    await _seed_unembedded(services, path)
    query = services.provider.execute_query
    failed = False

    def fail_first_query(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("embedding query unavailable")
        return query(*args, **kwargs)

    monkeypatch.setattr(services.provider, "execute_query", fail_first_query)
    monkeypatch.setattr(service, "_EMBED_MAX_WAIT_SECONDS", 0)
    await service.add_file(path, priority="embed")
    await service.add_file(root / "removed.py", priority="scan")
    service.process_task = asyncio.create_task(service._process_loop())

    # A failed promotion must leave the original entry for normal queue dispatch.
    async def wait_until_idle():
        while (await service.get_health())["embedding_coverage"]["checked_at"] is None:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait_until_idle(), timeout=5)
    health = await service.get_health()
    assert health["embedding_coverage"]["missing_chunks"] == 0
    assert "embedding query unavailable" in health["last_warning"]


async def test_partial_promoted_pass_reports_the_gap_without_processing_errors(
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

    # A partial promotion completes. Only coverage reports the rejected chunk,
    # and idle repair does not send it again.
    fail_next, calls = True, 0
    monkeypatch.setattr(service, "_EMBED_MAX_WAIT_SECONDS", 0)
    monkeypatch.setattr(service, "_EMBED_RETRY_BASE_SECONDS", 0)
    service.request_embedding_coverage_refresh(reconciled=True)
    await service.add_file(first, priority="embed")
    await service.add_file(root / "removed.py", priority="scan")
    service.process_task = asyncio.create_task(service._process_loop())
    await _wait_for_coverage(service, "measured", 1)
    await asyncio.sleep(0.1)
    health = await service.get_health()
    assert calls == 1
    assert health["pipeline"]["processing_error_count"] == 0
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


async def test_runtime_resync_refreshes_coverage_without_file_events(
    realtime_setup, monkeypatch
):
    service, root, _, services = realtime_setup
    server = _daemon_server(service, services, root)
    server._warm_ready_summary_emitted = True
    service.process_task = asyncio.create_task(service._process_loop())
    await _wait_for_coverage(service, "measured", 0)

    (root / "new.py").write_text("def added():\n    return 1\n", encoding="utf-8")
    provider = services.indexing_coordinator._embedding_provider

    async def offline(texts):
        raise RuntimeError("provider offline")

    monkeypatch.setattr(provider, "embed", offline)
    await service.request_resync("realtime_loss_of_sync")
    await asyncio.wait_for(asyncio.shield(service._resync_dispatch_task), timeout=10)
    missing = await services.embedding_service.count_chunks_missing_embeddings()
    assert missing > 0
    await _wait_for_coverage(service, "measured", missing)


@pytest.mark.parametrize("skip_scan", [False, True], ids=["scan", "skip"])
async def test_startup_scan_or_skip_refreshes_coverage_without_a_file_event(
    realtime_setup, monkeypatch, skip_scan
):
    service, root, _, services = realtime_setup
    server = _daemon_server(service, services, root)

    # An embed pass has already closed an earlier gap before the scan runs.
    await _seed_unembedded(services, root / "old.py")
    await service.add_file(root / "old.py", priority="embed")
    service.process_task = asyncio.create_task(service._process_loop())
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
                raise RuntimeError("provider unavailable")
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

    async def wait_for_repair():
        while await services.embedding_service.count_chunks_missing_embeddings():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait_for_repair(), timeout=5)
    await _wait_for_coverage(service, "measured", 0)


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


async def test_failed_coverage_check_publishes_warning(realtime_setup, monkeypatch):
    service, _, _, services = realtime_setup

    def fail_query(*args, **kwargs):
        raise RuntimeError("count unavailable")

    monkeypatch.setattr(services.provider, "execute_query", fail_query)
    service.process_task = asyncio.create_task(service._process_loop())
    health = await _wait_for_coverage(service, "error")
    assert "count unavailable" in health["last_warning"]
