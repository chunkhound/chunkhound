import asyncio
from pathlib import Path

import pytest

from tests.contracts.mock_embed import MockEmbeddingProvider

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.parametrize("realtime_setup", [MockEmbeddingProvider], indirect=True),
]


async def _seed_unembedded(services, path: Path):
    path.write_text("def initial():\n    return 1\n", encoding="utf-8")
    await services.indexing_coordinator.process_file(path, skip_embeddings=True)
    assert await services.embedding_service.count_chunks_missing_embeddings() > 0


async def _wait_for_coverage(service, status, missing=None):
    async def poll():
        while True:
            health = await service.get_health()
            coverage = health["embedding_coverage"]
            if coverage["status"] == status and coverage["missing_chunks"] == missing:
                return health
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(poll(), timeout=5)


async def test_overdue_embed_runs_ahead_of_queued_changes(realtime_setup, monkeypatch):
    service, root, _, services = realtime_setup
    embedded, changed = root / "embedded.py", root / "changed.py"
    await _seed_unembedded(services, embedded)
    changed.write_text("def changed():\n    return 2\n", encoding="utf-8")
    monkeypatch.setattr(service, "_EMBED_MAX_WAIT_SECONDS", 0)
    await service.add_file(embedded, priority="embed")
    await service.add_file(changed, priority="scan")
    deleted = root / "deleted.py"
    await service.add_file(deleted, priority="delete")

    completed_paths = []
    changed_done = asyncio.Event()

    def observe(health):
        path = health["pipeline"]["last_processing_completed_path"]
        if path and (not completed_paths or completed_paths[-1] != path):
            completed_paths.append(path)
        if path == str(changed):
            changed_done.set()

    service._status_callback = observe
    task = service.process_task = asyncio.create_task(service._process_loop())
    try:
        await asyncio.wait_for(changed_done.wait(), timeout=5)
    finally:
        await service.stop()
    assert task.cancelled()
    assert completed_paths[:3] == [str(deleted), str(embedded), str(changed)]
    rows = services.provider.execute_query(
        "SELECT COUNT(*) AS n FROM embeddings_8 WHERE provider = ? AND model = ?",
        [MockEmbeddingProvider.name, MockEmbeddingProvider.model],
    )
    assert rows[0]["n"] > 0


async def test_idle_server_repairs_chunks_missing_vectors_and_reports_coverage(
    realtime_setup,
):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "unembedded.py")
    health = await service.get_health()
    assert health["embedding_coverage"]["status"] == "not_measured"
    service.process_task = asyncio.create_task(service._process_loop())
    health = await _wait_for_coverage(service, "measured", 0)
    assert health["embedding_coverage"]["checked_at"] is not None
    assert await services.embedding_service.count_chunks_missing_embeddings() == 0


async def test_chunks_an_embed_pass_cannot_fix_are_reported_not_retried_in_a_loop(
    realtime_setup,
    monkeypatch,
):
    service, root, _, services = realtime_setup
    await _seed_unembedded(services, root / "unembedded.py")
    missing = await services.embedding_service.count_chunks_missing_embeddings()
    attempts = 0

    async def failed_pass():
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


async def test_provider_batch_failure_is_reported_and_keeps_promoted_embed(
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
            raise RuntimeError("provider overloaded")
        return await embed(texts)

    monkeypatch.setattr(provider, "embed", fail_once)
    monkeypatch.setattr(provider, "get_max_documents_per_batch", lambda: 1)

    # The repair entry point used by `chunkhound index` and realtime.
    result = await services.indexing_coordinator.generate_missing_embeddings()
    assert result["status"] == "partial"
    assert (result["generated"], result["failed"]) == (total - 1, 1)
    assert await services.embedding_service.count_chunks_missing_embeddings() == 1

    # Realtime: the promoted pass fails once and must keep the embed queued.
    fail_next, calls = True, 0
    monkeypatch.setattr(service, "_EMBED_MAX_WAIT_SECONDS", 0)
    await service.add_file(first, priority="embed")
    await service.add_file(root / "removed.py", priority="scan")
    service.process_task = asyncio.create_task(service._process_loop())
    health = await _wait_for_coverage(service, "measured", 0)
    assert calls == 2
    assert "1 of 1 chunks failed to embed" in health["last_warning"]
    assert await services.embedding_service.count_chunks_missing_embeddings() == 0


async def test_failed_coverage_check_publishes_warning(realtime_setup, monkeypatch):
    service, _, _, services = realtime_setup

    def fail_query(*args, **kwargs):
        raise RuntimeError("count unavailable")

    monkeypatch.setattr(services.provider, "execute_query", fail_query)
    service.process_task = asyncio.create_task(service._process_loop())
    health = await _wait_for_coverage(service, "error")
    assert "count unavailable" in health["last_warning"]
