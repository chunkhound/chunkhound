"""Contract: the reported embeddings_generated count must never drop below
what the Rust pipeline actually embedded, even when an unrelated per-file
error triggers the missing-embeddings backfill pass.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from chunkhound.services.directory_indexing_service import DirectoryIndexingService
from tests.contracts.mock_embed import MockEmbeddingProvider


class _FakeCoordinator:
    """Minimal coordinator stub covering only what process_directory() touches
    for a Rust-pipeline run with unrelated file errors."""

    def __init__(self, process_result: dict, backfill_result: dict):
        self.has_embedding_provider = True
        self._process_result = process_result
        self._skip_compaction = True
        self.compact_calls: list[bool] = []
        self.process_directory = AsyncMock(return_value=process_result)
        self.generate_missing_embeddings = AsyncMock(return_value=backfill_result)
        self.clear_compaction_skip = MagicMock(side_effect=self._clear_compaction_skip)

    def _clear_compaction_skip(self) -> None:
        self._skip_compaction = False

    async def compact_database_with_metrics(self) -> dict:
        self.compact_calls.append(self._skip_compaction)
        if self._skip_compaction:
            return {"status": "skipped", "reason": "Rust pipeline owns compaction"}
        return {
            "status": "success",
            "size_before": 10,
            "size_after": 9,
            "reduction_pct": 10.0,
        }


class _FakeConfig:
    class _Indexing:
        include: list[str] = []
        exclude: list[str] = []
        config_file_size_threshold_kb = 512

        def get_effective_config_excludes(self) -> list[str]:
            return self.exclude

    indexing = _Indexing()


@pytest.mark.asyncio
async def test_unrelated_rust_errors_do_not_zero_out_embeddings_count():
    """Rust embedded everything inline (embeddings_generated=N) but reported
    321 unrelated file errors (e.g. permission/parse failures). That triggers
    the backfill pass, which finds nothing missing and returns generated=0.
    The final stat must still reflect Rust's real count, not be clobbered."""
    process_result = {
        "status": "success",
        "pipeline": "rust",
        "files_processed": 260_967,
        "total_chunks": 3_677_386,
        "embeddings_generated": 3_677_386,
        "errors": 321,
        "skipped": 0,
        "skipped_due_to_timeout": [],
        "skipped_unchanged": 0,
        "skipped_filtered": 0,
    }
    backfill_result = {"status": "up_to_date", "generated": 0}

    coordinator = _FakeCoordinator(process_result, backfill_result)
    service = DirectoryIndexingService(coordinator, _FakeConfig())

    stats = await service.process_directory(Path("/does/not/matter"))

    assert stats.embeddings_generated == 3_677_386
    coordinator.generate_missing_embeddings.assert_awaited_once()
    # Backfill found nothing to generate -- the compaction skip (Rust already
    # compacted this run) must NOT be invalidated, or every successful Rust
    # run would pay for a redundant real compaction.
    coordinator.clear_compaction_skip.assert_not_called()


@pytest.mark.asyncio
async def test_backfill_additions_are_added_not_overwritten():
    """When the backfill pass genuinely finds and embeds a few stragglers,
    those should add to Rust's count, not replace it."""
    process_result = {
        "status": "success",
        "pipeline": "rust",
        "files_processed": 100,
        "total_chunks": 1_000,
        "embeddings_generated": 990,
        "errors": 3,
        "skipped": 0,
        "skipped_due_to_timeout": [],
        "skipped_unchanged": 0,
        "skipped_filtered": 0,
    }
    backfill_result = {"status": "success", "generated": 10}

    coordinator = _FakeCoordinator(process_result, backfill_result)
    service = DirectoryIndexingService(coordinator, _FakeConfig())

    stats = await service.process_directory(Path("/does/not/matter"))

    assert stats.embeddings_generated == 1_000
    # Backfill actually wrote new embeddings after Rust's own compaction ran
    # -- those rows were never compacted, so the skip must be cleared so the
    # second compaction boundary runs for real. Regression test for PR #380
    # review finding #4 (stale _skip_compaction silently no-ops here).
    coordinator.clear_compaction_skip.assert_called_once()


@pytest.mark.asyncio
async def test_rust_backfill_that_writes_embeddings_runs_second_compact():
    """Rust already compacted; skip the first DIS boundary, but compact
    after a backfill that actually wrote embedding rows."""
    process_result = {
        "status": "success",
        "pipeline": "rust",
        "files_processed": 100,
        "total_chunks": 1_000,
        "embeddings_generated": 990,
        "errors": 3,
        "skipped": 0,
        "skipped_due_to_timeout": [],
        "skipped_unchanged": 0,
        "skipped_filtered": 0,
    }
    backfill_result = {"status": "success", "generated": 10}

    coordinator = _FakeCoordinator(process_result, backfill_result)
    service = DirectoryIndexingService(coordinator, _FakeConfig())

    stats = await service.process_directory(Path("/does/not/matter"))

    assert coordinator.compact_calls == [True, False]
    assert stats.db_compactions == 1
    coordinator.generate_missing_embeddings.assert_awaited_once()


@pytest.mark.asyncio
async def test_rust_errors_with_empty_backfill_skip_both_compacts():
    """Parse/embed errors that find nothing missing must not compact again."""
    process_result = {
        "status": "success",
        "pipeline": "rust",
        "files_processed": 100,
        "total_chunks": 1_000,
        "embeddings_generated": 1_000,
        "errors": 3,
        "skipped": 0,
        "skipped_due_to_timeout": [],
        "skipped_unchanged": 0,
        "skipped_filtered": 0,
    }
    backfill_result = {"status": "up_to_date", "generated": 0}

    coordinator = _FakeCoordinator(process_result, backfill_result)
    service = DirectoryIndexingService(coordinator, _FakeConfig())

    stats = await service.process_directory(Path("/does/not/matter"))

    assert coordinator.compact_calls == [True, True]
    assert stats.db_compactions == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("realtime_setup", [MockEmbeddingProvider], indirect=True)
async def test_clean_rust_run_still_repairs_chunks_missing_vectors(
    realtime_setup, monkeypatch
):
    """A Rust run that skips every unchanged file still fills the vectors an
    earlier run could not get from the provider."""
    service, root, _, services = realtime_setup
    (root / "unchanged.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    coordinator = services.indexing_coordinator
    indexing = DirectoryIndexingService(coordinator, service.config)

    async def offline(texts):
        raise RuntimeError("provider offline")

    with monkeypatch.context() as outage:
        outage.setattr(coordinator._embedding_provider, "embed", offline)
        await indexing.process_directory(root)
    count_missing = services.embedding_service.count_chunks_missing_embeddings
    chunks = services.provider.execute_query("SELECT id FROM chunks ORDER BY id")
    assert chunks
    assert await count_missing() == len(chunks)

    stats = await indexing.process_directory(root)

    assert (stats.files_processed, stats.files_errors) == (0, 0)
    assert stats.skipped_unchanged == 1
    assert stats.embeddings_generated == len(chunks)
    assert await count_missing() == 0
    assert (
        services.provider.execute_query("SELECT id FROM chunks ORDER BY id") == chunks
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("realtime_setup", [MockEmbeddingProvider], indirect=True)
async def test_standalone_repair_applies_default_excludes_with_custom_ones(
    realtime_setup, monkeypatch
):
    """`chunkhound index` with its own indexing.exclude still keeps the text of
    default-excluded files from the provider."""
    service, root, _, services = realtime_setup
    service.config.indexing.exclude = ["*.log"]
    service.config.indexing.cleanup = False
    coordinator = services.indexing_coordinator
    for path, name in (
        (root / "node_modules" / "stale.py", "excluded_text"),
        (root / "kept.py", "kept_text"),
    ):
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"def {name}():\n    return 1\n", encoding="utf-8")
        await coordinator.process_file(path, skip_embeddings=True)
    provider = coordinator._embedding_provider
    embed = provider.embed
    sent = []

    async def recording_embed(texts):
        sent.extend(texts)
        return await embed(texts)

    monkeypatch.setattr(provider, "embed", recording_embed)
    await DirectoryIndexingService(coordinator, service.config).process_directory(root)

    assert any("kept_text" in text for text in sent)
    assert not any("excluded_text" in text for text in sent)


@pytest.mark.asyncio
async def test_clean_scan_without_provider_skips_embedding_repair():
    coordinator = _FakeCoordinator(
        {"status": "success", "skipped_unchanged": 1},
        {"status": "error", "error": "No embedding provider configured"},
    )
    coordinator.has_embedding_provider = False
    messages = []
    service = DirectoryIndexingService(coordinator, _FakeConfig(), messages.append)

    await service.process_directory(Path("/does/not/matter"))

    assert "Checking for missing embeddings..." not in messages
    coordinator.generate_missing_embeddings.assert_not_awaited()
