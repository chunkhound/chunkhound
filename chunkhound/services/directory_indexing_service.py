"""Directory indexing service - extracted from CLI indexer for shared use."""

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from chunkhound.core.diagnostics.batch_metrics import BatchMetricsCollector
from chunkhound.services.embedding_service import best_effort_embedding_result
from chunkhound.services.indexing_coordinator import run_batch_compaction_boundary
from chunkhound.utils.file_patterns import normalize_include_patterns


@dataclass
class IndexingStats:
    """Statistics from directory processing."""

    files_processed: int = 0
    files_skipped: int = 0
    files_errors: int = 0
    chunks_created: int = 0
    embeddings_generated: int = 0
    processing_time: float = 0.0
    cleanup_deleted_files: int = 0
    cleanup_deleted_chunks: int = 0
    errors_encountered: list[str] = field(default_factory=list)
    skipped_due_to_timeout: list[str] = field(default_factory=list)
    skipped_unchanged: int = 0
    skipped_filtered: int = 0
    db_compactions: int = 0
    compaction_ran: bool = False
    compaction_size_before: int | None = None
    compaction_size_after: int | None = None
    compaction_reduction_pct: float | None = None


class DirectoryIndexingError(RuntimeError):
    """Directory processing returned a failed result.

    ``transient`` is True when the indexing pipeline failed because a parse
    worker died; the worker pool has been replaced, so processing
    the directory again can succeed.
    """

    def __init__(self, result: dict[str, Any]):
        """Keep the failed result and whether retrying it can help.

        Args:
            result: The failed result dict from
                IndexingCoordinator.process_directory().
        """
        super().__init__(f"Directory processing failed: {result}")
        self.result = result
        self.transient = bool(result.get("transient"))


class DirectoryIndexingService:
    """
    Complete directory indexing pipeline extracted from CLI indexer.
    Handles file discovery, processing, and embedding generation.
    """

    def __init__(
        self,
        indexing_coordinator: Any,
        config: Any,
        progress_callback: Callable[[str], None] | None = None,
        progress: Any = None,
        metrics_collector: BatchMetricsCollector | None = None,
        repair_embeddings: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        on_index_change: Callable[[], None] | None = None,
    ):
        """Initialize directory indexing service.

        Args:
            indexing_coordinator: Indexing coordinator service
            config: Configuration object
            progress_callback: Optional callback for progress messages
            progress: Optional Rich Progress instance for hierarchical progress display
            metrics_collector: Optional metrics collector for batch diagnostics
            repair_embeddings: Optional replacement for the coordinator's
                missing-embeddings pass. A daemon passes the realtime service's.
            on_index_change: Notify the daemon of writes before either repair path.
        """
        self.indexing_coordinator = indexing_coordinator
        self.config = config
        self.progress_callback = progress_callback or (lambda msg: None)
        self.progress = progress
        self._metrics_collector = metrics_collector
        self._repair_embeddings = repair_embeddings
        self._on_index_change = on_index_change

        # Pass progress to coordinator if it supports it
        if hasattr(self.indexing_coordinator, "progress"):
            self.indexing_coordinator.progress = progress

    async def process_directory(
        self,
        target_path: Path,
        no_embeddings: bool = False,
    ) -> IndexingStats:
        """
        Main processing pipeline - extracted from run.py.

        Args:
            target_path: Directory to process
            no_embeddings: Skip embedding generation

        Returns:
            IndexingStats with processing results
        """
        start_time = time.time()
        stats = IndexingStats()

        try:
            # File pattern resolution (extracted from run.py:61-65)
            include_patterns, exclude_patterns = self._resolve_file_patterns()

            # Directory processing (extracted from run.py:80-82, 253-284)
            self.progress_callback("Discovering files...")
            process_result = await self._process_directory_files(
                target_path, include_patterns, exclude_patterns
            )

            # Update stats from processing result
            self._update_stats_from_process_result(stats, process_result)
            if self._on_index_change and (
                stats.chunks_created or stats.cleanup_deleted_files
            ):
                self._on_index_change()

            # Only compact when actual work was done — avoids a costly
            # no-op compaction on the MCP initial scan path where all
            # files are already indexed and unchanged.
            if stats.files_processed > 0 or stats.chunks_created > 0:
                await self._run_batch_compaction(stats)

            # Rust embeds only files it processes. Repair missing vectors even
            # after a clean scan that skipped every unchanged file.
            if not no_embeddings and self.indexing_coordinator.has_embedding_provider:
                self.progress_callback("Checking for missing embeddings...")
                # Discovery adds the default excludes itself; repair needs them here.
                embed_result = await self._generate_missing_embeddings(
                    self.config.indexing.get_effective_config_excludes()
                )
                generated = embed_result.get("generated", 0)
                stats.embeddings_generated += generated
                if generated > 0:
                    # This retry pass wrote new embeddings after the Rust
                    # run's own internal compaction already ran — those
                    # rows were never compacted, so force the next boundary
                    # below to run for real instead of skipping.
                    self.indexing_coordinator.clear_compaction_skip()

            # Second compaction boundary: needed when embeddings were
            # generated, or when files were processed (but the first
            # compaction may have been skipped).
            if (
                stats.files_processed > 0
                or stats.chunks_created > 0
                or stats.embeddings_generated > 0
            ):
                await self._run_batch_compaction(stats)

            stats.processing_time = time.time() - start_time

        except Exception as e:
            stats.errors_encountered.append(str(e))
            raise

        return stats

    async def _run_batch_compaction(self, stats: IndexingStats) -> None:
        """Run one mandatory batch-compaction boundary."""
        await run_batch_compaction_boundary(self.indexing_coordinator, stats)

    def _resolve_file_patterns(self) -> tuple[list[str], list[str]]:
        """Extracted from run.py:152-175 - file pattern resolution logic."""
        # Use patterns from config. CLI overrides are already applied during
        # config creation.
        include_patterns = list(self.config.indexing.include)
        exclude_patterns = list(self.config.indexing.exclude)

        return include_patterns, exclude_patterns

    async def _process_directory_files(
        self,
        target_path: Path,
        include_patterns: list[str],
        exclude_patterns: list[str],
    ) -> dict[str, Any]:
        """Extracted from run.py:237-284 - directory processing logic."""
        # Normalize patterns using shared utility (prevents double-prefixing)
        processed_patterns: list[str] = normalize_include_patterns(include_patterns)

        # Process directory using indexing coordinator with config threshold
        result = await self.indexing_coordinator.process_directory(
            target_path,
            patterns=processed_patterns,
            exclude_patterns=exclude_patterns,
        )

        if result["status"] not in ["complete", "success", "no_files"]:
            raise DirectoryIndexingError(result)

        return result

    async def _generate_missing_embeddings(
        self, exclude_patterns: list[str]
    ) -> dict[str, Any]:
        """Extracted from run.py:287-312 - embedding generation workflow."""
        embed_result = await best_effort_embedding_result(
            self._repair_embeddings()
            if self._repair_embeddings is not None
            else self.indexing_coordinator.generate_missing_embeddings(
                exclude_patterns=exclude_patterns,
                metrics_collector=self._metrics_collector,
            )
        )

        if embed_result["status"] == "error":
            logger.warning(f"Embedding generation failed: {embed_result}")

        return embed_result

    def _update_stats_from_process_result(
        self, stats: IndexingStats, result: dict[str, Any]
    ) -> None:
        """Update stats from processing result."""
        stats.files_processed = result.get(
            "files_processed", result.get("processed", 0)
        )
        stats.files_skipped = result.get("skipped", 0)
        stats.files_errors = result.get("errors", 0)
        stats.chunks_created = result.get("total_chunks", 0)
        stats.embeddings_generated = result.get("embeddings_generated", 0)
        stats.skipped_due_to_timeout = result.get("skipped_due_to_timeout", [])
        stats.skipped_unchanged = result.get("skipped_unchanged", 0)
        stats.skipped_filtered = result.get("skipped_filtered", 0)

        # Rust owns compaction; only overwrite here when its pipeline actually
        # ran compaction internally (`run_batch_compaction_boundary()`, called
        # later in process_directory(), reports the boundary compaction on
        # `stats`).
        if result.get("compaction_ran"):
            stats.compaction_ran = True
            stats.compaction_size_before = result.get("compaction_size_before")
            stats.compaction_size_after = result.get("compaction_size_after")
            stats.compaction_reduction_pct = result.get("compaction_reduction_pct")

        # Cleanup statistics
        cleanup = result.get("cleanup", {})
        stats.cleanup_deleted_files = cleanup.get("deleted_files", 0)
        stats.cleanup_deleted_chunks = cleanup.get("deleted_chunks", 0)
