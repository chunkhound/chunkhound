from __future__ import annotations

import asyncio
import gc
import os
import random
import stat
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from anyio import CancelScope, move_on_after
from loguru import logger

from chunkhound.core.config.config import Config
from chunkhound.core.utils.path_utils import (
    normalize_path_for_lookup,
    normalize_realtime_path,
)
from chunkhound.providers.database.duckdb_provider import DuckDBTransactionConflictError
from chunkhound.providers.database.serial_executor import (
    DatabaseTemporarilyUnavailableError,
)
from chunkhound.services.indexing_coordinator import DiscoveryResult
from chunkhound.utils.logging_guard import log_if_not_mcp

from .events import (
    RealtimeMutation,
    SimpleEventHandler,
    normalize_file_path,
    watchdog_event_filter,
)


class RealtimePipelineMixin:
    config: Config
    now: Callable[[], float]
    _EMBED_MAX_WAIT_SECONDS: float
    _COVERAGE_RETRY_SECONDS: float
    _EMBED_RETRY_BASE_SECONDS: float
    _EMBED_RETRY_MAX_SECONDS: float
    _pending_mutations: dict[tuple[str, str], RealtimeMutation]
    _idle_wait_scope: CancelScope | None
    _index_generation: int
    _index_reconciled: bool
    _last_promoted_embed_attempt: float | None
    _embedding_coverage: dict[str, Any]
    _coverage_dirty: bool
    _coverage_retry_at: float | None
    _last_embed_generation: int | None
    _chunks_in_flight: set[int]
    _chunks_to_retry: set[int]
    _rejected_chunks: set[int]
    _embed_retry_at: float | None
    _embed_retry_delay: float
    _watcher_indexed: set[Path]
    _unindexed_changes: set[Path]
    _deletes_in_progress: set[tuple[str, str]]
    rust_consumer: Any | None

    def _emit_status_update(self) -> None:
        try:
            if self._status_callback:
                self._status_callback(self._build_health_snapshot())
        except Exception:
            # Status plumbing must never affect runtime behavior.
            pass
    def _record_source_event(self, event_type: str, file_path: Path | str) -> None:
        normalized_path = str(self._normalize_mutation_path(file_path))
        self._last_source_event_at = self._utc_now()
        self._last_source_event_type = event_type
        self._last_source_event_path = normalized_path
        self._track_event_pressure(
            normalized_path,
            event_type=event_type,
            count_event=True,
        )
    def _record_accepted_event(self, event_type: str, file_path: Path | str) -> None:
        normalized_path = str(self._normalize_mutation_path(file_path))
        source_generation = self._advance_source_generation(normalized_path)
        self._refresh_pending_change_generation(normalized_path, source_generation)
        self._last_accepted_event_at = self._utc_now()
        self._last_accepted_event_type = event_type
        self._last_accepted_event_path = normalized_path
        self._track_event_pressure(
            normalized_path,
            event_type=event_type,
            scope="included",
        )
        self._emit_status_update()
    def _record_filtered_event(self, event_type: str, file_path: Path | str) -> None:
        self._filtered_event_count += 1
        self._track_event_pressure(
            file_path,
            event_type=event_type,
            scope="excluded",
        )
        self._emit_filtered_status_update()

    def _emit_filtered_status_update(self) -> None:
        """Publish status for a filtered event at most once per interval.

        A filtered event changes only counters, and filtered events arrive in
        bursts of thousands (an npm install, a junction to node_modules), where
        building and publishing a full snapshot per event cost more than
        filtering the event did. The first event after a quiet interval
        publishes at once; later events in the interval share one trailing
        publish, so the counters the burst's last event left still reach the
        status consumer when the burst ends.

        Runs on the event loop, which owns the counters and event-pressure
        state the snapshot reads. The trailing publish is a transient task, so
        it also runs on the loop, and stop() cancels it with the others.
        """
        if not self._status_callback or self._filtered_status_flush_pending:
            return
        now = time.monotonic()
        wait = (
            self._filtered_status_last_emit
            + self._FILTERED_STATUS_INTERVAL_SECONDS
            - now
        )
        if wait > 0:
            self._filtered_status_flush_pending = True
            self._start_transient_task(self._flush_filtered_status_update(wait))
            return
        self._filtered_status_last_emit = now
        self._emit_status_update()

    async def _flush_filtered_status_update(self, delay: float) -> None:
        """Publish the trailing status update for a burst of filtered events.

        Waits out the rest of the interval, then publishes the counters the
        burst left behind.
        """
        await asyncio.sleep(delay)
        self._filtered_status_flush_pending = False
        self._filtered_status_last_emit = time.monotonic()
        self._emit_status_update()

    def _should_admit_realtime_event(
        self,
        event_type: str,
        file_path: Path,
        should_index: bool,
    ) -> bool:
        if should_index:
            return True
        if event_type != "deleted":
            return False
        try:
            return self.services.provider.get_file_by_path(str(file_path)) is not None
        except DatabaseTemporarilyUnavailableError:
            # Another owner (a Rust realtime batch, the default since M4a, or
            # compaction) currently holds the database, so the lookup cannot
            # answer. Admit the delete anyway: deleting an untracked path is
            # a no-op downstream, whereas dropping it here would leave a
            # stale row orphaned until the next resync.
            return True
        except Exception as error:
            logger.warning(
                f"Realtime delete admission lookup failed for {file_path}: {error}"
            )
            return False
    def _record_translation_error(self) -> None:
        self._translation_error_count += 1
    def _record_duplicate_suppression(
        self, event_type: str, file_path: Path | str
    ) -> None:
        self._suppressed_duplicate_count += 1
        self._track_event_pressure(
            file_path,
            event_type=event_type,
            scope="included",
        )
        self._emit_status_update()
    def _record_processing_started(self, file_path: Path | str) -> None:
        self._active_processing_count += 1
        self._last_processing_started_at = self._utc_now()
        self._last_processing_started_path = str(file_path)
        self._emit_status_update()
    def _record_processing_finished(
        self, file_path: Path | str, *, completed: bool
    ) -> None:
        if completed:
            self._last_processing_completed_at = self._utc_now()
            self._last_processing_completed_path = str(file_path)
        if self._active_processing_count > 0:
            self._active_processing_count -= 1
        self._emit_status_update()
    def _record_processing_error(self) -> None:
        self._processing_error_count += 1
    def _start_transient_task(
        self, awaitable: Awaitable[Any]
    ) -> asyncio.Task[Any]:
        return self._transient_tasks.create_task(awaitable)
    def _normalize_mutation_path(self, file_path: Path | str) -> Path:
        path_obj = Path(file_path)
        base_dir = self.watch_path or getattr(self.config, "target_dir", None)
        return normalize_realtime_path(
            path_obj, base_dir if isinstance(base_dir, Path) else None
        )
    @classmethod
    def _mutation_priority(cls, operation: str) -> int:
        return cls._MUTATION_PRIORITIES.get(
            operation, cls._MUTATION_PRIORITIES["change"]
        )
    @classmethod
    def _normalize_add_priority(cls, priority: str) -> tuple[str, bool]:
        if priority == "change":
            return "change", True
        if priority in {"priority", "scan"}:
            return "scan", False
        if priority == "embed":
            return "embed", False
        if priority in cls._MUTATION_PRIORITIES:
            return priority, False
        return "change", False
    @staticmethod
    def _status_operation(operation: str) -> str:
        if operation == "scan":
            return "change"
        return operation
    def _build_mutation(
        self,
        operation: str,
        file_path: Path | str,
        retry_count: int = 0,
        source_generation: int | None = None,
        first_queued_at: str | None = None,
        queued_monotonic: float | None = None,
    ) -> RealtimeMutation:
        self._next_mutation_id += 1
        return RealtimeMutation(
            mutation_id=self._next_mutation_id,
            operation=operation,
            path=self._normalize_mutation_path(file_path),
            first_queued_at=first_queued_at or self._utc_now(),
            queued_monotonic=(
                self.now() if queued_monotonic is None else queued_monotonic
            ),
            retry_count=retry_count,
            source_generation=source_generation,
        )
    def _advance_source_generation(self, file_path: Path | str) -> int:
        normalized_path = str(self._normalize_mutation_path(file_path))
        self._next_source_generation += 1
        self._latest_source_generation_by_path[normalized_path] = (
            self._next_source_generation
        )
        return self._next_source_generation
    def _current_source_generation(self, file_path: Path | str) -> int | None:
        normalized_path = str(self._normalize_mutation_path(file_path))
        return self._latest_source_generation_by_path.get(normalized_path)
    def _refresh_pending_change_generation(
        self, file_path: Path | str, source_generation: int | None = None
    ) -> None:
        normalized_path = str(self._normalize_mutation_path(file_path))
        current_generation = source_generation
        if current_generation is None:
            current_generation = self._latest_source_generation_by_path.get(
                normalized_path
            )
        if current_generation is None:
            return

        key = ("change", normalized_path)
        existing = self._pending_mutations.get(key)
        if existing is None or existing.source_generation == current_generation:
            return
        self._pending_mutations[key] = replace(
            existing,
            source_generation=current_generation,
        )
    def _mark_coalesced_change(
        self, file_path: Path | str, event_type: str = "modified"
    ) -> None:
        self._refresh_pending_change_generation(file_path)
        self._track_event_pressure(
            file_path,
            event_type=event_type,
            scope="included",
            count_coalesced=True,
        )
    def _reserve_change_follow_up(
        self, file_path: Path | str, source_generation: int | None = None
    ) -> None:
        normalized_path = str(self._normalize_mutation_path(file_path))
        current_generation = source_generation
        if current_generation is None:
            current_generation = self._current_source_generation(normalized_path)
        if current_generation is None:
            return

        existing_generation = self._reserved_follow_up_change_generations.get(
            normalized_path
        )
        if existing_generation is None or current_generation > existing_generation:
            self._reserved_follow_up_change_generations[normalized_path] = (
                current_generation
            )
    def _mutation_for_processing(self, mutation: RealtimeMutation) -> RealtimeMutation:
        if mutation.operation not in {"change", "scan"}:
            return mutation
        current_generation = self._current_source_generation(mutation.path)
        if (
            current_generation is None
            or mutation.source_generation == current_generation
        ):
            return mutation
        return replace(mutation, source_generation=current_generation)
    def _delete_mutation_is_stale(self, mutation: RealtimeMutation) -> bool:
        if mutation.source_generation is None:
            return False

        current_generation = self._current_source_generation(mutation.path)
        return (
            current_generation is not None
            and current_generation > mutation.source_generation
        )
    @staticmethod
    def _pending_mutation_key(mutation: RealtimeMutation) -> tuple[str, str]:
        return (mutation.operation, str(mutation.path))
    def _owns_pending_mutation(self, mutation: RealtimeMutation) -> bool:
        current = self._pending_mutations.get(self._pending_mutation_key(mutation))
        return current is not None and current.mutation_id == mutation.mutation_id
    def _delete_mutation_supersedes_existing(
        self, mutation: RealtimeMutation, existing: RealtimeMutation
    ) -> bool:
        if mutation.operation != "delete" or existing.operation != "delete":
            return False

        incoming_generation = mutation.source_generation
        existing_generation = existing.source_generation

        if incoming_generation is not None and existing_generation is None:
            return True
        if incoming_generation is None:
            return False
        if existing_generation is None:
            return True
        if incoming_generation > existing_generation:
            return True
        if (
            incoming_generation == existing_generation
            and mutation.retry_count < existing.retry_count
        ):
            return True
        return False
    def _register_pending_mutation(self, mutation: RealtimeMutation) -> bool:
        key = self._pending_mutation_key(mutation)
        existing = self._pending_mutations.get(key)
        if existing is not None:
            if self._delete_mutation_supersedes_existing(mutation, existing):
                self._pending_mutations[key] = mutation
                self._debug(
                    "replaced pending delete ownership "
                    f"path={mutation.path} old_generation="
                    f"{existing.source_generation} new_generation="
                    f"{mutation.source_generation}"
                )
                self._emit_status_update()
                return True
            return False

        self._pending_mutations[key] = mutation
        path_key = str(mutation.path)
        self._pending_path_counts[path_key] = (
            self._pending_path_counts.get(path_key, 0) + 1
        )
        self.pending_files.add(mutation.path)
        return True
    def _release_pending_mutation(self, mutation: RealtimeMutation) -> None:
        key = self._pending_mutation_key(mutation)
        current = self._pending_mutations.get(key)
        if current is None or current.mutation_id != mutation.mutation_id:
            return
        self._pending_mutations.pop(key, None)

        path_key = str(mutation.path)
        remaining = self._pending_path_counts.get(path_key, 0) - 1
        if remaining <= 0:
            self._pending_path_counts.pop(path_key, None)
            self.pending_files.discard(mutation.path)
            return
        self._pending_path_counts[path_key] = remaining
    async def _enqueue_mutation(
        self, mutation: RealtimeMutation, *, register: bool = True
    ) -> bool:
        if register and not self._register_pending_mutation(mutation):
            return False
        if not register and not self._owns_pending_mutation(mutation):
            return False

        self._queue_sequence += 1
        await self.file_queue.put(
            (
                self._mutation_priority(mutation.operation),
                self._queue_sequence,
                mutation,
            )
        )
        self._debug(
            "queued "
            f"{mutation.path} operation={mutation.operation} "
            f"retry={mutation.retry_count}"
        )
        self._emit_status_update()
        return True

    def _should_drop_retry(self, mutation: RealtimeMutation) -> bool:
        if not self._owns_pending_mutation(mutation):
            self._debug(
                "dropped superseded realtime retry "
                f"operation={mutation.operation} path={mutation.path} "
                f"source_generation={mutation.source_generation}"
            )
            return True
        if mutation.operation == "delete" and self._delete_mutation_is_stale(mutation):
            self._debug(
                "dropped stale realtime delete retry "
                f"path={mutation.path} source_generation="
                f"{mutation.source_generation}"
            )
            self._release_pending_mutation(mutation)
            self._emit_status_update()
            return True
        return False

    async def _retry_mutation_after_delay(
        self,
        mutation: RealtimeMutation,
        delay_seconds: float,
        *,
        wait_for_release: bool = False,
    ) -> None:
        """Retry after the delay, optionally waiting for the database owner.

        The owner clears its hold flag in finally, so the wait ends on release.
        """
        try:
            await asyncio.sleep(delay_seconds)
            while not self._should_drop_retry(mutation):
                if not wait_for_release or not self._database_held_by_owner():
                    await self._enqueue_mutation(mutation, register=False)
                    return
                await asyncio.sleep(self._HELD_DB_RETRY_DELAY_SECONDS)
        except (asyncio.CancelledError, Exception):
            self._release_pending_mutation(mutation)
            raise

    def _database_held_by_owner(self) -> bool:
        """True while a Rust run or a compaction in this process holds the DB."""
        provider = self.services.provider
        return bool(
            provider.is_rust_pipeline_in_progress()
            or provider.is_compaction_in_progress()
        )

    def _schedule_compaction_retry(
        self, mutation: RealtimeMutation, op_desc: str | None = None
    ) -> bool:
        """Retry realtime work later when compaction temporarily owns the DB."""
        if self._database_held_by_owner():
            parked_mutation = self._build_mutation(
                mutation.operation,
                mutation.path,
                retry_count=mutation.retry_count,
                source_generation=mutation.source_generation,
                first_queued_at=mutation.first_queued_at,
                queued_monotonic=mutation.queued_monotonic,
            )
            if not self._register_pending_mutation(parked_mutation):
                return True
            self._start_transient_task(
                self._retry_mutation_after_delay(
                    parked_mutation, 0, wait_for_release=True
                )
            )
            message = (
                "Waiting for the Rust run or compaction to release the database "
                f"for realtime {op_desc or mutation.operation} on {mutation.path}"
            )
            if op_desc is not None:
                log_if_not_mcp("info", message)
            self._debug(message)
            self._emit_status_update()
            return True

        if mutation.retry_count >= self._MAX_RETRY_BUDGET:
            return False

        retry_mutation = self._build_mutation(
            mutation.operation,
            mutation.path,
            retry_count=mutation.retry_count + 1,
            source_generation=mutation.source_generation,
            first_queued_at=mutation.first_queued_at,
            queued_monotonic=mutation.queued_monotonic,
        )
        if not self._register_pending_mutation(retry_mutation):
            return True

        base = self._RETRY_BASE_DELAY_SECONDS * (
            2**mutation.retry_count
        )
        delay_seconds = base * random.uniform(0.75, 1.25)
        self._start_transient_task(
            self._retry_mutation_after_delay(retry_mutation, delay_seconds)
        )
        if op_desc is not None:
            log_if_not_mcp(
                "info",
                f"Retrying realtime {op_desc} for {mutation.path} "
                f"— database temporarily unavailable "
                f"(attempt {retry_mutation.retry_count}/{self._MAX_RETRY_BUDGET})",
            )
        self._debug(
            "scheduled compaction-busy retry "
            f"operation={retry_mutation.operation} path={retry_mutation.path} "
            f"attempt={retry_mutation.retry_count} after {delay_seconds:.2f}s"
        )
        self._emit_status_update()
        return True

    def _handle_compaction_busy(
        self, mutation: RealtimeMutation, op_desc: str
    ) -> bool:
        """Handle DatabaseTemporarilyUnavailableError for a single mutation.

        Covers both database compaction and a Rust indexing pipeline run —
        both temporarily close the DB connection and raise a subclass of
        DatabaseTemporarilyUnavailableError.

        Returns True if a retry was scheduled (caller should return/continue).
        Returns False if the retry budget is exhausted — error is recorded,
        caller should handle the failure path.
        """
        if self._schedule_compaction_retry(mutation, op_desc):
            return True
        error = DatabaseTemporarilyUnavailableError(
            "Database temporarily unavailable — retry budget exhausted"
        )
        log_if_not_mcp(
            "error", f"Error during {op_desc} for {mutation.path}: {error}"
        )
        self.failed_files.add(str(mutation.path))
        self._record_processing_error()
        self._set_error(f"Error during {op_desc} for {mutation.path}: {error}")
        return False

    def _handle_compaction_busy_batch(
        self,
        mutations: list[RealtimeMutation],
        op_desc: str,
    ) -> tuple[list[RealtimeMutation], list[RealtimeMutation]]:
        """Handle DatabaseTemporarilyUnavailableError for a batch of mutations.

        Covers both database compaction and a Rust indexing pipeline run —
        both temporarily close the DB connection and raise a subclass of
        DatabaseTemporarilyUnavailableError.

        Returns (surviving, exhausted) — surviving mutations have retries
        scheduled, exhausted mutations have errors recorded.
        """
        surviving: list[RealtimeMutation] = []
        exhausted: list[RealtimeMutation] = []

        for mutation in mutations:
            if self._schedule_compaction_retry(mutation):
                surviving.append(mutation)
            else:
                exhausted.append(mutation)

        if surviving:
            log_if_not_mcp(
                "info",
                f"Retrying realtime {op_desc} for "
                f"{len(surviving)} files — database temporarily unavailable",
            )
            self._debug(
                f"retrying {op_desc} — database temporarily unavailable "
                f"count={len(surviving)}"
            )

        if exhausted:
            error = DatabaseTemporarilyUnavailableError(
                "Database temporarily unavailable — retry budget exhausted"
            )
            paths = ", ".join(str(m.path) for m in exhausted[:3])
            log_if_not_mcp(
                "error", f"Error during {op_desc} for {paths}: {error}"
            )
            for mutation in exhausted:
                self.failed_files.add(str(mutation.path))
            self._record_processing_error()
            self._set_error(f"Error during {op_desc} for {paths}: {error}")

        return surviving, exhausted

    def _schedule_delete_retry(
        self,
        mutation: RealtimeMutation,
        *,
        delay_seconds: float | None = None,
    ) -> bool:
        if self._delete_mutation_is_stale(mutation):
            self._debug(
                "skipped stale delete retry scheduling "
                f"path={mutation.path} source_generation={mutation.source_generation}"
            )
            return True

        if mutation.retry_count >= self._MAX_RETRY_BUDGET:
            return False

        retry_mutation = self._build_mutation(
            "delete",
            mutation.path,
            retry_count=mutation.retry_count + 1,
            source_generation=mutation.source_generation,
            first_queued_at=mutation.first_queued_at,
            queued_monotonic=mutation.queued_monotonic,
        )
        if not self._register_pending_mutation(retry_mutation):
            return True

        if delay_seconds is None:
            base = self._RETRY_BASE_DELAY_SECONDS * (
                2**mutation.retry_count
            )
            delay_seconds = base * random.uniform(0.75, 1.25)
        self._start_transient_task(
            self._retry_mutation_after_delay(retry_mutation, delay_seconds)
        )
        self._debug(
            "scheduled delete retry "
            f"{retry_mutation.retry_count} for {retry_mutation.path} "
            f"after {delay_seconds:.2f}s"
        )
        self._emit_status_update()
        return True
    def _prepare_dequeued_mutation(
        self, mutation: RealtimeMutation
    ) -> tuple[RealtimeMutation, bool]:
        mutation = self._mutation_for_processing(mutation)
        owned_when_dequeued = self._owns_pending_mutation(mutation)
        self._release_pending_mutation(mutation)
        if mutation.operation in {"delete", "dir_delete"}:
            self._deletes_in_progress.add(self._pending_mutation_key(mutation))
        return mutation, owned_when_dequeued
    def _collect_delete_batch(
        self,
        mutation: RealtimeMutation,
        *,
        owned_when_dequeued: bool,
    ) -> tuple[
        list[tuple[RealtimeMutation, bool]],
        RealtimeMutation | None,
    ]:
        """Take the deletes queued next, and the first other mutation if any.

        That mutation stays pending until it is dispatched, so a scan or resync
        repair that runs during the deletes still withholds its old text.
        """
        batch = [(mutation, owned_when_dequeued)]
        buffered_mutation: RealtimeMutation | None = None

        while len(batch) < self._DELETE_BATCH_SIZE:
            try:
                _, _, queued_mutation = self.file_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

            if queued_mutation.operation != "delete":
                buffered_mutation = queued_mutation
                break

            batch.append(self._prepare_dequeued_mutation(queued_mutation))

        return batch, buffered_mutation
    async def _queue_follow_up_change(
        self,
        file_path: Path | str,
        *,
        source_generation: int,
        first_queued_at: str | None = None,
    ) -> bool:
        follow_up = self._build_mutation(
            "change",
            file_path,
            source_generation=source_generation,
            first_queued_at=first_queued_at,
        )
        if not self._register_pending_mutation(follow_up):
            self._refresh_pending_change_generation(file_path, source_generation)
            return False
        return await self._enqueue_mutation(follow_up, register=False)
    async def _drain_reserved_follow_up_change(
        self,
        file_path: Path | str,
        *,
        normalized_path: str | None,
        processing_error: Exception | None = None,
    ) -> None:
        if normalized_path is None:
            return

        follow_up_generation = self._reserved_follow_up_change_generations.pop(
            normalized_path,
            None,
        )
        if follow_up_generation is None:
            return

        try:
            await self._queue_follow_up_change(
                file_path,
                source_generation=follow_up_generation,
            )
        except Exception as error:
            self._reserve_change_follow_up(file_path, follow_up_generation)
            if processing_error is not None:
                logger.error(
                    "Failed to requeue reserved follow-up change for "
                    f"{file_path} after processing error {processing_error}: {error}"
                )
                return
            raise
    @staticmethod
    def _overflow_drop_label(drop_count: int) -> str:
        return "event" if drop_count == 1 else "events"
    def _record_event_queue_overflow(
        self, event_type: str, file_path: Path, *, timestamp: str
    ) -> None:
        if self._event_queue_overflow_state == "idle":
            self._event_queue_overflow_state = "reconciling"
            self._event_queue_overflow_burst_count += 1
            self._event_queue_overflow_current_burst_dropped = 1
            self._event_queue_overflow_sample_event_type = event_type
            self._event_queue_overflow_sample_file_path = str(file_path)
            self._event_queue_overflow_last_started_at = timestamp
            message = (
                "Realtime event queue overflow detected; entering reconciliation mode."
            )
            logger.warning(message)
            self._set_warning(message)
            self._start_transient_task(
                self.request_resync(
                    "event_queue_overflow",
                    {
                        "event_type": event_type,
                        "file_path": str(file_path),
                        "drop_reason": "queue_full",
                        "overflow_burst": self._event_queue_overflow_burst_count,
                        "dropped_events": (
                            self._event_queue_overflow_current_burst_dropped
                        ),
                    },
                )
            )
            return

        self._event_queue_overflow_current_burst_dropped += 1

    def _record_inotify_overflow(self) -> None:
        """Resync after watchdog delivers EventsLostEvent.

        Runs on the loop. watchdog 7.1.1 emits one event per scheduled watch
        after it rebuilds that watch, so the count is deliveries, not kernel
        overflow records. Startup schedules one recursive watch. Changes lost
        before the rebuild are found by the scan.
        """
        # An inotify thread can outlive the observer join in _stop_observer.
        if self._stopping or self._service_state in {"stopping", "stopped"}:
            return
        self._inotify_overflow_count += 1
        self._inotify_overflow_last_at = self._utc_now()
        logger.warning("Kernel inotify queue overflowed; requesting a resync")
        self._set_warning("kernel inotify queue overflowed; resyncing")
        self._schedule_loss_of_sync_resync(
            "Watchdog",
            {
                "backend": "watchdog",
                "loss_of_sync_reason": "inotify_queue_overflow",
                "overflow_count": self._inotify_overflow_count,
            },
        )
    def _complete_event_queue_overflow_burst(self, *, success: bool) -> None:
        # With the Rust consumer selected, the core owns the overflow burst
        # state. Complete it here when the resync finishes so its snapshot
        # leaves `reconciling`/`failed` and reports the dropped count.
        rust_consumer = self.rust_consumer
        if rust_consumer is not None:
            snapshot = self._rust_consumer_snapshot() or {}
            overflow = snapshot.get("overflow")
            if isinstance(overflow, dict) and overflow.get("state") not in (
                None,
                "idle",
            ):
                drop_count = max(
                    int(overflow.get("current_burst_dropped", 0) or 0), 1
                )
                try:
                    rust_consumer.complete_overflow_burst(success)
                except Exception as error:  # pragma: no cover - defensive
                    logger.warning(
                        f"Realtime Rust consumer overflow completion failed: {error}"
                    )
                if success:
                    message = (
                        "Realtime event queue overflow recovered after dropping "
                        f"{drop_count} {self._overflow_drop_label(drop_count)}."
                    )
                    logger.info(message)
                    self._set_warning(message)
                else:
                    message = (
                        "Realtime event queue overflow reconciliation failed after "
                        f"dropping {drop_count} "
                        f"{self._overflow_drop_label(drop_count)}."
                    )
                    logger.warning(message)
                    self._set_warning(message)

        if self._event_queue_overflow_state == "idle":
            return

        drop_count = max(self._event_queue_overflow_current_burst_dropped, 1)
        self._event_queue_overflow_last_burst_dropped = drop_count

        if success:
            self._event_queue_overflow_state = "idle"
            self._event_queue_overflow_current_burst_dropped = 0
            self._event_queue_overflow_last_cleared_at = self._utc_now()
            message = (
                "Realtime event queue overflow recovered after dropping "
                f"{drop_count} {self._overflow_drop_label(drop_count)}."
            )
            logger.info(message)
            self._set_warning(message)
            return

        self._event_queue_overflow_state = "failed"
        message = (
            "Realtime event queue overflow reconciliation failed after dropping "
            f"{drop_count} {self._overflow_drop_label(drop_count)}."
        )
        logger.warning(message)
        self._set_warning(message)
    def _handle_queue_result(
        self, event_type: str, file_path: Path, accepted: bool, reason: str | None
    ) -> None:
        """Update loop-owned event-queue bookkeeping (runs on the service loop).

        The watchdog observer thread reaches this through ``forward_to_loop``
        when ``SimpleEventHandler`` uses the native ``submit_callback``; the
        asyncio-queue path invokes it from its own loop callback.
        """
        timestamp = self._utc_now()
        self._event_queue_last_event_type = event_type
        self._event_queue_last_file_path = str(file_path)

        if accepted:
            self._event_queue_accepted += 1
            self._event_queue_last_enqueued_at = timestamp
            self._record_accepted_event(event_type, file_path)
        else:
            self._event_queue_dropped += 1
            self._event_queue_last_reason = reason
            self._event_queue_last_dropped_at = timestamp
            self._track_event_pressure(
                file_path,
                event_type=event_type,
                scope="included",
            )
            if reason == "queue_full":
                # With the Rust consumer selected, its core records the
                # overflow burst and raises the resync request. Starting a
                # second Python resync request here would race the Rust one
                # and, from a producer thread, is not loop-safe.
                if not self._rust_realtime_consumer_enabled():
                    self._record_event_queue_overflow(
                        event_type,
                        file_path,
                        timestamp=timestamp,
                    )
            else:
                self._set_warning(
                    f"realtime event dropped ({reason or 'unknown_reason'})"
                )

        self._emit_status_update()
    async def request_resync(
        self, reason: str, details: dict[str, Any] | None = None
    ) -> bool:
        """Request a debounced backend-neutral reconciliation scan."""
        self._needs_resync = True
        self._resync_request_count += 1
        self._last_resync_reason = reason
        self._last_resync_details = details
        self._last_resync_requested_at = self._utc_now()
        self._last_resync_request_monotonic = time.monotonic()
        self._emit_status_update()

        if self._resync_dispatch_task and not self._resync_dispatch_task.done():
            return False

        self._resync_dispatch_task = self._start_transient_task(
            self._dispatch_resync()
        )
        return True
    def _schedule_loss_of_sync_resync(
        self, source: str, details: dict[str, object] | None
    ) -> None:
        """Request a loss-of-sync resync without blocking the caller.

        Starts a transient task that awaits ``request_resync``; a failure is
        recorded as "<source> resync request failed: <error>" instead of being
        left as an unretrieved task exception.
        """

        async def _dispatch() -> None:
            try:
                await self.request_resync("realtime_loss_of_sync", details)
            except Exception as error:
                self._set_error(f"{source} resync request failed: {error}")

        self._start_transient_task(_dispatch())
    async def _dispatch_resync(self) -> None:
        """Coalesce resync requests and run the callback on the trailing edge."""
        try:
            while True:
                requested_at = self._last_resync_request_monotonic
                await asyncio.sleep(self._RESYNC_DEBOUNCE_SECONDS)
                if requested_at == self._last_resync_request_monotonic:
                    break

            reason = self._last_resync_reason or "unspecified"
            details = self._last_resync_details
            callback = self._resync_callback
            if callback is None:
                self._last_resync_error = "No resync callback configured"
                self._complete_event_queue_overflow_burst(success=False)
                self._set_error(self._last_resync_error)
                return

            self._resync_retry_count = 0
            while True:
                started_request_at = self._last_resync_request_monotonic
                self._resync_in_progress = True
                self._last_resync_started_at = self._utc_now()
                self._last_resync_error = None
                self._emit_status_update()

                scan_raised = False
                try:
                    try:
                        result = await callback(reason, details)
                    except Exception:
                        scan_raised = True
                        raise
                    callback_error = self._resync_callback_error(result)
                    if callback_error is not None:
                        raise RuntimeError(callback_error)
                    self._needs_resync = False
                    self._resync_performed_count += 1
                    self._resync_retry_count = 0
                    self._last_resync_completed_at = self._utc_now()
                    self._complete_event_queue_overflow_burst(success=True)
                    if self._service_state not in {"stopping", "stopped"}:
                        self._clear_resync_error_state()
                except Exception as e:
                    self._last_resync_error = str(e)
                    self._complete_event_queue_overflow_burst(success=False)
                    self._set_error(f"Realtime resync failed: {e}")
                finally:
                    self._resync_in_progress = False
                    self._emit_status_update()

                # A scan that raised (e.g. a failed Rust handover) is
                # retried after a backoff. An error or partial status from the
                # embedding follow-up is not: re-running the scan cannot fix it.
                delays = self._RESYNC_RETRY_DELAYS_SECONDS
                if scan_raised and self._resync_retry_count < len(delays):
                    delay = delays[self._resync_retry_count]
                    self._resync_retry_count += 1
                    self._resync_retry_pending = True
                    self._emit_status_update()
                    try:
                        await asyncio.sleep(delay)
                    finally:
                        self._resync_retry_pending = False
                elif started_request_at == self._last_resync_request_monotonic:
                    break
                # Otherwise a request arrived during the run, failed or not: run it.
                reason = self._last_resync_reason or reason
                details = self._last_resync_details
        finally:
            self._resync_dispatch_task = None
    def _polling_snapshot(
        self, watch_path: Path
    ) -> tuple[dict[Path, tuple[int, int]], int, bool]:
        """Collect a filesystem snapshot off the event loop for polling mode."""
        current_files: dict[Path, tuple[int, int]] = {}
        files_checked = 0
        truncated = False
        simple_handler = SimpleEventHandler(
            None, self.config, None, root_path=watch_path
        )

        rglob_gen = watch_path.rglob("*")
        try:
            for file_path in rglob_gen:
                try:
                    if not file_path.is_file():
                        continue

                    files_checked += 1
                    if simple_handler._should_index(file_path):
                        try:
                            stat_result = file_path.stat()
                        except OSError:
                            continue

                        current_files[file_path] = (
                            stat_result.st_mtime_ns,
                            stat_result.st_size,
                        )

                    if files_checked >= 5000:
                        truncated = True
                        break
                except (OSError, PermissionError):
                    continue
        finally:
            # Guard only the Python 3.14+ Windows case where rglob() can return a
            # map object with no .close() (older Pythons returned a generator
            # supporting explicit close for fd hygiene). Any actual error from
            # calling close() when the attr exists is allowed to propagate so it
            # is handled (and logged) by the existing monitor error loop, exactly
            # as before the 3.14 regression.
            if hasattr(rglob_gen, "close"):
                rglob_gen.close()

        return current_files, files_checked, truncated
    def _collect_supported_files(
        self, dir_path: Path, *, include_incomplete: bool = True
    ) -> DiscoveryResult:
        """Collect supported files in a directory off the event loop.

        Returns a ``DiscoveryResult``: still a plain list for existing callers,
        plus ``incomplete=True`` when any walk/stat/filter error was tolerated.
        Folder reconciliation in the Rust consumer uses that flag to skip
        deletes for a partial scan.

        With ``include_incomplete=False`` the scan is the original ``rglob``
        pass used by the Python indexing path, unchanged: it cannot report
        unreadable subtrees. The Rust folder-reconcile callback keeps the
        default ``True`` and uses the ``os.walk`` pass below, which does.
        """
        simple_handler = SimpleEventHandler(
            None,
            self.config,
            None,
            root_path=self._path_filter_root(dir_path),
        )
        if not include_incomplete:
            supported_files: list[Path] = []
            for file_path in dir_path.rglob("*"):
                try:
                    if file_path.is_file() and simple_handler._should_index(file_path):
                        supported_files.append(file_path)
                except (OSError, PermissionError):
                    continue
            return DiscoveryResult(supported_files)

        supported_files = []
        walk_errors: list[OSError] = []

        def _record_walk_error(error: OSError) -> None:
            # A dangling symlink or an entry that vanishes mid-scan is
            # "not present", not a partial scan: nothing named by it remains,
            # so ignoring it cannot leave an orphaned database row. Any other
            # walk error (permission denied, I/O failure) stays incomplete.
            if isinstance(error, FileNotFoundError):
                return
            walk_errors.append(error)

        try:
            dir_path.stat()
        except FileNotFoundError:
            # The scan root does not exist. That is a complete, empty scan, not
            # an incomplete one, so folder reconciliation still deletes the
            # stale rows left by a delete-then-create or rename race.
            return DiscoveryResult([], incomplete=False)
        except OSError:
            # Any other root error is reported by os.walk through onerror, so
            # the scan is still marked incomplete below.
            pass

        # ``Path.rglob`` silently skips unreadable subdirectories, so a partial
        # listing is indistinguishable from a complete one. ``os.walk`` reports
        # those errors through ``onerror`` (and follows symlinked directories
        # only when asked, matching rglob's default), so completeness is known.
        for current_dir, _dirnames, filenames in os.walk(
            dir_path, onerror=_record_walk_error
        ):
            for filename in filenames:
                file_path = Path(current_dir) / filename
                # ``Path.is_file()`` suppresses OSError and returns False (since
                # Python 3.14, and quietly for permission errors before that),
                # so a failed metadata lookup would look like "not a file" and
                # leave the scan looking complete. ``stat()`` raises: a missing
                # entry (dangling symlink, vanished file) is not present and is
                # skipped; any other OSError is recorded as incomplete.
                try:
                    file_stat = file_path.stat()
                except FileNotFoundError:
                    continue
                except OSError as error:
                    walk_errors.append(error)
                    continue
                if not stat.S_ISREG(file_stat.st_mode):
                    continue
                try:
                    if simple_handler._should_index(file_path):
                        supported_files.append(file_path)
                except FileNotFoundError:
                    continue
                except OSError as error:
                    walk_errors.append(error)

        if walk_errors:
            logger.warning(
                f"Folder discovery for {dir_path} was incomplete: "
                f"{len(walk_errors)} walk error(s); first={walk_errors[0]}"
            )
        return DiscoveryResult(supported_files, incomplete=bool(walk_errors))
    def _path_filter_root(self, fallback_path: Path | None = None) -> Path:
        """Return the logical workspace root for realtime scope decisions."""
        if self.watch_path is not None:
            return self.watch_path

        target_dir = getattr(self.config, "target_dir", None)
        if isinstance(target_dir, Path):
            return target_dir

        if fallback_path is not None:
            return fallback_path

        return Path.cwd()
    async def _polling_monitor(self, watch_path: Path) -> None:
        """Simple polling monitor for large directories."""
        logger.debug(f"Starting polling monitor for {watch_path}")
        self._debug(f"polling monitor active for {watch_path}")
        # Track both mtime and size so Windows polling catches overwrites that
        # fail to advance mtime reliably on CI filesystems.
        known_files: dict[Path, tuple[int, int]] = {}

        # Use a shorter interval during the first few seconds to ensure
        # freshly created files are detected quickly after startup/fallback.
        polling_start = time.time()

        try:
            while True:
                try:
                    current_files, files_checked, truncated = await asyncio.to_thread(
                        self._polling_snapshot, watch_path
                    )
                    self._last_poll_snapshot_at = self._utc_now()
                    self._last_poll_files_checked = files_checked
                    self._last_poll_snapshot_truncated = truncated
                    if truncated:
                        self._set_warning(
                            "Polling snapshot truncated after 5000 files to avoid "
                            "event-loop starvation"
                        )

                    for file_path, current_fingerprint in current_files.items():
                        if file_path not in known_files:
                            logger.debug(f"Polling detected new file: {file_path}")
                            self._debug(f"polling detected new file: {file_path}")
                            self._record_source_event("created", file_path)
                            if self._route_polling_event("created", file_path):
                                continue
                            accepted = await self.add_file(file_path, priority="change")
                            if accepted:
                                self._record_accepted_event("created", file_path)
                            else:
                                source_generation = self._advance_source_generation(
                                    file_path
                                )
                                self._refresh_pending_change_generation(
                                    file_path,
                                    source_generation,
                                )
                                self._reserve_change_follow_up(
                                    file_path,
                                    source_generation,
                                )
                        elif known_files[file_path] != current_fingerprint:
                            logger.debug(f"Polling detected modified file: {file_path}")
                            self._debug(f"polling detected modified file: {file_path}")
                            self._record_source_event("modified", file_path)
                            if self._route_polling_event("modified", file_path):
                                continue
                            accepted = await self.add_file(file_path, priority="change")
                            if accepted:
                                self._record_accepted_event("modified", file_path)
                            else:
                                source_generation = self._advance_source_generation(
                                    file_path
                                )
                                self._refresh_pending_change_generation(
                                    file_path,
                                    source_generation,
                                )
                                self._reserve_change_follow_up(
                                    file_path,
                                    source_generation,
                                )

                    # Check for deleted files.
                    deleted = set(known_files.keys()) - set(current_files.keys())
                    for file_path in deleted:
                        logger.debug(f"Polling detected deleted file: {file_path}")
                        self._record_source_event("deleted", file_path)
                        if self._route_polling_event("deleted", file_path):
                            continue
                        self._record_accepted_event("deleted", file_path)
                        delete_source_generation: int | None = (
                            self._current_source_generation(file_path)
                        )
                        await self._enqueue_mutation(
                            self._build_mutation(
                                "delete",
                                file_path,
                                source_generation=delete_source_generation,
                            )
                        )
                        self._debug(f"polling detected deleted file: {file_path}")

                    known_files = current_files

                    # Adaptive poll interval: 0.5s for the first 60s, then 3s
                    # Extended fast polling window ensures reliable detection during
                    # multi-file test sequences on Windows CI where setup + indexing
                    # can consume the initial fast-polling budget
                    elapsed = time.time() - polling_start
                    interval = 0.5 if elapsed < 60.0 else 3.0
                    self._emit_status_update()
                    await asyncio.sleep(interval)

                except Exception as e:
                    logger.error(f"Polling monitor error: {e}")
                    self._set_error(f"Polling monitor error: {e}")
                    await asyncio.sleep(5)
        except asyncio.CancelledError:
            logger.debug("Polling monitor cancelled")
            raise
        finally:
            # Force cleanup of any lingering file handles on Windows
            gc.collect()
            logger.debug("Polling monitor stopped")

    def _route_polling_event(self, event_type: str, file_path: Path) -> bool:
        """Hand a polling-detected event to the Rust consumer.

        Returns ``True`` when the Rust consumer took the event (accepted or
        dropped), in which case the caller must skip the Python queue path;
        ``False`` when the flag is off and the caller keeps today's behavior.
        The accepted/dropped bookkeeping happens inside ``submit_producer_event``.
        """
        routed = self.submit_producer_event(event_type, file_path)
        return routed is not None

    async def add_file(self, file_path: Path, priority: str = "change") -> bool:
        """Add file to the realtime pipeline and report whether work was admitted."""
        operation, debounced = self._normalize_add_priority(priority)
        if (
            operation == "embed"
            and not self.services.indexing_coordinator.has_embedding_provider
        ):
            return False
        source_generation = (
            self._current_source_generation(file_path)
            if operation == "change"
            else None
        )
        mutation = self._build_mutation(
            operation,
            file_path,
            source_generation=source_generation,
        )
        file_str = str(mutation.path)
        if (
            operation == "change"
            and file_str in self._active_change_generations
            and ("change", file_str) not in self._pending_mutations
        ):
            self._reserve_change_follow_up(mutation.path, source_generation)
            self._mark_coalesced_change(mutation.path)
            self._emit_status_update()
            return False
        if debounced:
            if file_str in self._pending_debounce:
                # Keep the already-pending debounce horizon fresh.
                self._pending_debounce[file_str] = time.monotonic()
                self._mark_coalesced_change(mutation.path)
                self._emit_status_update()
                return False

        if not self._register_pending_mutation(mutation):
            if debounced:
                if file_str in self._pending_debounce:
                    # Keep the already-pending debounce horizon fresh.
                    self._pending_debounce[file_str] = time.monotonic()
                self._mark_coalesced_change(mutation.path)
                self._emit_status_update()
            return False

        # Simple debouncing for change events
        if debounced:
            file_str = str(mutation.path)
            self._pending_debounce[file_str] = time.monotonic()
            self._start_transient_task(self._debounced_add_file(mutation))
            self._debug(f"queued (debounced) {mutation.path} operation={operation}")
            self._emit_status_update()
            return True

        # Immediate mutations bypass debouncing.
        return await self._enqueue_mutation(mutation, register=False)
    async def _debounced_add_file(
        self, file_or_mutation: Path | RealtimeMutation, priority: str = "change"
    ) -> None:
        """Process file after debounce delay.

        Loops until the debounce window has been quiet for at least
        ``_debounce_delay``. If debounce state is cleared externally, release the
        registered mutation ownership so pending counts do not leak.
        """
        if isinstance(file_or_mutation, RealtimeMutation):
            mutation = file_or_mutation
        else:
            operation, _ = self._normalize_add_priority(priority)
            mutation = self._build_mutation(operation, file_or_mutation)
        file_str = str(mutation.path)
        remaining_delay = self._debounce_delay

        try:
            while True:
                await asyncio.sleep(remaining_delay)

                if file_str not in self._pending_debounce:
                    self._release_pending_mutation(mutation)
                    return

                last_update = self._pending_debounce[file_str]
                remaining_delay = self._debounce_delay - (
                    time.monotonic() - last_update
                )

                # Windows timer granularity can wake slightly before the debounce
                # horizon; retry instead of leaving the file stuck in pending state.
                if remaining_delay > 0:
                    continue
                break
        except asyncio.CancelledError:
            self._pending_debounce.pop(file_str, None)
            self._release_pending_mutation(mutation)
            raise

        del self._pending_debounce[file_str]
        current_mutation = self._pending_mutations.get(
            self._pending_mutation_key(mutation),
            mutation,
        )
        if not await self._enqueue_mutation(current_mutation, register=False):
            self._release_pending_mutation(current_mutation)
            return
        logger.debug(f"Processing debounced file: {current_mutation.path}")
        self._debug(f"processing debounced file: {current_mutation.path}")
        return
    async def _consume_events(self) -> None:
        """Simple event consumer - pure asyncio queue."""
        while True:
            try:
                # Get event from async queue with timeout
                try:
                    event_type, file_path = await asyncio.wait_for(
                        self.event_queue.get(), timeout=1.0
                    )
                except TimeoutError:
                    # Normal timeout, continue to check if task should stop
                    continue

                # Layer 3: Event deduplication to prevent redundant processing.
                # A duplicate is redundant while the path's change is pending
                # (the queued work reads the latest content), but not while it is
                # being processed: that run may already have read the file, and
                # only add_file reserves the follow-up that indexes the newer
                # write.
                file_key = str(file_path)
                current_time = time.time()

                if file_key in self._recent_file_events:
                    last_event_type, last_event_time = self._recent_file_events[
                        file_key
                    ]
                    if (
                        last_event_type == event_type
                        and (current_time - last_event_time)
                        < self._EVENT_DEDUP_WINDOW_SECONDS
                        and not (
                            event_type in ("created", "modified")
                            and str(self._normalize_mutation_path(file_path))
                            in self._active_change_generations
                        )
                    ):
                        if event_type in ("created", "modified"):
                            # Still a write: keep a pending debounce horizon
                            # fresh, as add_file would. A burst of saves is
                            # then indexed once, after the last one, and a
                            # file written without pause once it goes quiet.
                            pending_key = str(self._normalize_mutation_path(file_path))
                            if pending_key in self._pending_debounce:
                                self._pending_debounce[pending_key] = time.monotonic()
                        logger.debug(
                            "Suppressing duplicate "
                            f"{event_type} event for {file_path} "
                            f"(within {self._EVENT_DEDUP_WINDOW_SECONDS}s window)"
                        )
                        self._debug(f"suppressed duplicate {event_type}: {file_path}")
                        self._record_duplicate_suppression(event_type, file_path)
                        self.event_queue.task_done()
                        continue

                # Record this event
                self._recent_file_events[file_key] = (event_type, current_time)

                # Cleanup old entries to keep dict bounded (max 1000 files)
                if len(self._recent_file_events) > 1000:
                    cutoff = current_time - self._EVENT_HISTORY_RETENTION_SECONDS
                    self._recent_file_events = {
                        k: v
                        for k, v in self._recent_file_events.items()
                        if v[1] > cutoff
                    }

                if event_type in ("created", "modified"):
                    # Use existing add_file method for deduplication and priority
                    await self.add_file(file_path, priority="change")
                    self._debug(f"event {event_type}: {file_path}")
                elif event_type == "deleted":
                    source_generation = self._current_source_generation(file_path)
                    await self._enqueue_mutation(
                        self._build_mutation(
                            "delete",
                            file_path,
                            source_generation=source_generation,
                        )
                    )
                    self._debug(f"event deleted: {file_path}")
                elif event_type == "dir_created":
                    await self._enqueue_mutation(
                        self._build_mutation("dir_index", file_path)
                    )
                    self._debug(f"event dir_created: {file_path}")
                elif event_type == "dir_deleted":
                    source_generation = self._current_source_generation(file_path)
                    await self._enqueue_mutation(
                        self._build_mutation(
                            "dir_delete",
                            file_path,
                            source_generation=source_generation,
                        )
                    )
                    self._debug(f"event dir_deleted: {file_path}")

                self.event_queue.task_done()

            except Exception as e:
                logger.error(f"Error consuming event: {e}")
                self._set_error(f"Error consuming realtime event: {e}")
                await asyncio.sleep(0.1)  # Brief pause on error
    async def remove_file(self, file_path: Path) -> None:
        """Remove file from database."""
        logger.debug(f"Removing file from database: {file_path}")
        if await self.services.provider.delete_file_completely_async(str(file_path)):
            self.record_index_change()
        self._watcher_indexed.discard(file_path)
        self._unindexed_changes.discard(file_path)
        self._debug(f"removed file from database: {file_path}")
        normalized = normalize_file_path(file_path)
        async with self._file_condition:
            self._removed_files.add(normalized)
            self._file_condition.notify_all()
    async def _add_directory_watch(self, dir_path: str) -> None:
        """Add a new directory to monitoring with recursive watching."""
        async with self.watch_lock:
            if dir_path not in self.watched_directories:
                if self.observer and self.event_handler:
                    self.observer.schedule(
                        self.event_handler,
                        dir_path,
                        recursive=True,  # Keep new directories recursively covered.
                        event_filter=watchdog_event_filter(),
                    )
                    self.watched_directories.add(dir_path)
                    logger.debug(f"Added recursive watch for new directory: {dir_path}")
    async def _remove_directory_watch(self, dir_path: str) -> None:
        """Remove directory from monitoring and clean up database."""
        async with self.watch_lock:
            if dir_path in self.watched_directories:
                # Note: Watchdog auto-removes watches for deleted dirs
                self.watched_directories.discard(dir_path)

                # Clean up database entries for files in deleted directory
                await self._cleanup_deleted_directory(
                    dir_path,
                    source_generation=self._current_source_generation(dir_path),
                )
                logger.debug(f"Removed watch for deleted directory: {dir_path}")
    async def _cleanup_deleted_directory(
        self, dir_path: str | Path, *, source_generation: int | None = None
    ) -> int:
        """Queue cleanup work for files that were under a deleted directory.

        Enumerates rows directly from the ``files`` table by path prefix so
        chunkless rows (binary, empty, or unparseable files) are still cleaned
        up alongside chunked rows.
        """
        normalized_dir = self._normalize_mutation_path(dir_path)
        absolute_dir = str(normalized_dir)

        base_root = self._path_filter_root(normalized_dir)
        try:
            relative_dir = normalized_dir.relative_to(base_root).as_posix()
        except ValueError:
            relative_dir = absolute_dir

        provider = self.services.provider
        list_paths = getattr(provider, "list_file_paths_under_directory", None)
        if callable(list_paths):
            file_paths = await asyncio.to_thread(list_paths, relative_dir)
        else:
            search_results, _ = await provider.search_regex_async(
                pattern=f"^{absolute_dir}/.*",
                page_size=1000,
            )
            file_paths = [
                result.get("file_path") or result.get("path", "")
                for result in search_results
            ]

        queued_files = 0
        for file_path in file_paths:
            if not file_path:
                continue
            accepted = await self._enqueue_mutation(
                self._build_mutation(
                    "delete",
                    file_path,
                    source_generation=source_generation,
                )
            )
            if accepted:
                queued_files += 1

        logger.info(
            "Queued cleanup for "
            f"{queued_files} files from deleted directory: {absolute_dir}"
        )
        self._debug(
            f"queued deleted directory cleanup {absolute_dir} files={queued_files}"
        )
        return queued_files
    async def _process_delete_mutation(
        self, mutation: RealtimeMutation, *, owned_when_dequeued: bool
    ) -> None:
        """Apply one queued delete with bounded retry for transaction conflicts."""
        if not owned_when_dequeued and not self._delete_mutation_is_stale(mutation):
            self._debug(
                "skipped superseded delete "
                f"path={mutation.path} source_generation={mutation.source_generation}"
            )
            return

        self._record_processing_started(mutation.path)
        completed = False
        try:
            if self._delete_mutation_is_stale(mutation):
                self._debug(
                    "skipped stale delete "
                    f"path={mutation.path} source_generation="
                    f"{mutation.source_generation}"
                )
                completed = True
                return

            await self.remove_file(mutation.path)
            completed = True
        except DuckDBTransactionConflictError as error:
            if self._delete_mutation_is_stale(mutation):
                self._debug(
                    "ignored stale delete conflict "
                    f"path={mutation.path} source_generation="
                    f"{mutation.source_generation}"
                )
                completed = True
                return

            if self._schedule_delete_retry(mutation):
                if self._delete_mutation_is_stale(mutation):
                    completed = True
                    return
                logger.info(
                    "Retrying realtime delete for "
                    f"{mutation.path} after transaction conflict "
                    f"(attempt {mutation.retry_count + 1}/"
                    f"{self._MAX_RETRY_BUDGET})"
                )
                self._debug(
                    "retrying delete after transaction conflict "
                    f"path={mutation.path} attempt={mutation.retry_count + 1}"
                )
                return

            logger.error(f"Error removing file {mutation.path}: {error}")
            self.failed_files.add(str(mutation.path))
            self._record_processing_error()
            self._set_error(f"Error removing file {mutation.path}: {error}")
        except DatabaseTemporarilyUnavailableError:
            if self._handle_compaction_busy(mutation, "delete"):
                return
        except Exception as error:
            logger.error(f"Error removing file {mutation.path}: {error}")
            self.failed_files.add(str(mutation.path))
            self._record_processing_error()
            self._set_error(f"Error removing file {mutation.path}: {error}")
        finally:
            self._record_processing_finished(mutation.path, completed=completed)
    async def _process_delete_batch(
        self, mutations: list[tuple[RealtimeMutation, bool]]
    ) -> None:
        """Apply a bounded batch of queued deletes with per-path retry handling."""
        active_mutations: list[RealtimeMutation] = []
        finished_mutation_ids: set[int] = set()

        for mutation, owned_when_dequeued in mutations:
            if not owned_when_dequeued and not self._delete_mutation_is_stale(mutation):
                self._debug(
                    "skipped superseded delete "
                    f"path={mutation.path} source_generation="
                    f"{mutation.source_generation}"
                )
                continue

            self._record_processing_started(mutation.path)
            active_mutations.append(mutation)

            if self._delete_mutation_is_stale(mutation):
                self._debug(
                    "skipped stale delete "
                    f"path={mutation.path} source_generation="
                    f"{mutation.source_generation}"
                )
                self._record_processing_finished(mutation.path, completed=True)
                finished_mutation_ids.add(mutation.mutation_id)

        executable_mutations = [
            mutation
            for mutation in active_mutations
            if mutation.mutation_id not in finished_mutation_ids
        ]
        if not executable_mutations:
            return

        sample_paths = ", ".join(
            str(mutation.path) for mutation in executable_mutations[:3]
        )
        try:
            removed = await self.services.provider.delete_files_batch_async(
                [str(mutation.path) for mutation in executable_mutations]
            )
            if removed:
                self.record_index_change()
            for mutation in executable_mutations:
                self._watcher_indexed.discard(mutation.path)
                self._unindexed_changes.discard(mutation.path)
                self._record_processing_finished(mutation.path, completed=True)
                finished_mutation_ids.add(mutation.mutation_id)
        except DuckDBTransactionConflictError as error:
            surviving_mutations: list[RealtimeMutation] = []
            exhausted_mutations: list[RealtimeMutation] = []

            # Compute a single shared delay so all retry mutations arrive at the
            # queue together and can be re-collected into a single batch.
            # All mutations share the same retry_count — they were collected together.
            batch_retry_count = executable_mutations[0].retry_count
            batch_base = self._RETRY_BASE_DELAY_SECONDS * (
                2**batch_retry_count
            )
            batch_delay_seconds = batch_base * random.uniform(0.75, 1.25)

            for mutation in executable_mutations:
                if self._delete_mutation_is_stale(mutation):
                    self._debug(
                        "ignored stale delete conflict "
                        f"path={mutation.path} source_generation="
                        f"{mutation.source_generation}"
                    )
                    self._record_processing_finished(mutation.path, completed=True)
                    finished_mutation_ids.add(mutation.mutation_id)
                    continue

                if self._schedule_delete_retry(
                    mutation, delay_seconds=batch_delay_seconds
                ):
                    surviving_mutations.append(mutation)
                    continue

                exhausted_mutations.append(mutation)

            if surviving_mutations:
                logger.info(
                    "Retrying realtime delete batch for "
                    f"{len(surviving_mutations)} files after transaction conflict"
                )
                self._debug(
                    "retrying delete batch after transaction conflict "
                    f"sample_paths={sample_paths}"
                )

            if exhausted_mutations:
                exhausted_paths = ", ".join(
                    str(mutation.path) for mutation in exhausted_mutations[:3]
                )
                logger.error(f"Error removing files {exhausted_paths}: {error}")
                for mutation in exhausted_mutations:
                    self.failed_files.add(str(mutation.path))
                self._record_processing_error()
                self._set_error(f"Error removing files {exhausted_paths}: {error}")
        except DatabaseTemporarilyUnavailableError:
            self._handle_compaction_busy_batch(executable_mutations, "delete batch")
        except Exception as error:
            logger.error(f"Error removing files {sample_paths}: {error}")
            for mutation in executable_mutations:
                self.failed_files.add(str(mutation.path))
            self._record_processing_error()
            self._set_error(f"Error removing files {sample_paths}: {error}")
        finally:
            for mutation in active_mutations:
                if mutation.mutation_id in finished_mutation_ids:
                    continue
                self._record_processing_finished(mutation.path, completed=False)
    async def _process_deleted_directory_mutation(
        self, mutation: RealtimeMutation
    ) -> None:
        self._record_processing_started(mutation.path)
        completed = False
        try:
            await self._cleanup_deleted_directory(
                mutation.path,
                source_generation=mutation.source_generation,
            )
            completed = True
        except DatabaseTemporarilyUnavailableError:
            if self._handle_compaction_busy(mutation, "deleted-directory cleanup"):
                return
        except Exception as error:
            logger.error(
                f"Error cleaning up deleted directory {mutation.path}: {error}"
            )
            self.failed_files.add(str(mutation.path))
            self._record_processing_error()
            self._set_error(
                f"Error cleaning up deleted directory {mutation.path}: {error}"
            )
        finally:
            self._record_processing_finished(mutation.path, completed=completed)
    async def _index_directory(self, dir_path: Path) -> None:
        """Index files in a newly created directory."""
        self._record_processing_started(dir_path)
        completed = False
        try:
            supported_files = await asyncio.to_thread(
                self._collect_supported_files, dir_path, include_incomplete=False
            )

            # Add files to processing queue
            for file_path in supported_files:
                await self.add_file(file_path, priority="change")

            logger.debug(
                f"Queued {len(supported_files)} files from new directory: {dir_path}"
            )
            self._debug(
                f"queued {len(supported_files)} files from new directory: {dir_path}"
            )
            completed = True

        except Exception as e:
            logger.error(f"Error indexing new directory {dir_path}: {e}")
            self._record_processing_error()
            self._set_error(f"Error indexing new directory {dir_path}: {e}")
        finally:
            self._record_processing_finished(dir_path, completed=completed)
    def _overdue_embed_mutations(self) -> list[RealtimeMutation]:
        """Pending embeds, if the oldest has waited past _EMBED_MAX_WAIT_SECONDS."""
        now = self.now()
        last = self._last_promoted_embed_attempt
        if last is not None and now - last < self._EMBED_MAX_WAIT_SECONDS:
            return []
        pending = [
            m for (op, _), m in self._pending_mutations.items() if op == "embed"
        ]
        if not pending:
            return []
        oldest = min(m.queued_monotonic for m in pending)
        if now - oldest < self._EMBED_MAX_WAIT_SECONDS:
            return []
        return pending

    def _unapplied_mutations(self) -> set[tuple[str, str]]:
        """The (operation, path) work whose effect the index does not show yet.

        The one account of pending work that repair reads. Each consumer records
        its own here: queued, running, retrying and failed.
        """
        unapplied = self._pending_mutations.keys() | self._deletes_in_progress
        unapplied |= {("change", str(path)) for path in self._unindexed_changes}
        if self.rust_consumer is not None:
            unapplied |= self.rust_consumer.unapplied_work()
        return unapplied

    def _paths_pending_deletion(
        self, file_paths: set[str], unapplied: set[tuple[str, str]]
    ) -> set[str]:
        """The indexed files that an unapplied delete covers."""
        files, directories = (
            self._indexed_paths(path for op, path in unapplied if op == operation)
            for operation in ("delete", "dir_delete")
        )
        if not files and not directories:
            return set()
        return {
            path
            for path in file_paths
            if path in files
            or not directories.isdisjoint(map(str, PurePosixPath(path).parents))
        }

    def _indexed_paths(self, paths: Iterable[Path | str]) -> set[str]:
        """These paths as the index stores them, relative to the database's base."""
        base = self.services.provider.get_base_directory()
        return {normalize_path_for_lookup(path, base) for path in paths}

    def _chunks_to_send(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The chunks of a whole-index pass whose text may be sent now."""
        paths = {chunk["path"] for chunk in chunks}
        unapplied = self._unapplied_mutations()
        blocked = self._paths_pending_deletion(paths, unapplied)
        blocked |= self._indexed_paths(
            path for op, path in unapplied if op in {"change", "scan"}
        )
        if not self._index_reconciled:
            # Any other row may belong to a file removed while nothing watched.
            blocked |= paths - self._indexed_paths(self._watcher_indexed)
        held = self._chunks_in_flight | self._chunks_to_retry | self._rejected_chunks
        return [c for c in chunks if c["path"] not in blocked and c["id"] not in held]

    def _plan_embed_retry(self) -> None:
        """Set one retry time for all chunks whose failure looked temporary.

        A time rather than a queued mutation: a mutation parked through a long
        outage would make the status report a stalled queue.
        """
        if not self._chunks_to_retry:
            self._embed_retry_at = None
            self._embed_retry_delay = 0.0
        elif self._embed_retry_at is None:
            self._embed_retry_delay = min(
                max(self._embed_retry_delay * 2, self._EMBED_RETRY_BASE_SECONDS),
                self._EMBED_RETRY_MAX_SECONDS,
            )
            self._embed_retry_at = self.now() + self._embed_retry_delay

    def _idle_wait_seconds(self) -> float | None:
        """Time until idle work is due, or None to wait for queued work only."""
        if self._coverage_dirty:
            return 0.0
        due = [
            at
            for at in (self._coverage_retry_at, self._embed_retry_at)
            if at is not None
        ]
        return max(0.0, min(due) - self.now()) if due else None

    def _coverage_check_due(self) -> bool:
        return self._coverage_dirty or (
            self._coverage_retry_at is not None
            and self.now() >= self._coverage_retry_at
        )

    def _embed_retry_due(self) -> bool:
        return self._embed_retry_at is not None and self.now() >= self._embed_retry_at

    def _rearm_due_embed_retry(self) -> None:
        """Let the next pass send the waiting chunks again once their time comes."""
        if self._embed_retry_due():
            self._embed_retry_at = None
            self._chunks_to_retry.clear()
            self._last_embed_generation = None
            self._coverage_dirty = True

    async def _repair_missing_embeddings(self) -> dict[str, Any]:
        """Run one whole-index pass. Every pass of a daemon goes through here.

        Queued embeds, promotion, idle repair, scans and resyncs therefore share
        what may be sent and when a failed chunk is sent again. A completed pass
        covers the embeds queued before it. A pass the busy database blocked is
        no attempt, so idle repair may queue another.
        """
        self._rearm_due_embed_retry()
        covered = [m for (op, _), m in self._pending_mutations.items() if op == "embed"]
        sent: set[int] = set()

        def admit(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
            admitted = self._chunks_to_send(chunks)
            sent.update(chunk["id"] for chunk in admitted)
            self._chunks_in_flight |= sent
            return admitted

        self._last_embed_generation = self._index_generation
        try:
            coordinator = self.services.indexing_coordinator
            result: dict[str, Any] = await coordinator.generate_missing_embeddings(
                exclude_patterns=self.config.indexing.get_effective_config_excludes(),
                admit=admit,
            )
        except DatabaseTemporarilyUnavailableError:
            self._last_embed_generation = None
            raise
        finally:
            self._chunks_in_flight -= sent
            self._request_coverage_check()
        self._rejected_chunks.update(result.get("rejected", ()))
        self._chunks_to_retry.update(result.get("retryable", ()))
        self._plan_embed_retry()
        if result["status"] != "error":
            # Superseded heap entries will be skipped when dequeued.
            for mutation in covered:
                self._release_pending_mutation(mutation)
            self._emit_status_update()
        return result

    async def repair_after_scan(self) -> dict[str, Any]:
        """The embedding phase of a scan or resync, once its files are indexed.

        The outcome counts for the index that scan wrote, so idle repair does
        not follow it with a second attempt.
        """
        self.request_embedding_coverage_refresh(reconciled=True)
        return await self._repair_missing_embeddings()

    async def _run_embed_pass(
        self, mutation: RealtimeMutation, *, promoted: bool = False
    ) -> None:
        """Run and record the whole-index pass a queued embed asks for."""
        self._record_processing_started(mutation.path)
        completed = False
        try:
            result = await self._repair_missing_embeddings()
            if result["status"] == "error":
                raise RuntimeError(result["error"])
            completed = True
        except DatabaseTemporarilyUnavailableError as error:
            if promoted:
                message = f"Database busy, overdue embed pass retried later: {error}"
                logger.warning(message)
                self._set_warning(message)
                # The retry replaces the entry that is still queued.
                self._release_pending_mutation(mutation)
            self._handle_compaction_busy(mutation, "embed")
        except Exception as error:
            message = f"Embedding generation failed in realtime embed pass: {error}"
            logger.warning(message)
            self._record_processing_error()
            self._set_warning(message)
        finally:
            self._record_processing_finished(mutation.path, completed=completed)

    async def _promote_overdue_embeds(self) -> None:
        """Run a pass now if queued embeds or a provider retry are overdue."""
        overdue = self._overdue_embed_mutations()
        if not overdue and self._embed_retry_due():
            # A partial pass released the embeds it covered, so none may be queued.
            overdue = [self._build_mutation("embed", self.watch_path or Path("."))]
        if not overdue:
            return
        self._last_promoted_embed_attempt = self.now()
        await self._run_embed_pass(overdue[0], promoted=True)

    def record_index_change(self) -> None:
        """Release rejected chunks only after a confirmed write or removal."""
        self._index_generation += 1
        self._coverage_dirty = True
        self._rejected_chunks.clear()

    def _request_coverage_check(self) -> None:
        self._coverage_dirty = True
        if self._idle_wait_scope is not None:
            self._idle_wait_scope.cancel()

    def request_embedding_coverage_refresh(self, *, reconciled: bool) -> None:
        """Measure coverage again at the next idle point.

        A scan may have written chunks during a pass. Allow another check
        without treating the refresh itself as evidence of a write.
        """
        self._index_reconciled = self._index_reconciled or reconciled
        if self._index_reconciled:
            self._last_embed_generation = None
            self._watcher_indexed.clear()
        self._request_coverage_check()

    async def _refresh_embedding_coverage(self) -> None:
        """Publish coverage when idle. Repeat a failed or blocked check later."""
        self._coverage_dirty = False
        self._coverage_retry_at = None
        try:
            embeddings = self.services.embedding_service
            missing = await embeddings.count_chunks_missing_embeddings(
                self.config.indexing.get_effective_config_excludes()
            )
        except DatabaseTemporarilyUnavailableError:
            self._coverage_retry_at = self.now() + self._COVERAGE_RETRY_SECONDS
            missing = None
            status = "unavailable"
        except Exception as error:
            self._coverage_retry_at = self.now() + self._COVERAGE_RETRY_SECONDS
            self._embedding_coverage = {
                "status": "error",
                "missing_chunks": None,
                "checked_at": self._utc_now(),
            }
            self._set_warning(f"Embedding coverage check failed: {error}")
            return
        else:
            status = "no_provider" if missing is None else "measured"
            if missing == 0 and self._embed_retry_at is None:
                # The chunks of the last outage are gone without a pass that
                # stored them, for example because their file was deleted.
                self._embed_retry_delay = 0.0
        self._embedding_coverage = {
            "status": status,
            "missing_chunks": missing,
            "checked_at": self._utc_now(),
        }
        if (
            missing
            and (self._index_reconciled or self._watcher_indexed)
            and self._last_embed_generation != self._index_generation
            and not any(op == "embed" for op, _ in self._pending_mutations)
        ):
            path = self.watch_path or Path(".")
            await self._enqueue_mutation(self._build_mutation("embed", path))
        self._emit_status_update()

    @asynccontextmanager
    async def _active_index_mutation(
        self, mutation: RealtimeMutation
    ) -> AsyncIterator[None]:
        """Reserve later writes to an active file, including during promotion."""
        if mutation.operation == "dir_index":
            yield
            return

        path = str(mutation.path)
        # Revoke the previous contents before promotion, even if the edit fails.
        self._watcher_indexed.discard(mutation.path)
        self._unindexed_changes.add(mutation.path)
        self._indexed_files.discard(normalize_file_path(mutation.path))
        self._active_change_generations[path] = mutation.source_generation
        processing_error = None
        try:
            yield
        except Exception as error:
            processing_error = error
            raise
        finally:
            self._active_change_generations.pop(path, None)
            await self._drain_reserved_follow_up_change(
                mutation.path, normalized_path=path, processing_error=processing_error
            )

    async def _process_change_mutation(self, mutation: RealtimeMutation) -> None:
        file_path = mutation.path
        if not file_path.exists():
            logger.debug(f"Skipping {file_path} - file no longer exists")
            async with self._file_condition:
                self.failed_files.add(normalize_file_path(file_path))
                self._file_condition.notify_all()
            return

        self._record_processing_started(file_path)
        completed = False
        try:
            completed = await self._index_and_record_change(mutation)
        finally:
            self._record_processing_finished(file_path, completed=completed)
            # An event inside the dedup window may be the next chance to index.
            self._recent_file_events.pop(str(file_path), None)

    async def _index_and_record_change(self, mutation: RealtimeMutation) -> bool:
        file_path = mutation.path
        result = await self.services.indexing_coordinator.process_file(
            file_path, skip_embeddings=True
        )
        normalized = normalize_file_path(file_path)
        if result.get("status") == "error":
            async with self._file_condition:
                self.failed_files.add(normalized)
                self._file_condition.notify_all()
            return False
        if hasattr(self.services.provider, "flush"):
            await self.services.provider.flush()
        if result.get("chunks"):
            self.record_index_change()
        # A skipped file is up to date, but its rows keep the text it had before.
        if result.get("status") != "skipped":
            self._unindexed_changes.discard(file_path)
            if not self._index_reconciled:
                self._watcher_indexed.add(file_path)
        async with self._file_condition:
            self.failed_files.discard(normalized)
            self._indexed_files.add(normalized)
            self._file_condition.notify_all()
        await self.add_file(file_path, priority="embed")

        # Record processing summary into MCP debug log
        try:
            chunks = result.get("chunks", None) if isinstance(result, dict) else None
            embeds = (
                result.get("embeddings", None) if isinstance(result, dict) else None
            )
            self._debug(
                f"processed {file_path} operation={mutation.operation} "
                f"skip_embeddings=True chunks={chunks} embeddings={embeds}"
            )
        except Exception:
            pass
        return True

    async def _process_loop(self) -> None:
        """Main processing loop - simple and robust."""
        logger.debug("Starting processing loop")
        buffered_mutation: RealtimeMutation | None = None
        mutation: RealtimeMutation | None = None

        while True:
            try:
                self._deletes_in_progress.clear()
                if buffered_mutation is None:
                    if self._coverage_check_due() and self.file_queue.empty():
                        await self._refresh_embedding_coverage()
                    # Keep queue.get in this task. On 3.10/3.11 wait_for can
                    # consume external cancellation when its child just finished.
                    with move_on_after(self._idle_wait_seconds()) as deadline:
                        self._idle_wait_scope = deadline
                        try:
                            _, _, queued_mutation = await self.file_queue.get()
                        finally:
                            self._idle_wait_scope = None
                    if deadline.cancelled_caught:
                        self._rearm_due_embed_retry()
                        continue
                else:
                    queued_mutation, buffered_mutation = buffered_mutation, None
                mutation, owned_when_dequeued = self._prepare_dequeued_mutation(
                    queued_mutation
                )

                if mutation.operation in {"change", "scan", "dir_index"}:
                    async with self._active_index_mutation(mutation):
                        await self._promote_overdue_embeds()
                        if mutation.operation == "dir_index":
                            await self._index_directory(mutation.path)
                        else:
                            await self._process_change_mutation(mutation)
                    continue

                if mutation.operation == "embed":
                    if owned_when_dequeued:
                        await self._run_embed_pass(mutation)
                    continue

                if mutation.operation == "delete":
                    delete_batch, buffered_mutation = self._collect_delete_batch(
                        mutation,
                        owned_when_dequeued=owned_when_dequeued,
                    )
                    if len(delete_batch) == 1:
                        await self._process_delete_mutation(
                            mutation,
                            owned_when_dequeued=owned_when_dequeued,
                        )
                    else:
                        await self._process_delete_batch(delete_batch)
                elif mutation.operation == "dir_delete":
                    await self._process_deleted_directory_mutation(mutation)

                # After the delete: its text is gone, or its file deletes are
                # pending.
                await self._promote_overdue_embeds()

            except asyncio.CancelledError:
                logger.debug("Processing loop cancelled")
                raise
            except DatabaseTemporarilyUnavailableError:
                if mutation is not None and self._schedule_compaction_retry(
                    mutation, self._status_operation(mutation.operation)
                ):
                    continue
                mutation_path = (
                    mutation.path if mutation is not None else Path("<unknown>")
                )
                error = DatabaseTemporarilyUnavailableError(
                    "Database temporarily unavailable — retry budget exhausted"
                )
                log_if_not_mcp("error", f"Error processing {mutation_path}: {error}")
                self._record_processing_error()
                self._set_error(f"Error processing {mutation_path}: {error}")
                async with self._file_condition:
                    self.failed_files.add(normalize_file_path(mutation_path))
                    self._file_condition.notify_all()
            except Exception as error:
                mutation_path = (
                    mutation.path if mutation is not None else Path("<unknown>")
                )
                log_if_not_mcp("error", f"Error processing {mutation_path}: {error}")
                # Track failed files for debugging and monitoring
                self._record_processing_error()
                self._set_error(f"Error processing {mutation_path}: {error}")
                async with self._file_condition:
                    self.failed_files.add(normalize_file_path(mutation_path))
                    self._file_condition.notify_all()
                # Continue processing other files
