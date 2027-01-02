from __future__ import annotations

import asyncio
import gc
import os
import stat
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path, PurePosixPath
from typing import Any

from loguru import logger

from chunkhound.core.config.config import Config
from chunkhound.core.utils.path_utils import (
    normalize_path_for_lookup,
    normalize_realtime_path,
)
from chunkhound.database_factory import DatabaseServices
from chunkhound.providers.database.serial_executor import (
    DatabaseTemporarilyUnavailableError,
)
from chunkhound.services.indexing_coordinator import DiscoveryResult

from .events import SimpleEventHandler


class RealtimePipelineMixin:
    config: Config
    now: Callable[[], float]
    _COVERAGE_RETRY_SECONDS: float
    _EMBED_RETRY_BASE_SECONDS: float
    _EMBED_RETRY_MAX_SECONDS: float
    services: DatabaseServices
    _utc_now: Callable[[], Any]
    _set_warning: Callable[[str], None]
    _embedding_repair_task: asyncio.Task[None] | None = None
    _repair_wake: asyncio.Event
    _index_generation: int
    _index_reconciled: bool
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

    def _record_accepted_event(self, event_type: str, file_path: Path | str) -> None:
        normalized_path = str(self._normalize_mutation_path(file_path))
        self._last_accepted_event_at = self._utc_now()
        self._last_accepted_event_type = event_type
        self._last_accepted_event_path = normalized_path
        self._emit_status_update()

    def _record_filtered_event(self, event_type: str, file_path: Path | str) -> None:
        self._filtered_event_count += 1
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

        Runs on the event loop, which owns the counters the snapshot reads.
        The trailing publish is a transient task, so it also runs on the loop,
        and stop() cancels it with the others.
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
            # Another owner (a Rust realtime batch or compaction) currently
            # holds the database, so the lookup cannot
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

    def _start_transient_task(self, awaitable: Awaitable[Any]) -> asyncio.Task[Any]:
        return self._transient_tasks.create_task(awaitable)

    def _normalize_mutation_path(self, file_path: Path | str) -> Path:
        path_obj = Path(file_path)
        base_dir = self.watch_path or getattr(self.config, "target_dir", None)
        return normalize_realtime_path(
            path_obj, base_dir if isinstance(base_dir, Path) else None
        )

    def _database_held_by_owner(self) -> bool:
        """True while a Rust run or a compaction in this process holds the DB."""
        provider = self.services.provider
        return bool(
            provider.is_rust_pipeline_in_progress()
            or provider.is_compaction_in_progress()
        )

    @staticmethod
    def _overflow_drop_label(drop_count: int) -> str:
        return "event" if drop_count == 1 else "events"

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
        # The Rust core owns the overflow burst state. Complete it here when
        # the resync finishes so its snapshot leaves `reconciling`/`failed`
        # and reports the dropped count.
        rust_consumer = self.rust_consumer
        if rust_consumer is not None:
            snapshot = self._rust_consumer_snapshot() or {}
            overflow = snapshot.get("overflow")
            if isinstance(overflow, dict) and overflow.get("state") not in (
                None,
                "idle",
            ):
                drop_count = max(int(overflow.get("current_burst_dropped", 0) or 0), 1)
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

    def _handle_queue_result(
        self, event_type: str, file_path: Path, accepted: bool, reason: str | None
    ) -> None:
        """Update loop-owned event-queue bookkeeping (runs on the service loop).

        The watchdog observer thread reaches this through ``forward_to_loop``
        from ``SimpleEventHandler``'s native ``submit_callback``.
        """
        timestamp = self._utc_now()
        self._event_queue_last_event_type = event_type
        self._event_queue_last_file_path = str(file_path)

        if accepted:
            self._event_queue_last_enqueued_at = timestamp
            self._record_accepted_event(event_type, file_path)
        else:
            self._event_queue_last_reason = reason
            self._event_queue_last_dropped_at = timestamp
            if reason != "queue_full":
                # A queue_full drop needs no warning here: the Rust core
                # records the overflow burst and raises the resync request.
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

        self._resync_dispatch_task = self._start_transient_task(self._dispatch_resync())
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

    def _unapplied_mutations(self) -> set[tuple[str, str]]:
        """The (operation, path) work whose effect the index does not show yet.

        The one account of pending work that repair reads: queued, running,
        retrying and failed.
        """
        consumer = self.rust_consumer
        return set() if consumer is None else consumer.unapplied_work()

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
            path for op, path in unapplied if op == "change"
        )
        if not self._index_reconciled:
            # Any other row may belong to a file removed while nothing watched.
            blocked |= paths - self._indexed_paths(self._watcher_indexed)
        held = self._chunks_in_flight | self._chunks_to_retry | self._rejected_chunks
        return [c for c in chunks if c["path"] not in blocked and c["id"] not in held]

    def _plan_embed_retry(self) -> None:
        """Set one retry time for all chunks whose failure looked temporary."""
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
        """Time until idle work is due, or None to wait for a request."""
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

        Idle repair, scans and resyncs therefore share what may be sent and when
        a failed chunk is sent again. A pass the busy database blocked is no
        attempt, so idle repair may run another.
        """
        self._rearm_due_embed_retry()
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
        return result

    async def repair_after_scan(self) -> dict[str, Any]:
        """The embedding phase of a scan or resync, once its files are indexed.

        The outcome counts for the index that scan wrote, so idle repair does
        not follow it with a second attempt.
        """
        self.request_embedding_coverage_refresh(reconciled=True)
        return await self._repair_missing_embeddings()

    async def _run_idle_repair(self) -> None:
        """Run the pass a coverage check asked for, and report its failure."""
        try:
            result = await self._repair_missing_embeddings()
            if result["status"] == "error":
                raise RuntimeError(result["error"])
        except DatabaseTemporarilyUnavailableError as error:
            logger.debug(f"Database busy, embed pass retried later: {error}")
        except Exception as error:
            message = f"Embedding generation failed in realtime embed pass: {error}"
            logger.warning(message)
            self._set_warning(message)

    def record_index_change(self) -> None:
        """Release rejected chunks only after a confirmed write or removal."""
        self._index_generation += 1
        self._coverage_dirty = True
        self._rejected_chunks.clear()

    def _request_coverage_check(self) -> None:
        self._coverage_dirty = True
        self._repair_wake.set()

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
        self._emit_status_update()
        if (
            missing
            and (self._index_reconciled or self._watcher_indexed)
            and self._last_embed_generation != self._index_generation
        ):
            await self._run_idle_repair()

    def _start_embedding_repair(self) -> None:
        """Start the task that measures coverage and repairs missing vectors."""
        self._embedding_repair_task = asyncio.create_task(self._embedding_repair_loop())

    async def _stop_embedding_repair(self) -> None:
        """End that task before the service stops."""
        if self._embedding_repair_task:
            self._embedding_repair_task.cancel()
            try:
                await self._embedding_repair_task
            except asyncio.CancelledError:
                pass
            self._embedding_repair_task = None

    async def _embedding_repair_loop(self) -> None:
        """Measure coverage and repair missing vectors whenever that is due."""
        loop = asyncio.get_running_loop()
        while True:
            if self._coverage_check_due():
                await self._refresh_embedding_coverage()
            self._repair_wake.clear()
            wait = self._idle_wait_seconds()
            # A timeout scope around the wait can absorb the cancel of stop().
            timer = (
                None if wait is None else loop.call_later(wait, self._repair_wake.set)
            )
            try:
                await self._repair_wake.wait()
            finally:
                if timer is not None:
                    timer.cancel()
            self._rearm_due_embed_retry()

    def _polling_snapshot(
        self, watch_path: Path
    ) -> tuple[dict[Path, tuple[int, int]], int, bool]:
        """Collect a filesystem snapshot off the event loop for polling mode."""
        current_files: dict[Path, tuple[int, int]] = {}
        files_checked = 0
        truncated = False
        simple_handler = SimpleEventHandler(self.config, None, root_path=watch_path)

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

    def _collect_supported_files(self, dir_path: Path) -> DiscoveryResult:
        """Collect supported files in a directory off the event loop.

        Returns a ``DiscoveryResult``: still a plain list for existing callers,
        plus ``incomplete=True`` when any walk/stat/filter error was tolerated.
        Folder reconciliation in the Rust consumer uses that flag to skip
        deletes for a partial scan. ``os.walk`` reports those errors through
        ``onerror`` (and follows symlinked directories only when asked,
        matching rglob's default), so completeness is known.
        """
        simple_handler = SimpleEventHandler(
            self.config,
            None,
            root_path=self._path_filter_root(dir_path),
        )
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
                            self._route_polling_event("created", file_path)
                        elif known_files[file_path] != current_fingerprint:
                            logger.debug(f"Polling detected modified file: {file_path}")
                            self._debug(f"polling detected modified file: {file_path}")
                            self._record_source_event("modified", file_path)
                            self._route_polling_event("modified", file_path)

                    # Check for deleted files.
                    deleted = set(known_files.keys()) - set(current_files.keys())
                    for file_path in deleted:
                        logger.debug(f"Polling detected deleted file: {file_path}")
                        self._record_source_event("deleted", file_path)
                        self._route_polling_event("deleted", file_path)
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

        The accepted/dropped bookkeeping happens inside
        ``submit_producer_event``.
        """
        return self.submit_producer_event(event_type, file_path)
