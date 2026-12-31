from __future__ import annotations

import asyncio
import gc
import os
import stat
import time
from collections.abc import Awaitable
from pathlib import Path
from typing import Any

from loguru import logger

from chunkhound.core.utils.path_utils import normalize_realtime_path
from chunkhound.providers.database.serial_executor import (
    DatabaseTemporarilyUnavailableError,
)
from chunkhound.services.indexing_coordinator import DiscoveryResult

from .events import SimpleEventHandler


class RealtimePipelineMixin:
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
            self._event_queue_accepted += 1
            self._event_queue_last_enqueued_at = timestamp
            self._record_accepted_event(event_type, file_path)
        else:
            self._event_queue_dropped += 1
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
                # retried after a backoff. An error status from the embedding
                # follow-up is not: re-running the scan cannot fix it.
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
