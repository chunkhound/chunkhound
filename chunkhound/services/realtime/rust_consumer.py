"""Rust realtime indexing consumer.

Wraps the native ``chunkhound_native.RustRealtimeConsumer`` for the daemon. With
``indexing.realtime_consumer = "rust"`` the producer routes events here instead
of the asyncio ``event_queue``; this class owns the worker's callbacks:

- ``_run_batch`` runs one batch (delete pass, then the changes) through the
  shared Rust pipeline run core, inside the same database handover the bulk
  path uses.
- ``_discover_folder`` reconciles a folder: the files on disk that need
  indexing, plus the database rows under the same prefix that are no longer on
  disk (deletes). The daemon passes
  ``RealtimeIndexingService._collect_supported_files`` here, so include rules,
  extension filters and symlink handling stay identical to the producer. When
  that discovery reports an incomplete scan (a walk/stat error was tolerated),
  the deletes are skipped and the discovered files are still indexed.

This is the default consumer since Milestone 4a: it is constructed unless
``indexing.realtime_consumer`` is ``"python"``. When the native extension
cannot be built, the service leaves ``rust_consumer`` as ``None`` and the
producer falls back to the Python queue path.
"""

import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger

from chunkhound.core.utils.path_utils import get_relative_path_safe
from chunkhound.pipeline_bridge import run_rust_pipeline_sync
from chunkhound.providers.database.serial_executor import (
    DatabaseTemporarilyUnavailableError,
)
from chunkhound.services.indexing_coordinator import DiscoveryResult
from chunkhound.services.rust_handover import rust_database_handover

# How long ``RustRealtimeConsumer.stop`` waits for the native worker join before
# returning. The native worker observes the stop flag and the cancelled in-flight
# batch token, so the join normally finishes quickly; the bound keeps a stuck
# batch from stalling the daemon's event loop shutdown forever.
DEFAULT_STOP_TIMEOUT_SECONDS = 5.0

# What each event asks of the index, in the Python consumer's operation names.
# "dir_created" asks nothing by itself: its files are known once it is expanded.
_EVENT_OPERATIONS = {
    "created": "change",
    "modified": "change",
    "deleted": "delete",
    "dir_deleted": "dir_delete",
}
_SUPERSEDED_OPERATIONS = {"change": "delete", "delete": "change"}

# Fallbacks for the batch flush triggers, used only when the native
# extension is not importable (unit tests, source checkouts without a
# build). When it is importable, the defaults below are read from the
# native module's DEFAULT_MAX_FILES / DEFAULT_MAX_WAIT_SECONDS constants
# (src/realtime/types.rs) so the two sides cannot drift. The fallback
# literals must be kept in sync with those Rust constants.
_FALLBACK_DEFAULT_MAX_FILES = 100
_FALLBACK_DEFAULT_MAX_WAIT_SECONDS = 3.0


def _native_batch_defaults() -> tuple[int, float]:
    try:
        from chunkhound_native import (
            DEFAULT_MAX_FILES,
            DEFAULT_MAX_WAIT_SECONDS,
        )
    except Exception:  # noqa: BLE001 - extension absent; use fallbacks
        return _FALLBACK_DEFAULT_MAX_FILES, _FALLBACK_DEFAULT_MAX_WAIT_SECONDS
    return int(DEFAULT_MAX_FILES), float(DEFAULT_MAX_WAIT_SECONDS)


def _is_busy(error: Exception) -> bool:
    """True for a transient database-unavailable condition.

    ``DatabaseTemporarilyUnavailableError`` is the base class for every real
    busy family (compaction in progress, Rust pipeline ownership in progress);
    ``isinstance`` is what makes those subclasses count. The core requeues the
    batch with backoff on this outcome instead of burning its retry budget.
    """
    return isinstance(error, DatabaseTemporarilyUnavailableError)


def _is_cancelled(error: Exception) -> bool:
    """True when the error is a shutdown cancellation, not a run failure.

    The native exception class is imported lazily so this module still imports
    without the compiled extension (the native consumer is built lazily in
    ``_build_native``).
    """
    from chunkhound_native import PipelineCancelledError

    return isinstance(error, PipelineCancelledError)


def _iso_from_epoch(seconds: Any) -> str | None:
    """Convert a Rust epoch-seconds timestamp to the status ISO8601 form."""
    if seconds is None:
        return None
    try:
        return (
            datetime.fromtimestamp(float(seconds), tz=UTC)
            .replace(microsecond=0)
            .isoformat()
        )
    except (TypeError, ValueError, OSError):
        return None


class RustRealtimeConsumer:
    """Thread-safe facade over the native consumer for the realtime service."""

    def __init__(
        self,
        *,
        services: Any,
        config: Any,
        project_root: Path,
        folder_discovery: Callable[[Path], DiscoveryResult] | None = None,
        resync_callback: Callable[[str, dict[str, Any] | None], None] | None = None,
        max_files: int | None = None,
        max_wait_seconds: float | None = None,
        poll_interval_seconds: float = 0.1,
        event_buffer_capacity: int | None = None,
        on_batch_completed: Callable[[dict[str, Any], str], None] | None = None,
    ) -> None:
        self._services = services
        self._config = config
        self._project_root = Path(project_root).resolve()
        self._folder_discovery = folder_discovery
        self._resync_callback = resync_callback
        default_max_files, default_max_wait = _native_batch_defaults()
        self._max_files = default_max_files if max_files is None else max_files
        self._max_wait_seconds = (
            default_max_wait if max_wait_seconds is None else max_wait_seconds
        )
        self._poll_interval_seconds = poll_interval_seconds
        self._event_buffer_capacity = event_buffer_capacity
        # Invoked (on the native worker thread) after each batch run with
        # the batch dict and its outcome string, so the service can maintain
        # the same file-tracking records (`wait_for_file_indexed` /
        # `wait_for_file_removed`) the Python consumer maintained.
        self._on_batch_completed = on_batch_completed
        self._native: Any | None = None
        self._lock = threading.Lock()
        # True while a batch holds the database for the Rust run; surfaced in
        # the status snapshot as the `releasing` state.
        self._holding = False
        # Accepted work the index does not show yet, by (operation, path), with
        # the number of its latest event. The native status only counts it.
        self._work_lock = threading.Lock()
        self._work_number = 0
        self._queued_work: dict[tuple[str, str], int] = {}
        # Work a run took but did not apply: those rows keep their old text.
        self._unapplied_work: set[tuple[str, str]] = set()

    # ── lifecycle ───────────────────────────────────────────────────

    def start(self) -> None:
        """Build and start the native consumer + its worker thread."""
        with self._lock:
            if self._native is None:
                self._native = self._build_native()
            self._native.start()

    def stop(self, timeout: float | None = None) -> bool:
        """Stop the worker thread and join it, bounded and outside the lock.

        The native reference is taken under ``_lock`` and stopped after the
        lock is released, so a slow join never blocks ``status()`` or
        ``submit_event()``. The native ``stop()`` itself joins the worker on a
        helper thread; this call waits at most ``timeout`` seconds (default
        ``DEFAULT_STOP_TIMEOUT_SECONDS``) and returns ``False`` when the worker
        had not joined by then.
        """
        with self._lock:
            native = self._native
        if native is None:
            return True
        wait_seconds = (
            DEFAULT_STOP_TIMEOUT_SECONDS if timeout is None else max(timeout, 0.0)
        )
        stopped = threading.Event()

        def _stop_native() -> None:
            try:
                native.stop()
            except Exception as error:  # pragma: no cover - defensive
                logger.warning(f"realtime rust consumer stop failed: {error}")
            finally:
                stopped.set()

        threading.Thread(
            target=_stop_native,
            name="rust-consumer-stop",
            daemon=True,
        ).start()
        if stopped.wait(wait_seconds):
            return True
        logger.warning(
            "realtime rust consumer stop did not join the worker within "
            f"{wait_seconds:.1f}s; the worker will exit after its cancelled "
            "batch unwinds"
        )
        return False

    def submit_event(
        self, event_type: str, path: Path | str
    ) -> tuple[bool, str | None]:
        """Hand one producer event to the native buffer (thread-safe)."""
        with self._lock:
            native = self._native
        if native is None:
            return (False, "not_started")
        # One step, so a run cannot take the event before it is recorded.
        with self._work_lock:
            accepted, reason = native.submit_event(str(event_type), str(path))
            operation = _EVENT_OPERATIONS.get(str(event_type))
            if accepted and operation is not None:
                self._record_queued_work(operation, path)
        return (bool(accepted), reason)

    def unapplied_work(self) -> set[tuple[str, str]]:
        """Accepted changes and deletes the index does not show yet.

        Pairs of operation and database key, for work that is queued, running,
        or was given up by a run.
        """
        with self._work_lock:
            native = self._native
            if native is not None:
                status = native.status()
                if not any(
                    status[count]
                    for count in (
                        "event_buffer_len",
                        "pending",
                        "pending_folders",
                        "in_flight",
                    )
                ):
                    # Only events the native queue dropped as duplicates are left.
                    self._queued_work.clear()
            work = self._queued_work.keys() | self._unapplied_work
        return {
            (operation, key)
            for operation, path in work
            if (key := self._relative_key(path)) is not None
        }

    def status(self) -> dict[str, Any]:
        """Compact status snapshot for ``daemon_status``.

        The native snapshot carries the derived activity state
        (``idle``/``collecting``/``running``/``stopped``); while this batch holds
        the database for a Rust run the state is reported as ``releasing`` so the
        daemon shows the run rather than a bare queue size.
        """
        with self._lock:
            native = self._native
        if native is None:
            return {"state": "uninitialized"}
        snapshot = dict(native.status())
        # Epoch-second timestamps from the native snapshot become ISO8601,
        # matching the rest of the health snapshot's timestamp fields.
        for key in ("last_batch_started_at", "next_flush_at"):
            if key in snapshot:
                snapshot[key] = _iso_from_epoch(snapshot.get(key))
        overflow = snapshot.get("overflow")
        if isinstance(overflow, dict):
            overflow = dict(overflow)
            overflow["last_started_at"] = _iso_from_epoch(
                overflow.get("last_started_at")
            )
            overflow["last_cleared_at"] = _iso_from_epoch(
                overflow.get("last_cleared_at")
            )
            snapshot["overflow"] = overflow
        if self._holding:
            snapshot["state"] = "releasing"
        return snapshot

    def complete_overflow_burst(self, success: bool) -> None:
        """Complete the native overflow burst after a resync finishes."""
        with self._lock:
            native = self._native
        if native is not None:
            native.complete_overflow_burst(bool(success))

    def _build_native(self) -> Any:
        from chunkhound_native import RustRealtimeConsumer as _NativeConsumer

        return _NativeConsumer(
            self._run_batch,
            folder_discovery=(
                self._discover_folder if self._folder_discovery is not None else None
            ),
            resync_callback=(
                self._on_native_resync if self._resync_callback is not None else None
            ),
            max_files=self._max_files,
            max_wait_seconds=self._max_wait_seconds,
            poll_interval_seconds=self._poll_interval_seconds,
            event_buffer_capacity=self._event_buffer_capacity,
        )

    # ── callbacks ───────────────────────────────────────────────────

    def _on_native_resync(self, request: dict[str, Any]) -> None:
        """Forward one native resync request to the service callback.

        Native overflow details use the same shape the Python consumer puts on
        a resync request, so the daemon's existing coalescing, retries and
        status fields work unchanged for the Rust consumer.
        """
        callback = self._resync_callback
        if callback is None:
            return
        reason = str(request.get("reason") or "event_queue_overflow")
        details = {
            "event_type": request.get("sample_event"),
            "file_path": request.get("sample_path"),
            "drop_reason": "queue_full",
            "overflow_burst": request.get("overflow_burst"),
            "dropped_events": request.get("dropped_events"),
        }
        callback(reason, details)

    def _work_key(self, operation: str, path: Path | str) -> tuple[str, str]:
        # Folder reconciliation names deleted files by their database key.
        return operation, str(self._project_root / path)

    def _record_queued_work(self, operation: str, path: Path | str) -> None:
        """Record one unit of work. The caller holds ``_work_lock``."""
        self._work_number += 1
        superseded = _SUPERSEDED_OPERATIONS.get(operation)
        if superseded is not None:
            # The last operation on a path wins, as in the native queue.
            self._queued_work.pop(self._work_key(superseded, path), None)
        self._queued_work[self._work_key(operation, path)] = self._work_number

    def _settle_work(
        self, batch: dict[str, Any], *, done: bool, kept: set[str], started: int
    ) -> None:
        """Record what a run did with its work.

        ``kept`` holds the database keys of changed files whose old rows the run
        left in place. Events after number ``started`` came during the run, which
        may have read the file before them, so they stay queued.
        """
        with self._work_lock:
            for operation, paths in (
                ("change", batch.get("files_to_change", [])),
                ("delete", batch.get("files_to_delete", [])),
                ("dir_delete", batch.get("dirs_to_delete", [])),
            ):
                for path in paths:
                    work = self._work_key(operation, path)
                    if self._queued_work.get(work, started + 1) <= started:
                        del self._queued_work[work]
                    if not done or (
                        operation == "change" and self._relative_key(path) in kept
                    ):
                        self._unapplied_work.add(work)
                        continue
                    self._unapplied_work.discard(work)
                    superseded = _SUPERSEDED_OPERATIONS.get(operation)
                    if superseded is not None:
                        self._unapplied_work.discard(self._work_key(superseded, path))

    def _files_with_old_rows(self, stats: dict[str, Any]) -> set[str]:
        """Database keys of the files a finished run skipped or could not parse.

        A realtime run leaves their chunks in place. A file whose new chunks were
        stored without vectors is reported among the errors too.
        """
        paths = [path for path, _reason in stats["skipped_paths"]]
        paths += [
            error["file"]
            for error in stats["errors"]
            if error["file"] and not error["error"].startswith("embedding failed for ")
        ]
        return {key for path in paths if (key := self._relative_key(path)) is not None}

    def _files_still_skipped(self, files: list[Path]) -> set[str]:
        """Database keys of the withheld ``files`` that no run has indexed since.

        A run does not report a file it found unchanged. The file's row keeps the
        reason it was skipped for until a run indexes the file.
        """
        withheld = [
            key
            for path in files
            if self._work_key("change", path) in self._unapplied_work
            and (key := self._relative_key(path)) is not None
        ]
        if not withheld:
            return set()
        rows = self._services.provider.execute_query(
            "SELECT path FROM files WHERE skip_reason IS NOT NULL "
            f"AND path IN ({', '.join('?' * len(withheld))})",
            withheld,
        )
        return {row["path"] for row in rows}

    def _run_batch(self, batch: dict[str, Any]) -> str | dict[str, Any]:
        with self._work_lock:
            started = self._work_number
        kept: set[str] = set()
        result = self._execute_batch(batch, kept)
        outcome = result.get("outcome") if isinstance(result, dict) else result
        self._settle_work(batch, done=outcome == "done", kept=kept, started=started)
        callback = self._on_batch_completed
        if callback is not None:
            try:
                callback(batch, str(outcome))
            except Exception as error:
                # Warning, not debug: a broken callback silently breaks
                # wait_for_file_indexed / wait_for_file_removed parity, and
                # that must be visible in daemon logs.
                logger.warning(f"realtime rust consumer batch callback failed: {error}")
        return result

    def _execute_batch(
        self, batch: dict[str, Any], kept: set[str]
    ) -> str | dict[str, Any]:
        """Run one batch and return its outcome or an error dictionary.

        Adds to ``kept`` the files whose old rows the run left in place.

        The outcome is ``"done"``, ``"database_busy"``, ``"failed"``, or
        ``"cancelled"``. The caller is the native worker thread; it holds the
        GIL, and the shared pipeline run core releases it internally, so a long
        run does not block the daemon. While the batch holds the database the
        consumer reports ``releasing``, and each pipeline phase is fed to the
        provider so a long healthy run still shows a database-hold heartbeat.

        A pipeline exception is returned as ``{"outcome": ..., "error": ...}``
        so the native runtime retains the underlying failure in its status
        ``last_error`` instead of reporting a bare ``failed``.
        """
        provider = self._services.provider
        files_to_change = [Path(p) for p in batch.get("files_to_change", [])]
        # Delete paths may arrive either as absolute event paths or as relative
        # database keys (folder reconciliation); normalize to the relative key
        # the database stores. Directory deletes are prefixes, not exact rows.
        files_to_delete = [
            key
            for p in batch.get("files_to_delete", [])
            if (key := self._relative_key(p))
        ]
        dir_prefixes = [
            key
            for p in batch.get("dirs_to_delete", [])
            if (key := self._relative_key(p))
        ]
        # The native runtime hands in one single-use cancellation token per run
        # so a daemon `stop()` aborts this run mid-flight instead of blocking
        # the worker join.
        cancellation_token = batch.get("cancellation_token")
        self._holding = True
        try:
            with rust_database_handover(provider):
                if files_to_delete or dir_prefixes:
                    # A native delete entry point: Python's DB is released for
                    # the whole handover window, so the provider cannot delete
                    # paths here. Runs under the same native lease as the run.
                    from chunkhound_native import delete_paths as _delete_paths

                    _delete_paths(
                        str(provider.db_path),
                        files_to_delete,
                        dir_prefixes,
                        cancellation_token,
                    )
                if files_to_change:
                    stats = run_rust_pipeline_sync(
                        [(path, None) for path in files_to_change],
                        db_path=Path(str(provider.db_path)),
                        project_root=self._project_root,
                        cleanup_scope=None,
                        force_reindex=False,
                        skip_embeddings=self._skip_embeddings(),
                        # Deletes are computed by expansion and executed once
                        # above; per-chunk cleanup must not fight that.
                        do_cleanup=False,
                        # Milestone 3: realtime batches keep unchanged chunks
                        # and their embeddings, replacing only changed chunks.
                        chunk_diff=True,
                        config=self._config,
                        progress_callback=self._record_progress,
                        cancellation_token=cancellation_token,
                    )
                    kept |= self._files_with_old_rows(stats)
            # After the handover: the provider can read the database again.
            kept |= self._files_still_skipped(files_to_change)
        except Exception as error:  # noqa: BLE001 - mapped to a core outcome
            if _is_cancelled(error):
                # A shutdown cancellation is a clean stop, not a failure: the
                # core drops the batch without requeueing.
                return "cancelled"
            logger.debug(f"realtime rust consumer batch failed: {error}")
            outcome = "database_busy" if _is_busy(error) else "failed"
            message = str(error) or type(error).__name__
            return {"outcome": outcome, "error": message}
        finally:
            self._holding = False
        return "done"

    def _record_progress(
        self, phase: str, _current: int = 0, _total: int = 0, *_args: Any
    ) -> None:
        """Feed a pipeline phase to the provider's database-hold heartbeat.

        The service reads it back via ``rust_pipeline_progress`` to tell a long
        healthy run apart from a stalled database hold.
        """
        provider = self._services.provider
        note = getattr(provider, "note_rust_pipeline_progress", None)
        if note is None:
            return
        try:
            note(phase)
        except Exception:  # pragma: no cover - defensive; never fail a batch
            pass

    def _discover_folder(self, directory: str) -> dict[str, list[str]]:
        """Reconcile one folder: on-disk files to index, plus rows to delete.

        Files on disk come from the daemon's existing folder discovery (so
        filtering rules cannot drift). Deletes are the database rows under the
        same prefix that are no longer on disk — the rename/delete-then-create
        case the ordering-agnostic reconcile removes — but only when discovery
        was complete. A suppressed walk/read error makes the listing partial
        (``DiscoveryResult.incomplete``), and treating that subset as
        authoritative would delete rows that were merely unreadable; in that
        case the discovered files are still returned for indexing with no
        deletes.
        """
        dir_path = Path(directory)
        files: list[str] = []
        incomplete = False
        if self._folder_discovery is not None:
            try:
                discovered = self._folder_discovery(dir_path)
            except Exception as error:
                # A discovery that raises fails the reconcile loudly (the core
                # retries the batch) and never schedules a delete.
                logger.warning(
                    f"realtime rust consumer folder discovery failed for {dir_path}: "
                    f"{error}"
                )
                raise
            files = [str(p) for p in discovered]
            # The annotation is DiscoveryResult; tolerate a plain list from a
            # legacy caller/test without dynamic getattr fallback.
            discovered_result: DiscoveryResult | list[Path] = discovered
            incomplete = (
                discovered_result.incomplete
                if isinstance(discovered_result, DiscoveryResult)
                else False
            )

        if incomplete:
            logger.warning(
                f"realtime rust consumer skipping deletes for {dir_path}: "
                "folder discovery was incomplete"
            )
            return {"files": files, "deletes": []}

        on_disk_keys = {
            key for f in files if (key := self._relative_key(f)) is not None
        }
        deletes: list[str] = []
        prefix = self._relative_key(dir_path)
        if prefix is not None:
            provider = self._services.provider
            try:
                for db_path in provider.list_file_paths_under_directory(prefix):
                    if db_path not in on_disk_keys:
                        deletes.append(db_path)
            except Exception as error:  # pragma: no cover - defensive
                logger.warning(
                    f"realtime rust consumer folder reconcile failed for {dir_path}: "
                    f"{error}"
                )
                raise
        self._record_expanded_folder(directory, files, deletes)
        return {"files": files, "deletes": deletes}

    def _record_expanded_folder(
        self, directory: str, files: list[str], deletes: list[str]
    ) -> None:
        """Replace a folder's own work by that of the files found in it."""
        with self._work_lock:
            folder = self._work_key("dir_delete", directory)
            self._queued_work.pop(folder, None)
            self._unapplied_work.discard(folder)
            for path in files:
                self._record_queued_work("change", path)
            for path in deletes:
                self._record_queued_work("delete", path)

    def _relative_key(self, path: Path | str) -> str | None:
        """Return the database-relative key for a path, or None outside the root.

        Absolute paths (producer events) are made relative with the symlink-
        aware helper. Already-relative keys (folder reconciliation results) are
        accepted as-is after rejecting parent traversal.
        """
        path_obj = Path(path)
        if not path_obj.is_absolute():
            if ".." in path_obj.parts:
                return None
            key = path_obj.as_posix()
            return key if key not in ("", ".") else None
        try:
            return get_relative_path_safe(path_obj, self._project_root).as_posix()
        except ValueError:
            return None

    def _skip_embeddings(self) -> bool:
        config = self._config
        disabled = (
            config.embeddings_disabled
            if config and hasattr(config, "embeddings_disabled")
            else False
        )
        return bool(disabled)
