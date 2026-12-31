"""Real-time indexing service for MCP servers.

This service provides continuous filesystem monitoring and incremental updates
while maintaining search responsiveness. It leverages the existing indexing
infrastructure and respects the single-threaded database constraint.
"""

from __future__ import annotations

import asyncio
import copy
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from anyio import CancelScope
from loguru import logger

from chunkhound.core.config.config import Config
from chunkhound.database_factory import DatabaseServices
from chunkhound.providers.database.serial_executor import (
    COMPACTION_OPERATION_TIMEOUT_SECONDS,
)
from chunkhound.watchman import (
    PrivateWatchmanSidecar,
    WatchmanCliSession,
    WatchmanScopePlan,
    build_watchman_scope_plan,
    build_watchman_subscription_name_for_scope,
    build_watchman_subscription_names_for_scope_plan,
    discover_nested_linux_mount_roots,
    discover_nested_windows_junction_scopes,
)

from .adapters import _default_watchman_health_snapshot
from .context import RealtimeServiceContext
from .events import (
    HotPathPressure,
    RealtimeMutation,
    SimpleEventHandler,
    normalize_file_path,
)
from .pipeline import RealtimePipelineMixin
from .startup import (
    RealtimeObserver,
    RealtimeStartupMixin,
    RealtimeStartupStatusTracker,
    WatchdogBootstrap,
    default_realtime_backend_for_current_install,
)
from .task_supervision import OwnedTaskSet


class RealtimeMonitorAdapter(Protocol):
    """Backend-specific filesystem monitoring lifecycle."""

    backend_name: str

    async def start(
        self, watch_path: Path, loop: asyncio.AbstractEventLoop
    ) -> None: ...

    async def stop(self) -> None: ...

    def get_health(self) -> dict[str, Any]: ...


class RealtimeIndexingService(RealtimeStartupMixin, RealtimePipelineMixin):
    """Simple real-time indexing service with search responsiveness."""

    _PENDING_MUTATION_STATUS_OPERATIONS = (
        "change",
        "delete",
        "embed",
        "dir_delete",
        "dir_index",
    )
    _EVENT_DEDUP_WINDOW_SECONDS = 2.0
    _EVENT_HISTORY_RETENTION_SECONDS = 10.0
    _EVENT_QUEUE_MAXSIZE = 1000
    _RESYNC_DEBOUNCE_SECONDS = 1.0
    # Backoff before each retry of a resync whose scan raised.
    _RESYNC_RETRY_DELAYS_SECONDS: tuple[float, ...] = (5.0, 15.0, 45.0)
    _STALL_THRESHOLD_SECONDS = 30.0
    # A Rust run holding the database with no progress callback for this long
    # reads stalled. Every phase but the single native steps below
    # reports per batch.
    _RUST_HOLD_STALL_SECONDS = 600.0
    # These steps report nothing until write-done; allow twice what the
    # executor allows the same work.
    # test_rust_progress_phases checks these names against the Rust emit sites.
    _RUST_SINGLE_STEP_PHASES = ("write-compact", "write-index")
    _RUST_SINGLE_STEP_STALL_SECONDS = 2 * COMPACTION_OPERATION_TIMEOUT_SECONDS
    _EVENT_PRESSURE_WINDOW_SECONDS = 30.0
    _EVENT_PRESSURE_MAX_TRACKED_PATHS = 64
    _EVENT_PRESSURE_ELEVATED_EVENTS = 20
    _EVENT_PRESSURE_OVERLOADED_EVENTS = 100
    _EVENT_PRESSURE_ELEVATED_COALESCED_UPDATES = 5
    _EVENT_PRESSURE_OVERLOADED_COALESCED_UPDATES = 20
    # A filtered event publishes status at most this often (see
    # _emit_filtered_status_update).
    _FILTERED_STATUS_INTERVAL_SECONDS = 0.5
    _WATCHDOG_SETUP_TIMEOUT_SECONDS = 5.0
    _MONITORING_READY_TIMEOUT_SECONDS = 10.0
    # Upper bound on the off-loop stop wait for the Rust consumer (one
    # second over RustRealtimeConsumer's own join bound).
    _RUST_CONSUMER_STOP_TIMEOUT_SECONDS = 6.0
    _POLLING_STARTUP_SETTLE_SECONDS = 0.5
    # Retry budget shared by delete-conflict and compaction-busy retries.
    _MAX_RETRY_BUDGET = 5
    _RETRY_BASE_DELAY_SECONDS = 0.1
    # Poll interval while a Rust run or a compaction holds the database; such
    # a wait spends no retry budget.
    _HELD_DB_RETRY_DELAY_SECONDS = 0.5
    _DELETE_BATCH_SIZE = 64
    _MUTATION_PRIORITIES = {
        "delete": 0,
        "dir_delete": 0,
        "change": 1,
        "scan": 1,
        "dir_index": 1,
        "embed": 2,
    }
    # All other mutations outrank embeds. Bound their wait even during
    # continuous edits or deletes by promoting one whole-index pass.
    _EMBED_MAX_WAIT_SECONDS = 60.0
    # Idle retry for a coverage check that failed or that the database could not
    # answer yet (the Rust pipeline or compaction owns it during start-up).
    _COVERAGE_RETRY_SECONDS = 30.0
    # Backoff before idle repair tries again after a temporary provider
    # failure. It doubles up to the maximum until a pass has none.
    _EMBED_RETRY_BASE_SECONDS = 5.0
    _EMBED_RETRY_MAX_SECONDS = 300.0

    def __init__(
        self,
        services: DatabaseServices,
        config: Config,
        debug_sink: Callable[[str], None] | None = None,
        startup_log_sink: Callable[[str], None] | None = None,
        status_callback: Callable[[dict[str, Any]], None] | None = None,
        resync_callback: Callable[
            [str, dict[str, Any] | None], Awaitable[dict[str, Any] | None]
        ]
        | None = None,
        startup_tracker: RealtimeStartupStatusTracker | None = None,
        now: Callable[[], float] = time.monotonic,
    ):
        self.services = services
        self.config = config
        # Monotonic clock for embed waits, retries and coverage checks.
        self.now = now
        self._debug_sink = debug_sink
        self._status_callback = status_callback
        self._resync_callback = resync_callback
        resolved_startup_log_sink = startup_log_sink or debug_sink
        self._startup_tracker = startup_tracker or RealtimeStartupStatusTracker(
            debug_sink=resolved_startup_log_sink
        )
        self._startup_tracker.set_debug_sink(resolved_startup_log_sink)
        self._configured_backend_raw: object | None = None
        self._configured_backend_resolution = "explicit"
        self._configured_backend = self._resolve_configured_backend()
        self._effective_backend = "uninitialized"
        self._realtime_context = RealtimeServiceContext(
            self,
            sidecar_factory=self._create_watchman_sidecar,
            session_factory=self._create_watchman_session,
            nested_mount_discoverer=self._discover_nested_linux_mount_roots,
            junction_scope_discoverer=self._discover_nested_windows_junction_scopes,
            scope_plan_builder=self._build_watchman_scope_plan,
            subscription_name_builder=self._build_watchman_subscription_name,
            subscription_names_builder=self._build_watchman_subscription_names,
        )
        self._monitor_adapter: RealtimeMonitorAdapter | None = None
        self.watchman_scope_plan: WatchmanScopePlan | None = None
        self.watchman_subscription_queue: asyncio.Queue[dict[str, object]] | None = None
        self.file_queue: asyncio.PriorityQueue[tuple[int, int, RealtimeMutation]] = (
            asyncio.PriorityQueue()
        )
        self._queue_sequence = 0
        self._next_mutation_id = 0
        self.event_queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue(
            maxsize=self._EVENT_QUEUE_MAXSIZE
        )
        self.pending_files: set[Path] = set()
        self._pending_mutations: dict[tuple[str, str], RealtimeMutation] = {}
        # The idle wait for queued work; cancelling it re-measures coverage.
        self._idle_wait_scope: CancelScope | None = None
        self._index_generation = 0
        self._reset_embedding_repair_state()
        self._pending_path_counts: dict[str, int] = {}
        self.failed_files: set[str] = set()
        self._last_warning: str | None = None
        self._last_warning_at: str | None = None
        self._last_error: str | None = None
        self._last_error_at: str | None = None
        self._pending_debounce: dict[str, float] = {}
        self._debounce_delay = 0.5
        self._transient_tasks = OwnedTaskSet()
        # Transitional compatibility for existing tests and call sites that
        # still inspect the legacy debounce-task set directly.
        self._debounce_tasks: set[asyncio.Task[Any]] = self._transient_tasks._tasks
        self._recent_file_events: dict[str, tuple[str, float]] = {}
        self._event_queue_accepted = 0
        self._event_queue_dropped = 0
        self._event_queue_last_reason: str | None = None
        self._event_queue_last_event_type: str | None = None
        self._event_queue_last_file_path: str | None = None
        self._event_queue_last_enqueued_at: str | None = None
        self._event_queue_last_dropped_at: str | None = None
        self._event_queue_overflow_state = "idle"
        self._event_queue_overflow_burst_count = 0
        self._event_queue_overflow_current_burst_dropped = 0
        self._event_queue_overflow_last_burst_dropped = 0
        self._event_queue_overflow_last_started_at: str | None = None
        self._event_queue_overflow_last_cleared_at: str | None = None
        self._event_queue_overflow_sample_event_type: str | None = None
        self._event_queue_overflow_sample_file_path: str | None = None
        self._inotify_overflow_count = 0
        self._inotify_overflow_last_at: str | None = None
        self._last_source_event_at: str | None = None
        self._last_source_event_type: str | None = None
        self._last_source_event_path: str | None = None
        self._last_accepted_event_at: str | None = None
        self._last_accepted_event_type: str | None = None
        self._last_accepted_event_path: str | None = None
        self._next_source_generation = 0
        self._latest_source_generation_by_path: dict[str, int] = {}
        self._last_processing_started_at: str | None = None
        self._last_processing_started_path: str | None = None
        self._last_processing_completed_at: str | None = None
        self._last_processing_completed_path: str | None = None
        self._filtered_event_count = 0
        self._filtered_status_last_emit = float("-inf")
        self._filtered_status_flush_pending = False
        self._suppressed_duplicate_count = 0
        self._translation_error_count = 0
        self._processing_error_count = 0
        self._active_processing_count = 0
        self._event_pressure_by_path: dict[str, HotPathPressure] = {}
        self._active_change_generations: dict[str, int | None] = {}
        self._reserved_follow_up_change_generations: dict[str, int] = {}
        self.scan_iterator: Iterator | None = None
        self.scan_complete = False
        self.observer: RealtimeObserver | None = None
        self.event_handler: SimpleEventHandler | None = None
        self.watch_path: Path | None = None
        self.process_task: asyncio.Task | None = None
        self.event_consumer_task: asyncio.Task | None = None
        self._polling_task: asyncio.Task | None = None
        self._watchdog_setup_task: asyncio.Task | None = None
        self._watchdog_bootstrap_future: (
            asyncio.Future[WatchdogBootstrap | None] | None
        ) = None
        self._watchdog_bootstrap_abort = threading.Event()
        self._resync_dispatch_task: asyncio.Task | None = None
        self._active_start_task: asyncio.Task | None = None
        self._start_generation = 0
        self._using_polling = False
        self._service_state = "idle"
        self._last_poll_snapshot_at: str | None = None
        self._last_poll_files_checked = 0
        self._last_poll_snapshot_truncated = False
        self.watched_directories: set[str] = set()
        self.watch_lock = asyncio.Lock()
        self.monitoring_ready = asyncio.Event()
        self._monitoring_ready_at: str | None = None
        self._needs_resync = False
        self._resync_in_progress = False
        self._resync_request_count = 0
        self._resync_performed_count = 0
        self._resync_retry_count = 0
        self._resync_retry_pending = False
        self._last_resync_reason: str | None = None
        self._last_resync_details: dict[str, Any] | None = None
        self._last_resync_requested_at: str | None = None
        self._last_resync_started_at: str | None = None
        self._last_resync_completed_at: str | None = None
        self._last_resync_error: str | None = None
        self._last_resync_request_monotonic: float | None = None
        self._file_condition = asyncio.Condition()
        self._indexed_files: set[str] = set()
        self._removed_files: set[str] = set()
        self._stopping = False
        # Rust consumer (the default since Milestone 4a). None when
        # ``realtime_consumer = "python"`` or when the native consumer could
        # not be built, in which case the producer uses the Python queue path.
        self.rust_consumer: Any | None = None
        self._rust_consumer_start_error: str | None = None
        self._rust_consumer_lock = threading.Lock()
        # Serializes the no-loop fallback in _record_resync_error, when there
        # is no event loop thread to marshal a state update onto.
        self._resync_fallback_lock = threading.Lock()
        # Event loop captured by start(), used to schedule resync requests the
        # native consumer worker raises from its own thread.
        self._realtime_loop: asyncio.AbstractEventLoop | None = None

    def _create_watchman_sidecar(
        self,
        target_dir: Path,
        debug_sink: Callable[[str], None] | None,
    ) -> PrivateWatchmanSidecar:
        return PrivateWatchmanSidecar(target_dir, debug_sink=debug_sink)

    def _create_watchman_session(
        self,
        metadata: Any,
        sidecar: Any,
        overflow_handler: Callable[[dict[str, object], int, int], None] | None,
    ) -> WatchmanCliSession:
        return WatchmanCliSession(
            binary_path=Path(metadata.binary_path),
            socket_path=sidecar.paths.listener_path,
            statefile_path=sidecar.paths.statefile_path,
            logfile_path=sidecar.paths.logfile_path,
            pidfile_path=sidecar.paths.pidfile_path,
            project_root=sidecar.paths.project_root,
            debug_sink=self._debug,
            subscription_overflow_handler=overflow_handler,
        )

    @staticmethod
    def _discover_nested_linux_mount_roots(watch_path: Path) -> tuple[Path, ...]:
        return discover_nested_linux_mount_roots(watch_path)

    @staticmethod
    def _discover_nested_windows_junction_scopes(watch_path: Path) -> Any:
        return discover_nested_windows_junction_scopes(watch_path)

    @staticmethod
    def _build_watchman_scope_plan(
        watch_path: Path,
        watch_project_response: dict[str, object],
        **kwargs: Any,
    ) -> WatchmanScopePlan:
        return build_watchman_scope_plan(
            watch_path,
            watch_project_response,
            **kwargs,
        )

    @staticmethod
    def _build_watchman_subscription_name(**kwargs: Any) -> str:
        return build_watchman_subscription_name_for_scope(**kwargs)

    @staticmethod
    def _build_watchman_subscription_names(**kwargs: Any) -> tuple[str, ...]:
        return build_watchman_subscription_names_for_scope_plan(**kwargs)

    def _default_realtime_backend_for_current_install(self) -> str:
        # Keep backend resolution patched through the legacy compatibility
        # module path, which is still what many tests and callers target.
        return default_realtime_backend_for_current_install()

    def _rust_realtime_consumer_enabled(self) -> bool:
        """True when the Rust consumer is selected for this run.

        Default since Milestone 4a: an absent flag (duck-typed configs that
        predate the field) also selects Rust. Only an explicit ``"python"``
        keeps the legacy asyncio consumer.
        """
        indexing = getattr(self.config, "indexing", None)
        return getattr(indexing, "realtime_consumer", "rust") == "rust"

    def _rust_consumer_snapshot(self) -> dict[str, Any] | None:
        """The Rust consumer's status snapshot, or ``None`` when it is absent."""
        consumer = self.rust_consumer
        if consumer is None:
            return None
        try:
            return dict(consumer.status())
        except Exception:
            return None

    def _rust_consumer_running(self, snapshot: dict[str, Any] | None) -> bool:
        """True when the Rust consumer is built and its worker is alive.

        Used so an opted-in daemon never reads as ``uninitialized`` while the
        Rust consumer is running.
        """
        if snapshot is None:
            return False
        return bool(snapshot.get("started")) and not snapshot.get("stopped")

    def _rust_consumer_backlog(
        self, snapshot: dict[str, Any] | None
    ) -> dict[str, int] | None:
        """Pending and in-flight counts from the Rust consumer, when present.

        ``None`` means the consumer is absent (flag off); the caller keeps the
        Python-only backlog exactly as today.
        """
        if snapshot is None:
            return None
        return {
            "pending": int(snapshot.get("pending", 0) or 0),
            "in_flight": int(snapshot.get("in_flight", 0) or 0),
        }

    def start_rust_consumer(self) -> Any | None:
        """Build and start the Rust consumer for this ``start()`` run.

        Constructed eagerly from ``start()`` (not lazily on the first producer
        event), so a producer event that arrives after ``stop()`` can never
        build a new consumer and leak its worker thread. Returns ``None`` when
        the flag is off or the service is stopping.
        """
        if self._stopping or not self._rust_realtime_consumer_enabled():
            return None
        with self._rust_consumer_lock:
            if self._stopping:
                return None
            if self.rust_consumer is None:
                try:
                    from .rust_consumer import RustRealtimeConsumer

                    provider = self.services.provider
                    # Batch flush triggers use the native defaults
                    # (DEFAULT_MAX_FILES / DEFAULT_MAX_WAIT_SECONDS in
                    # src/realtime/types.rs, 100 files / 3s) — there are no
                    # user config handles for them on either side.
                    consumer = RustRealtimeConsumer(
                        services=self.services,
                        config=self.config,
                        project_root=provider.get_base_directory(),
                        folder_discovery=self._collect_supported_files,
                        resync_callback=self._schedule_rust_resync_request,
                        on_batch_completed=self._on_rust_batch_completed,
                    )
                    consumer.start()
                except Exception as error:
                    # The native extension is unavailable (not built, or an
                    # incompatible build). Rust is the default, so a daemon
                    # must not fail to start over it: record the failure for
                    # status and leave ``rust_consumer`` as None, which makes
                    # every producer path fall back to the Python queue.
                    self._rust_consumer_start_error = (
                        str(error) or type(error).__name__
                    )
                    logger.warning(
                        "realtime rust consumer unavailable, "
                        f"falling back to python consumer: {error}"
                    )
                    return None
                self._rust_consumer_start_error = None
                self.rust_consumer = consumer
            return self.rust_consumer

    def ensure_rust_consumer(self) -> Any | None:
        """Return the Rust consumer started by ``start()``, if any.

        Never builds one: the consumer is created in :meth:`start_rust_consumer`
        from ``start()`` and cleared by ``stop()``, so a late producer event
        after ``stop()`` cannot spawn a consumer whose worker thread leaks.
        Returns ``None`` when the flag is off, before ``start()``, or while the
        service is stopping/stopped.
        """
        if self._stopping:
            return None
        return self.rust_consumer

    def rust_consumer_submit(self) -> Any:
        """Return the Rust consumer's ``submit_event``, or ``None``.

        ``None`` means the flag is off (or the service is stopping) and the
        caller must keep the Python path unchanged.
        """
        if not self._rust_realtime_consumer_enabled():
            return None
        consumer = self.ensure_rust_consumer()
        if consumer is None:
            return None
        return consumer.submit_event

    def submit_producer_event(self, event_type: str, file_path: Path) -> bool | None:
        """Route one producer event to the Rust consumer when the flag is on.

        Returns the Rust consumer's verdict (accepted) or ``None`` when the
        consumer is off, in which case the caller must use the Python queue path
        exactly as today. Records the queue result so the producer-side status
        counters keep working (the watchdog path does the same through
        ``SimpleEventHandler``).
        """
        submit = self.rust_consumer_submit()
        if submit is None:
            return None
        accepted, reason = submit(str(event_type), file_path)
        self._handle_queue_result(event_type, file_path, bool(accepted), reason)
        return bool(accepted)

    async def _enqueue_rust_resync(
        self, reason: str, details: dict[str, Any] | None
    ) -> None:
        """Record and dispatch a resync request raised by the Rust consumer.

        Runs on the service event loop, so the existing trailing-edge
        coalescing (1 s) and retry backoff (5/15/45 s) in ``_dispatch_resync``
        apply unchanged to overflow and loss-of-sync requests from Rust.
        """
        if reason == "event_queue_overflow":
            message = (
                "Realtime event queue overflow detected; entering reconciliation mode."
            )
            logger.warning(message)
            self._set_warning(message)
        await self.request_resync(reason, details)

    def _on_rust_batch_completed(self, batch: dict[str, Any], outcome: str) -> None:
        """Thread-safe bridge from the Rust worker to the file-tracking sets.

        Keeps ``wait_for_file_indexed`` / ``wait_for_file_removed`` working
        under the Rust consumer (Milestone 4a): a completed change records
        the path indexed, a completed delete records it removed, and a
        failed run records it failed — the same records the Python consumer
        maintained per file. Folder-expansion contents are not in the batch
        dict (only their folder prefix is), so waits on those files fall
        back to their caller's timeout — tracked in #878.

        A completed run is also an index change for embedding repair: the run
        stores chunks without vectors when the provider fails.
        """
        loop = self._realtime_loop
        if loop is None or loop.is_closed():
            return

        async def _apply() -> None:
            if outcome == "done":
                self._record_rust_index_change(batch)
            async with self._file_condition:
                if outcome == "done":
                    for path in batch.get("files_to_change", []):
                        normalized = normalize_file_path(path)
                        self._indexed_files.add(normalized)
                        self._removed_files.discard(normalized)
                        self.failed_files.discard(normalized)
                    for path in batch.get("files_to_delete", []):
                        normalized = normalize_file_path(path)
                        self._removed_files.add(normalized)
                        self._indexed_files.discard(normalized)
                        self.failed_files.discard(normalized)
                elif outcome == "failed":
                    for key in ("files_to_change", "files_to_delete"):
                        for path in batch.get(key, []):
                            self.failed_files.add(normalize_file_path(path))
                elif outcome == "database_busy":
                    # The core requeues the batch with backoff and retries it,
                    # so its files are neither indexed nor failed yet. Record
                    # nothing; the eventual done/failed outcome settles them.
                    return
                else:
                    # "cancelled" (shutdown) and any unknown outcome: drop.
                    return
                self._file_condition.notify_all()

        try:
            asyncio.run_coroutine_threadsafe(_apply(), loop)
        except RuntimeError:  # pragma: no cover - loop closed mid-shutdown
            return

    def _record_rust_index_change(self, batch: dict[str, Any]) -> None:
        """Have coverage measured, and missing vectors repaired, after a run."""
        self.record_index_change()
        if not self._index_reconciled:
            self._watcher_indexed.update(
                self._normalize_mutation_path(path)
                for path in batch.get("files_to_change", [])
            )
        self._request_coverage_check()

    def _schedule_rust_resync_request(
        self, reason: str, details: dict[str, Any] | None = None
    ) -> None:
        """Thread-safe bridge from the native worker to ``request_resync``."""
        loop = self._realtime_loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
        if loop is None or loop.is_closed():
            message = "Realtime resync requested before service event loop started"
            logger.warning(message)
            self._record_resync_error(loop, message)
            return
        try:
            future = asyncio.run_coroutine_threadsafe(
                self._enqueue_rust_resync(reason, details), loop
            )
        except RuntimeError:
            message = "Realtime resync requested after service event loop closed"
            logger.warning(message)
            self._record_resync_error(loop, message)
            return

        def _report_error(done: Any) -> None:
            try:
                done.result()
            except Exception as error:
                message = f"Realtime resync request failed: {error}"
                logger.warning(message)
                self._record_resync_error(loop, message)

        future.add_done_callback(_report_error)

    def _record_resync_error(
        self, loop: asyncio.AbstractEventLoop | None, message: str
    ) -> None:
        """Record a resync failure from the loop thread whenever one is alive.

        The native worker and done-callbacks can arrive off the loop thread, so
        the state update is marshalled with ``call_soon_threadsafe`` unless this
        already is the loop thread. When no live loop exists to marshal onto,
        the update is serialized with an explicit lock.
        """
        if loop is not None and not loop.is_closed():
            try:
                try:
                    running_loop = asyncio.get_running_loop()
                except RuntimeError:
                    running_loop = None
                if running_loop is loop:
                    self._set_error(message)
                else:
                    loop.call_soon_threadsafe(self._set_error, message)
                return
            except RuntimeError:
                # The loop closed between the liveness check and the marshal.
                pass
        with self._resync_fallback_lock:
            self._set_error(message)

    @staticmethod
    def _utc_now() -> str:
        """Return an ISO8601 UTC timestamp."""
        return datetime.now(UTC).replace(microsecond=0).isoformat()

    @classmethod
    def _default_pipeline_snapshot(cls) -> dict[str, Any]:
        return {
            "last_source_event_at": None,
            "last_source_event_type": None,
            "last_source_event_path": None,
            "last_accepted_event_at": None,
            "last_accepted_event_type": None,
            "last_accepted_event_path": None,
            "last_processing_started_at": None,
            "last_processing_started_path": None,
            "last_processing_completed_at": None,
            "last_processing_completed_path": None,
            "filtered_event_count": 0,
            "suppressed_duplicate_count": 0,
            "translation_error_count": 0,
            "processing_error_count": 0,
            "stall_threshold_seconds": cls._STALL_THRESHOLD_SECONDS,
        }

    @classmethod
    def _default_event_pressure_snapshot(cls) -> dict[str, Any]:
        return {
            "state": "idle",
            "sample_path": None,
            "sample_scope": None,
            "sample_event_type": None,
            "events_in_window": 0,
            "coalesced_updates": 0,
            "window_seconds": cls._EVENT_PRESSURE_WINDOW_SECONDS,
            "last_observed_at": None,
        }

    def _reset_embedding_repair_state(self) -> None:
        """Forget what an earlier run measured, embedded or planned to retry."""
        self._last_promoted_embed_attempt: float | None = None
        self._embedding_coverage = self._default_embedding_coverage()
        # A count is wanted at the next idle point: at start, and after a write,
        # removal, scan or repair pass.
        self._coverage_dirty = True
        # When to repeat a count that failed or found the database busy.
        self._coverage_retry_at: float | None = None
        # Only watcher-indexed files may be retried before reconciliation.
        self._index_reconciled = False
        # Limit idle repair to one attempt per index generation.
        self._last_embed_generation: int | None = None
        # Chunks no pass sends for now, whichever caller runs it: already being
        # sent, waiting for _embed_retry_at after a temporary provider failure,
        # or rejected in this index generation.
        self._chunks_in_flight: set[int] = set()
        self._chunks_to_retry: set[int] = set()
        self._rejected_chunks: set[int] = set()
        self._embed_retry_at: float | None = None
        self._embed_retry_delay = 0.0
        # Before the first successful scan only these files' text may be sent.
        self._watcher_indexed: set[Path] = set()
        self._unindexed_changes: set[Path] = set()
        # Deletes taken from the queue whose rows may still be there.
        self._deletes_in_progress: set[tuple[str, str]] = set()

    @staticmethod
    def _default_embedding_coverage() -> dict[str, Any]:
        return {"status": "not_measured", "missing_chunks": None, "checked_at": None}

    @classmethod
    def _default_pending_mutation_snapshot(cls) -> dict[str, Any]:
        counts_by_operation = {
            operation: 0 for operation in cls._PENDING_MUTATION_STATUS_OPERATIONS
        }
        return {
            "total": 0,
            "unique_paths": 0,
            "counts_by_operation": counts_by_operation,
            "retry_counts_by_operation": dict(counts_by_operation),
            "retrying_mutations": 0,
            "oldest_pending_at": None,
            "oldest_pending_age_seconds": None,
            "oldest_pending_operation": None,
            "oldest_pending_path": None,
            "oldest_pending_retry_count": None,
            "recovery_phase": "idle",
            "resync_reason": None,
        }

    @staticmethod
    def _parse_status_timestamp(value: Any) -> datetime | None:
        if not isinstance(value, str) or not value:
            return None
        normalized = value.replace("Z", "+00:00") if value.endswith("Z") else value
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)

    @classmethod
    def _latest_timestamp(cls, *values: Any) -> datetime | None:
        latest: datetime | None = None
        for value in values:
            parsed = cls._parse_status_timestamp(value)
            if parsed is None:
                continue
            if latest is None or parsed > latest:
                latest = parsed
        return latest

    @classmethod
    def default_health_snapshot(
        cls,
        configured_backend: str | None = None,
        startup_mode: str = "stdio",
    ) -> dict[str, Any]:
        """Return the neutral realtime health structure used by MCP status plumbing."""
        status = {
            "configured_backend": configured_backend,
            "effective_backend": "uninitialized",
            "service_state": "idle",
            "monitoring_mode": "uninitialized",
            "live_indexing_state": "uninitialized",
            "live_indexing_hint": "Live indexing monitoring is not ready yet.",
            "monitoring_ready": False,
            "monitoring_ready_at": None,
            "observer_alive": False,
            "watching_directory": None,
            "watched_directories_count": 0,
            "queue_size": 0,
            "pending_files": 0,
            "pending_mutations": cls._default_pending_mutation_snapshot(),
            "failed_files": 0,
            # Chunks with no vector for the current model, measured after start-up and
            # after every embed pass. Such chunks are invisible to semantic search while
            # regex search still finds them, so a non-zero count is the only signal.
            "embedding_coverage": cls._default_embedding_coverage(),
            "last_warning": None,
            "last_warning_at": None,
            "last_error": None,
            "last_error_at": None,
            "event_queue": {
                "size": 0,
                "maxsize": cls._EVENT_QUEUE_MAXSIZE,
                "accepted": 0,
                "dropped": 0,
                "last_reason": None,
                "last_event_type": None,
                "last_file_path": None,
                "last_enqueued_at": None,
                "last_dropped_at": None,
                "overflow": {
                    "state": "idle",
                    "burst_count": 0,
                    "current_burst_dropped": 0,
                    "last_burst_dropped": 0,
                    "last_started_at": None,
                    "last_cleared_at": None,
                    "sample_event_type": None,
                    "sample_file_path": None,
                },
            },
            # EventsLostEvent deliveries. One kernel overflow emits one event
            # per scheduled watch. Startup schedules one recursive watch.
            "inotify_overflow": {
                "count": 0,
                "last_at": None,
            },
            "resync": {
                "needs_resync": False,
                "in_progress": False,
                "debounce_seconds": cls._RESYNC_DEBOUNCE_SECONDS,
                "request_count": 0,
                "performed_count": 0,
                "retry_count": 0,
                "retry_pending": False,
                "last_reason": None,
                "last_details": None,
                "last_requested_at": None,
                "last_started_at": None,
                "last_completed_at": None,
                "last_error": None,
            },
            "polling": {
                "last_snapshot_at": None,
                "last_files_checked": 0,
                "last_snapshot_truncated": False,
            },
            "event_pressure": cls._default_event_pressure_snapshot(),
            "pipeline": cls._default_pipeline_snapshot(),
            "rust_consumer": None,
            "database_held_by": None,
            "startup": RealtimeStartupStatusTracker.default_snapshot(startup_mode),
        }
        if configured_backend == "watchman":
            status.update(_default_watchman_health_snapshot())
        return status

    @classmethod
    def health_snapshot_for_config(
        cls,
        config: Any | None,
        startup_mode: str = "stdio",
    ) -> dict[str, Any]:
        """Return the neutral realtime health snapshot seeded from config."""
        configured_backend = None
        try:
            backend = getattr(
                getattr(config, "indexing", None), "realtime_backend", None
            )
            if backend in {"watchman", "watchdog", "polling"}:
                configured_backend = str(backend)
        except Exception:
            configured_backend = None
        return cls.default_health_snapshot(
            configured_backend=configured_backend,
            startup_mode=startup_mode,
        )

    # Internal helper to forward realtime events into the MCP debug log file
    def _debug(self, message: str) -> None:
        try:
            if self._debug_sink:
                # Prefix with RT to make it easy to filter
                self._debug_sink(f"RT: {message}")
        except Exception:
            # Never let debug plumbing affect runtime
            pass

    def health_snapshot(self) -> dict[str, Any]:
        """The realtime health structure as of now, for a status read.

        The status callback publishes a snapshot only when the service records
        something; between publishes the queue can drain and time can pass, so
        a reader must not rely on the last published one.
        """
        return copy.deepcopy(self._build_health_snapshot())

    @staticmethod
    def _rust_snapshot_int(rust_snapshot: dict[str, Any], key: str) -> int:
        return int(rust_snapshot.get(key) or 0)

    def _apply_rust_status(
        self, status: dict[str, Any], rust_snapshot: dict[str, Any]
    ) -> None:
        """Mirror a Rust consumer snapshot into the common health shape.

        While the Rust consumer runs, the common backlog shapes describe its
        pending work, not the (idle) Python queues. The ``embed`` operation
        is gone because embedding happens inside the batch run, and
        ``event_pressure`` reported a Python-consumer internal, so it is
        dropped.
        """

        def rust_int(key: str) -> int:
            return self._rust_snapshot_int(rust_snapshot, key)

        status["rust_consumer"] = rust_snapshot
        if "event_buffer_len" in rust_snapshot:
            status["event_queue"]["size"] = rust_int("event_buffer_len")
        if "accepted_events" in rust_snapshot:
            status["event_queue"]["accepted"] = rust_int("accepted_events")
        if "dropped_events" in rust_snapshot:
            status["event_queue"]["dropped"] = rust_int("dropped_events")
        overflow = rust_snapshot.get("overflow")
        if isinstance(overflow, dict):
            status["event_queue"]["overflow"].update(overflow)
        if rust_snapshot.get("last_error") and not status.get("last_error"):
            status["last_error"] = rust_snapshot["last_error"]
        rust_state = str(rust_snapshot.get("state") or "")
        pending = rust_int("pending")
        pending_folders = rust_int("pending_folders")
        status["queue_size"] = pending
        status["pending_files"] = pending
        status["failed_files"] = rust_int("failed")
        pending_mutations = status.setdefault(
            "pending_mutations", self._default_pending_mutation_snapshot()
        )
        pending_mutations.update(
            {
                "total": pending + pending_folders,
                "unique_paths": pending,
                "counts_by_operation": {
                    "change": rust_int("pending_changes"),
                    "delete": rust_int("pending_deletes"),
                    "dir_reconcile": pending_folders,
                },
                "oldest_pending_age_seconds": (
                    int(rust_snapshot["oldest_pending_age_seconds"])
                    if isinstance(
                        rust_snapshot.get("oldest_pending_age_seconds"),
                        (int, float),
                    )
                    else None
                ),
            }
        )
        pending_mutations["recovery_phase"], pending_mutations["resync_reason"] = (
            self._pending_mutation_recovery_phase(pending + pending_folders)
        )
        status["pipeline"]["suppressed_duplicate_count"] = rust_int(
            "suppressed_duplicates"
        )
        status.pop("event_pressure", None)
        # A running batch holds the database for an expected, short window
        # (the Rust pipeline handover). Report it as such; it is not
        # degradation, and ``query_ready`` is unaffected (see
        # ``derive_daemon_status``).
        status["database_held_by"] = (
            "realtime_batch" if rust_state in {"running", "releasing"} else None
        )

    def _build_health_snapshot(self) -> dict[str, Any]:
        monitoring_active = False
        if self.observer and self.observer.is_alive():
            monitoring_active = True
        elif (
            self._using_polling and self._polling_task and not self._polling_task.done()
        ):
            monitoring_active = True
        adapter_health = (
            self._monitor_adapter.get_health() if self._monitor_adapter else {}
        )
        if "observer_alive" in adapter_health:
            monitoring_active = bool(adapter_health["observer_alive"])

        effective_backend = self._effective_backend
        if self.watch_path is None and effective_backend == "uninitialized":
            monitoring_mode = "uninitialized"
        else:
            monitoring_mode = effective_backend

        status = self.default_health_snapshot(
            startup_mode=self._startup_tracker.snapshot()["mode"]
        )
        status.update(
            {
                "configured_backend": self._configured_backend,
                "effective_backend": effective_backend,
                "service_state": self._service_state,
                "monitoring_mode": monitoring_mode,
                "monitoring_ready": self.monitoring_ready.is_set(),
                "monitoring_ready_at": self._monitoring_ready_at,
                "observer_alive": monitoring_active,
                "watching_directory": str(self.watch_path) if self.watch_path else None,
                "watched_directories_count": len(self.watched_directories),
                "queue_size": self.file_queue.qsize(),
                "pending_files": len(self.pending_files),
                "failed_files": len(self.failed_files),
                "embedding_coverage": dict(self._embedding_coverage),
                "last_warning": self._last_warning,
                "last_warning_at": self._last_warning_at,
                "last_error": self._last_error,
                "last_error_at": self._last_error_at,
            }
        )
        status["pending_mutations"] = self._build_pending_mutation_snapshot()
        for key, value in adapter_health.items():
            if key != "observer_alive":
                status[key] = value
        status["event_queue"].update(
            {
                "size": self.event_queue.qsize(),
                "maxsize": self.event_queue.maxsize,
                "accepted": self._event_queue_accepted,
                "dropped": self._event_queue_dropped,
                "last_reason": self._event_queue_last_reason,
                "last_event_type": self._event_queue_last_event_type,
                "last_file_path": self._event_queue_last_file_path,
                "last_enqueued_at": self._event_queue_last_enqueued_at,
                "last_dropped_at": self._event_queue_last_dropped_at,
            }
        )
        status["event_queue"]["overflow"].update(
            {
                "state": self._event_queue_overflow_state,
                "burst_count": self._event_queue_overflow_burst_count,
                "current_burst_dropped": (
                    self._event_queue_overflow_current_burst_dropped
                ),
                "last_burst_dropped": self._event_queue_overflow_last_burst_dropped,
                "last_started_at": self._event_queue_overflow_last_started_at,
                "last_cleared_at": self._event_queue_overflow_last_cleared_at,
                "sample_event_type": self._event_queue_overflow_sample_event_type,
                "sample_file_path": self._event_queue_overflow_sample_file_path,
            }
        )
        status["inotify_overflow"].update(
            {
                "count": self._inotify_overflow_count,
                "last_at": self._inotify_overflow_last_at,
            }
        )
        status["resync"].update(
            {
                "needs_resync": self._needs_resync,
                "in_progress": self._resync_in_progress,
                "debounce_seconds": self._RESYNC_DEBOUNCE_SECONDS,
                "request_count": self._resync_request_count,
                "performed_count": self._resync_performed_count,
                "retry_count": self._resync_retry_count,
                "retry_pending": self._resync_retry_pending,
                "last_reason": self._last_resync_reason,
                "last_details": self._last_resync_details,
                "last_requested_at": self._last_resync_requested_at,
                "last_started_at": self._last_resync_started_at,
                "last_completed_at": self._last_resync_completed_at,
                "last_error": self._last_resync_error,
            }
        )
        status["polling"].update(
            {
                "last_snapshot_at": self._last_poll_snapshot_at,
                "last_files_checked": self._last_poll_files_checked,
                "last_snapshot_truncated": self._last_poll_snapshot_truncated,
            }
        )
        status["event_pressure"].update(self._build_event_pressure_snapshot())
        pipeline = self._build_pipeline_snapshot()
        status["pipeline"].update(pipeline)
        status["startup"] = self._startup_tracker.snapshot()
        # Opt-in Rust consumer status. Absent (None) unless the flag is on
        # and the consumer has been built. Read once, guarded, and pass the
        # snapshot to the state derivation below so one status refresh cannot
        # yield two different views within the same health snapshot.
        rust_snapshot = self._rust_consumer_snapshot()
        if rust_snapshot is not None:
            self._apply_rust_status(status, rust_snapshot)
        elif self._rust_consumer_start_error is not None:
            # Rust is selected but the native consumer could not be built;
            # the Python consumer is serving. Say so instead of reporting
            # the consumer as merely absent.
            status["rust_consumer"] = {
                "state": "unavailable",
                "started": False,
                "stopped": True,
                "last_error": self._rust_consumer_start_error,
            }
        # Read once, so the state and its hint cannot disagree within one read.
        live_indexing_state, rust_hold_stall = (
            self._derive_live_indexing_state_from_snapshot(pipeline, rust_snapshot)
        )
        status["live_indexing_state"] = live_indexing_state
        status["live_indexing_hint"] = self._derive_live_indexing_hint(
            live_indexing_state, rust_hold_stall, rust_snapshot
        )
        return status

    def _pending_mutation_recovery_phase(
        self, total_pending_mutations: int
    ) -> tuple[str, str | None]:
        if self._resync_in_progress:
            return "resync_in_progress", self._last_resync_reason
        if self._needs_resync:
            return "resync_pending", self._last_resync_reason
        if total_pending_mutations > 0:
            return "mutation_drain", None
        return "idle", None

    def _build_pending_mutation_snapshot(self) -> dict[str, Any]:
        snapshot = self._default_pending_mutation_snapshot()
        pending_mutations = list(self._pending_mutations.values())
        total_pending_mutations = len(pending_mutations)
        recovery_phase, resync_reason = self._pending_mutation_recovery_phase(
            total_pending_mutations
        )
        snapshot["total"] = total_pending_mutations
        snapshot["unique_paths"] = max(
            len(self._pending_path_counts), len(self.pending_files)
        )
        snapshot["recovery_phase"] = recovery_phase
        snapshot["resync_reason"] = resync_reason

        if not pending_mutations:
            return snapshot

        counts_by_operation = snapshot["counts_by_operation"]
        retry_counts_by_operation = snapshot["retry_counts_by_operation"]
        retrying_mutations = 0
        oldest_mutation: RealtimeMutation | None = None
        oldest_pending_at: datetime | None = None

        for mutation in pending_mutations:
            status_operation = self._status_operation(mutation.operation)
            counts_by_operation.setdefault(status_operation, 0)
            counts_by_operation[status_operation] += 1
            if mutation.retry_count > 0:
                retrying_mutations += 1
                retry_counts_by_operation.setdefault(status_operation, 0)
                retry_counts_by_operation[status_operation] += 1

            queued_at = self._parse_status_timestamp(mutation.first_queued_at)
            if queued_at is None:
                continue
            if oldest_pending_at is None or queued_at < oldest_pending_at:
                oldest_pending_at = queued_at
                oldest_mutation = mutation

        snapshot["retrying_mutations"] = retrying_mutations
        if oldest_mutation is None or oldest_pending_at is None:
            return snapshot

        snapshot["oldest_pending_at"] = oldest_mutation.first_queued_at
        snapshot["oldest_pending_age_seconds"] = max(
            int((datetime.now(UTC) - oldest_pending_at).total_seconds()),
            0,
        )
        snapshot["oldest_pending_operation"] = self._status_operation(
            oldest_mutation.operation
        )
        snapshot["oldest_pending_path"] = str(oldest_mutation.path)
        snapshot["oldest_pending_retry_count"] = oldest_mutation.retry_count
        return snapshot

    def _prune_event_pressure_entry(
        self, entry: HotPathPressure, *, now_monotonic: float
    ) -> tuple[int, int]:
        cutoff = now_monotonic - self._EVENT_PRESSURE_WINDOW_SECONDS
        while entry.event_timestamps and entry.event_timestamps[0] < cutoff:
            entry.event_timestamps.popleft()
        while entry.coalesced_timestamps and entry.coalesced_timestamps[0] < cutoff:
            entry.coalesced_timestamps.popleft()
        return len(entry.event_timestamps), len(entry.coalesced_timestamps)

    def _trim_event_pressure_state(self, *, now_monotonic: float) -> None:
        removable_paths: list[str] = []
        ranked_paths: list[tuple[int, int, float, str]] = []

        for path, entry in self._event_pressure_by_path.items():
            events_in_window, coalesced_updates = self._prune_event_pressure_entry(
                entry,
                now_monotonic=now_monotonic,
            )
            if events_in_window == 0 and coalesced_updates == 0:
                removable_paths.append(path)
                continue
            ranked_paths.append(
                (
                    events_in_window,
                    coalesced_updates,
                    entry.last_observed_monotonic,
                    path,
                )
            )

        for path in removable_paths:
            self._event_pressure_by_path.pop(path, None)

        if len(self._event_pressure_by_path) <= self._EVENT_PRESSURE_MAX_TRACKED_PATHS:
            return

        ranked_paths.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        keep_paths = {
            path
            for _, _, _, path in ranked_paths[: self._EVENT_PRESSURE_MAX_TRACKED_PATHS]
        }
        self._event_pressure_by_path = {
            path: entry
            for path, entry in self._event_pressure_by_path.items()
            if path in keep_paths
        }

    def _track_event_pressure(
        self,
        file_path: Path | str,
        *,
        event_type: str | None = None,
        scope: str | None = None,
        count_event: bool = False,
        count_coalesced: bool = False,
    ) -> None:
        normalized_path = str(self._normalize_mutation_path(file_path))
        now_monotonic = time.monotonic()
        entry = self._event_pressure_by_path.get(normalized_path)
        if entry is None:
            entry = HotPathPressure()
            self._event_pressure_by_path[normalized_path] = entry

        if count_event:
            entry.event_timestamps.append(now_monotonic)
        if count_coalesced:
            entry.coalesced_timestamps.append(now_monotonic)
        if scope in {"included", "excluded"}:
            entry.last_scope = scope
        if event_type is not None:
            entry.last_event_type = event_type
        entry.last_observed_at = self._utc_now()
        entry.last_observed_monotonic = now_monotonic
        self._prune_event_pressure_entry(entry, now_monotonic=now_monotonic)
        self._trim_event_pressure_state(now_monotonic=now_monotonic)

    def _event_pressure_state_for_counts(
        self, *, events_in_window: int, coalesced_updates: int
    ) -> str:
        if (
            events_in_window >= self._EVENT_PRESSURE_OVERLOADED_EVENTS
            or coalesced_updates >= self._EVENT_PRESSURE_OVERLOADED_COALESCED_UPDATES
        ):
            return "overloaded"
        if (
            events_in_window >= self._EVENT_PRESSURE_ELEVATED_EVENTS
            or coalesced_updates >= self._EVENT_PRESSURE_ELEVATED_COALESCED_UPDATES
        ):
            return "elevated"
        return "idle"

    def _build_event_pressure_snapshot(self) -> dict[str, Any]:
        snapshot = self._default_event_pressure_snapshot()
        if not self._event_pressure_by_path:
            return snapshot

        now_monotonic = time.monotonic()
        self._trim_event_pressure_state(now_monotonic=now_monotonic)
        if not self._event_pressure_by_path:
            return snapshot

        ranked_entries: list[tuple[int, int, float, str, HotPathPressure]] = []
        for path, entry in self._event_pressure_by_path.items():
            events_in_window, coalesced_updates = self._prune_event_pressure_entry(
                entry,
                now_monotonic=now_monotonic,
            )
            if events_in_window == 0 and coalesced_updates == 0:
                continue
            ranked_entries.append(
                (
                    events_in_window,
                    coalesced_updates,
                    entry.last_observed_monotonic,
                    path,
                    entry,
                )
            )

        if not ranked_entries:
            return snapshot

        ranked_entries.sort(
            key=lambda item: (-item[0], -item[1], -item[2], item[3]),
        )
        events_in_window, coalesced_updates, _, sample_path, entry = ranked_entries[0]
        snapshot.update(
            {
                "state": self._event_pressure_state_for_counts(
                    events_in_window=events_in_window,
                    coalesced_updates=coalesced_updates,
                ),
                "sample_path": sample_path,
                "sample_scope": entry.last_scope,
                "sample_event_type": entry.last_event_type,
                "events_in_window": events_in_window,
                "coalesced_updates": coalesced_updates,
                "last_observed_at": entry.last_observed_at,
            }
        )
        return snapshot

    def _build_pipeline_snapshot(self) -> dict[str, Any]:
        pipeline = self._default_pipeline_snapshot()
        pipeline.update(
            {
                "last_source_event_at": self._last_source_event_at,
                "last_source_event_type": self._last_source_event_type,
                "last_source_event_path": self._last_source_event_path,
                "last_accepted_event_at": self._last_accepted_event_at,
                "last_accepted_event_type": self._last_accepted_event_type,
                "last_accepted_event_path": self._last_accepted_event_path,
                "last_processing_started_at": self._last_processing_started_at,
                "last_processing_started_path": self._last_processing_started_path,
                "last_processing_completed_at": self._last_processing_completed_at,
                "last_processing_completed_path": self._last_processing_completed_path,
                "filtered_event_count": self._filtered_event_count,
                "suppressed_duplicate_count": self._suppressed_duplicate_count,
                "translation_error_count": self._translation_error_count,
                "processing_error_count": self._processing_error_count,
            }
        )
        return pipeline

    def _derive_live_indexing_state(
        self, pipeline: dict[str, Any]
    ) -> tuple[str, tuple[float, str | None] | None]:
        """Derive the live state from a fresh, guarded status snapshot."""
        return self._derive_live_indexing_state_from_snapshot(
            pipeline, self._rust_consumer_snapshot()
        )

    def _derive_live_indexing_state_from_snapshot(
        self,
        pipeline: dict[str, Any],
        rust_snapshot: dict[str, Any] | None,
    ) -> tuple[str, tuple[float, str | None] | None]:
        """Return the live state, and the stalled Rust hold when that is why.

        The database provider is read only once the service is neither
        degraded nor uninitialized, so those states never touch it.
        """
        rust_error = (
            rust_snapshot.get("last_error") if isinstance(rust_snapshot, dict) else None
        )
        if (
            self._service_state == "degraded"
            or self._last_error is not None
            or rust_error is not None
            or self._last_resync_error is not None
            or self._needs_resync
        ):
            return "degraded", None
        if (
            self._effective_backend == "uninitialized"
            or not self.monitoring_ready.is_set()
        ) and not self._rust_consumer_running(rust_snapshot):
            return "uninitialized", None

        # Ahead of busy and idle: a hung initial scan holds with no backlog.
        rust_hold_stall = self._stalled_rust_hold()
        if rust_hold_stall is not None:
            return "stalled", rust_hold_stall

        if self._active_processing_count > 0:
            return "busy", None

        # The Rust consumer's own buffer is the backlog when the flag is on:
        # without it a Rust-only queue would read idle.
        rust_backlog = self._rust_consumer_backlog(rust_snapshot)
        if rust_backlog is not None and rust_backlog.get("in_flight", 0) > 0:
            return "busy", None

        backlog_size = (
            self.event_queue.qsize() + self.file_queue.qsize() + len(self.pending_files)
        )
        if rust_backlog is not None:
            backlog_size += int(rust_backlog.get("pending", 0))
        if backlog_size <= 0:
            return "idle", None
        # A known owner is writing; the backlog waits for it, not on a stall.
        if self._database_held_by_owner():
            return "busy", None

        accepted_at = self._parse_status_timestamp(pipeline["last_accepted_event_at"])
        latest_progress_at = self._latest_timestamp(
            pipeline["last_processing_started_at"],
            pipeline["last_processing_completed_at"],
        )
        if accepted_at is not None:
            now = datetime.now(UTC)
            accepted_age_seconds = (now - accepted_at).total_seconds()
            progress_is_stale = (
                latest_progress_at is None
                or latest_progress_at < accepted_at
                or (now - latest_progress_at).total_seconds()
                > self._STALL_THRESHOLD_SECONDS
            )
            if (
                accepted_age_seconds > self._STALL_THRESHOLD_SECONDS
                and progress_is_stale
            ):
                return "stalled", None
        return "busy", None

    def _stalled_rust_hold(self) -> tuple[float, str | None] | None:
        """Return (idle seconds, last phase) when a Rust hold has stopped progressing.

        A native run cannot be interrupted from Python, so a hung one is
        reported rather than recovered.
        """
        provider = self.services.provider
        # The ceiling follows the store stage's step, not the last report: a
        # parse or embed report can land while the store thread runs a single
        # native step. Before the store thread first reports it may be
        # rebuilding missing vector indexes at open, which reports nothing, so
        # that wait gets the single-step ceiling too; a hang there reads late.
        # Read the store phase first: a report landing between the two reads
        # then only refreshes the idle time, a hold ending between them reads
        # None, and a hold starting between them reads the long ceiling.
        store_phase = provider.rust_pipeline_store_phase()
        progress = provider.rust_pipeline_progress()
        if progress is None:
            return None
        idle_seconds, _phase = progress
        ceiling = (
            self._RUST_SINGLE_STEP_STALL_SECONDS
            if store_phase is None or store_phase in self._RUST_SINGLE_STEP_PHASES
            else self._RUST_HOLD_STALL_SECONDS
        )
        return progress if idle_seconds > ceiling else None

    def _effective_overflow_state(self, snapshot: dict[str, Any] | None) -> str:
        """Overflow state from the Rust snapshot when Rust is selected,
        else Python's."""
        if isinstance(snapshot, dict):
            overflow = snapshot.get("overflow")
            if isinstance(overflow, dict) and overflow.get("state"):
                return str(overflow["state"])
        return self._event_queue_overflow_state

    def _derive_live_indexing_hint(
        self,
        live_indexing_state: str,
        rust_hold_stall: tuple[float, str | None] | None,
        rust_snapshot: dict[str, Any] | None,
    ) -> str:
        if live_indexing_state == "degraded":
            overflow_state = self._effective_overflow_state(rust_snapshot)
            if overflow_state == "reconciling":
                return (
                    "Live indexing is reconciling after internal event queue "
                    "overflow; inspect event_queue.overflow and resync.last_reason."
                )
            if overflow_state == "failed":
                return (
                    "Live indexing remains degraded after internal event queue "
                    "overflow; inspect event_queue.overflow and resync.last_error."
                )
            if self._needs_resync:
                return (
                    "Live indexing needs reconciliation; inspect resync.last_reason "
                    "and last_error."
                )
            return (
                "Live indexing is degraded; inspect last_error and resync.last_error."
            )
        if live_indexing_state == "stalled":
            if rust_hold_stall is not None:
                idle_seconds, phase = rust_hold_stall
                since = (
                    f"last phase: {phase}"
                    if phase is not None
                    else "no progress since the run started"
                )
                return (
                    "The Rust indexing run has reported no progress for "
                    f"{idle_seconds:.0f}s ({since}) while holding "
                    "the database; realtime writes wait for it."
                )
            return (
                "Accepted events are queued but processing has not advanced in "
                "30s; inspect pipeline timestamps and processing_error_count."
            )
        if live_indexing_state == "busy":
            return "Live indexing is actively processing changes."
        if live_indexing_state == "idle":
            return "Live indexing is connected and idle."
        return "Live indexing monitoring is not ready yet."

    async def get_health(self) -> dict[str, Any]:
        """Return the richer backend-neutral realtime health snapshot."""
        status = self._build_health_snapshot()
        status["scan_complete"] = self.scan_complete
        return status

    async def get_stats(self) -> dict[str, Any]:
        """Get current service statistics."""
        return await self.get_health()

    async def wait_for_monitoring_ready(self, timeout: float = 10.0) -> bool:
        """Wait for filesystem monitoring to be ready."""
        try:
            await asyncio.wait_for(self.monitoring_ready.wait(), timeout=timeout)
            logger.debug("Monitoring became ready after setup")
            return True
        except TimeoutError:
            logger.warning(f"Monitoring not ready after {timeout}s")
            self._set_warning(f"Monitoring not ready after {timeout}s")
            return False

    async def wait_for_file_indexed(
        self, path: Path | str, timeout: float = 10.0
    ) -> bool:
        """Wait for a file to be indexed.

        Call reset_file_tracking(path) BEFORE triggering the file change
        to ensure the wait observes the new event, not a stale record.
        """
        normalized = normalize_file_path(path)

        async def _wait() -> None:
            async with self._file_condition:
                await self._file_condition.wait_for(
                    lambda: normalized in self._indexed_files
                    or normalized in self.failed_files
                    or self._stopping
                )

        try:
            await asyncio.wait_for(_wait(), timeout=timeout)
            return normalized in self._indexed_files
        except TimeoutError:
            return False

    async def wait_for_file_removed(
        self, path: Path | str, timeout: float = 10.0
    ) -> bool:
        """Wait for a file to be removed from the index.

        Call reset_file_tracking(path) BEFORE triggering the file change.
        """
        normalized = normalize_file_path(path)

        async def _wait() -> None:
            async with self._file_condition:
                await self._file_condition.wait_for(
                    lambda: normalized in self._removed_files
                    or normalized in self.failed_files
                    or self._stopping
                )

        try:
            await asyncio.wait_for(_wait(), timeout=timeout)
            return normalized in self._removed_files
        except TimeoutError:
            return False

    def reset_file_tracking(self, path: Path | str) -> None:
        """Clear indexing/removal records for a path so the next wait starts fresh.

        Call before triggering the file change, not after.
        """
        # No lock needed: asyncio is single-threaded and there are no await points.
        normalized = normalize_file_path(path)
        self._indexed_files.discard(normalized)
        self._removed_files.discard(normalized)
        self.failed_files.discard(normalized)
