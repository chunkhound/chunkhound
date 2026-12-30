"""Thread-safe serial executor.

Requires single-threaded execution for database operations.
"""

import asyncio
import atexit
import concurrent.futures
import contextvars
import os
import queue
import random
import signal
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from typing import Any

from loguru import logger

from chunkhound.utils.logging_guard import log_if_not_mcp
from chunkhound.utils.windows_constants import IS_WINDOWS, WINDOWS_FILE_HANDLE_DELAY


class DatabaseTemporarilyUnavailableError(RuntimeError):
    """Base for errors raised when the DB is fast-failed because some other
    owner (compaction, Rust pipeline) currently controls it."""


class DatabaseCompactionInProgressError(DatabaseTemporarilyUnavailableError):
    """Raised when an operation is attempted while database compaction is active."""


class DatabaseRustPipelineInProgressError(DatabaseTemporarilyUnavailableError):
    """Raised when an operation is attempted while the Rust indexing pipeline
    currently owns write access to the database file."""


class DatabaseRecoveryRequiredError(DatabaseTemporarilyUnavailableError):
    """Shutdown stopped waiting for a database call that did not finish.

    The call may still be using its connection, so that connection was left
    open and nothing else may run on this executor; reopen the database or
    restart the process.
    """


COMPACTION_OPERATION_TIMEOUT_SECONDS = 660.0
DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS = 10.0
_DRAIN_POLL_SECONDS = 0.1
_DRAIN_EXIT_CODE = 130  # the conventional exit status after SIGINT


class _SerialWorker(concurrent.futures.Executor):
    """Run submitted calls one at a time, in order, on one daemon thread.

    ``ThreadPoolExecutor`` joins its worker when the interpreter exits, so a
    database call that never returns would keep the process alive after
    shutdown gave up on it. This worker is a daemon thread; at exit,
    ``_drain_at_exit`` still waits a bounded time for work already queued.
    """

    def __init__(self, thread_name: str, exit_drain_seconds: float) -> None:
        self._queue: queue.SimpleQueue[
            tuple[Future[Any], Callable[..., Any], tuple[Any, ...], dict[str, Any]]
            | None
        ] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        self._pending = 0
        self._idle = threading.Condition(self._lock)
        self.exit_drain_seconds = exit_drain_seconds
        self._thread = threading.Thread(
            target=_run_serial_worker,
            args=(self._queue, weakref.ref(self)),
            name=f"{thread_name}_0",
            daemon=True,
        )
        self._thread.start()
        # A worker nobody shuts down stops when the executor is collected.
        weakref.finalize(self, self._queue.put, None)
        _live_workers.add(self)

    def submit(
        self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Future[Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            future: Future[Any] = Future()
            self._pending += 1
            self._queue.put((future, fn, args, kwargs))
            return future

    def _finished_one(self) -> None:
        with self._lock:
            self._pending -= 1
            if self._pending == 0:
                self._idle.notify_all()

    def wait_idle(self, timeout: float) -> bool:
        """Wait until no submitted call is queued or running."""
        with self._lock:
            return self._idle.wait_for(lambda: self._pending == 0, timeout)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        with self._lock:
            self._closed = True
            if cancel_futures:
                while True:
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is not None and item[0].cancel():
                        self._pending -= 1
            self._queue.put(None)
        if wait:
            self._thread.join()


def _run_serial_worker(
    work: "queue.SimpleQueue[Any]", owner: "weakref.ref[_SerialWorker]"
) -> None:
    while (item := work.get()) is not None:
        future, fn, args, kwargs = item
        try:
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(fn(*args, **kwargs))
                except BaseException as error:
                    future.set_exception(error)
        finally:
            worker = owner()
            if worker is not None:
                worker._finished_one()
            del worker, future, fn, args, kwargs, item


_live_workers: "weakref.WeakSet[_SerialWorker]" = weakref.WeakSet()


@atexit.register
def _drain_at_exit() -> None:
    """Give work queued when the interpreter exits a bounded time to finish."""
    for worker in list(_live_workers):
        worker.wait_idle(worker.exit_drain_seconds)


@contextmanager
def _second_interrupt_exits() -> Iterator[None]:
    """While a shutdown waits, make Ctrl-C exit the process at once.

    The first Ctrl-C is what started the shutdown. The handler is installed
    only for the wait, and only on the main thread, where Python delivers
    signals; the previous handler is restored afterwards.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def exit_now(signum: int, frame: object) -> None:
        sys.stderr.write(
            "Interrupted again: abandoning queued database work and exiting.\n"
        )
        sys.stderr.flush()
        os._exit(_DRAIN_EXIT_CODE)

    signals = [signal.SIGINT]
    if hasattr(signal, "SIGBREAK"):  # Ctrl-Break on Windows
        signals.append(signal.SIGBREAK)
    previous = {sig: signal.signal(sig, exit_now) for sig in signals}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


# Probability sampling interval for auto-compaction checks.
# The dispatch layer (execute_sync / execute_async) triggers a stateless
# compact_if_needed() check with probability 1/N per operation, keeping the
# average rate at ~1 check per N operations without any counters or
# cross-thread state.
#
# 100 = ~1 check per 100 write operations. During a typical chunkhound index
# run (~1000-5000 write ops), this yields ~10-50 auto-compaction checks,
# which is frequent enough to catch fragmentation early while keeping the
# fragmentation measurement overhead (PRAGMA + file stat) negligible.
# Reads are excluded — they don't cause fragmentation.
COMPACT_SAMPLE_INTERVAL = 100


# Thread-local storage for executor thread state
_executor_local = threading.local()


def get_thread_local_connection(provider: Any) -> Any:
    """Get thread-local database connection for executor thread.

    This function should ONLY be called from within the executor thread.

    Args:
        provider: Database provider instance that has _create_connection method

    Returns:
        Thread-local database connection

    Raises:
        RuntimeError: If connection creation fails
    """
    if not hasattr(_executor_local, "connection"):
        # Create new connection for this thread
        _executor_local.connection = provider._create_connection()
        if _executor_local.connection is None:
            raise RuntimeError("Failed to create database connection")
        logger.debug(
            f"Created new connection in executor thread {threading.get_ident()}"
        )
    return _executor_local.connection


def get_thread_local_state() -> dict[str, Any]:
    """Get thread-local state for executor thread.

    This function should ONLY be called from within the executor thread.

    Returns the actual dict reference (not a copy) intentionally: executor
    methods mutate the state dict in-place (e.g. toggling ``transaction_active``), and
    those mutations must be visible on the next call.

    Returns:
        Thread-local state dictionary
    """
    if not hasattr(_executor_local, "state"):
        _executor_local.state = {
            "transaction_active": False,
            "last_activity_time": time.time(),  # Track last database activity
        }
    return _executor_local.state


# Write-operation prefixes — only mutations cause fragmentation, so only
# they should trigger post-operation compaction sampling.
_SAMPLEABLE_WRITE_PREFIXES = (
    "insert",
    "delete",
    "update",
    "upsert",
    "remove",
    "process",
    "store",
)


def _should_sample_auto_compaction(operation_name: str) -> bool:
    """Return True when post-operation sampled compaction should run.

    Only write operations are sampled — reads don't cause fragmentation.
    """
    if COMPACT_SAMPLE_INTERVAL <= 0:
        return False
    if not any(operation_name.startswith(p) for p in _SAMPLEABLE_WRITE_PREFIXES):
        return False
    return random.randint(0, COMPACT_SAMPLE_INTERVAL - 1) == 0


class SerialDatabaseExecutor:
    """Thread-safe executor for single-threaded database operations.

    This executor serializes all database work through one thread. ChunkHound
    drives DuckDB's Python bindings from a single connection/thread rather
    than relying on DuckDB's own concurrency control, keeping locking and
    checkpointing predictable.
    """

    def __init__(
        self,
        execute_timeout_seconds: float | None = None,
        shutdown_drain_timeout_seconds: float = DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize serial executor with single-threaded pool.

        Args:
            execute_timeout_seconds: Optional timeout for sync
                ``execute_sync`` waits only (async dispatch is unbounded).
                When None, uses built-in defaults (30s normal, 660s
                compaction). When set, applies to every sync operation
                including compaction.
            shutdown_drain_timeout_seconds: How long closing the database
                waits for queued work before giving up on it (decision D2).
        """
        # Create single-threaded executor for all database operations
        # This ensures complete serialization and prevents concurrent access issues
        self._shutdown_drain_timeout = shutdown_drain_timeout_seconds
        self._db_executor = _SerialWorker("serial-db", shutdown_drain_timeout_seconds)
        # The operation running on the worker, for the warning when a drain
        # gives up on it; set and cleared on the worker thread.
        self._running_operation: str | None = None
        # Set when shutdown stopped waiting for a call that did not finish.
        self._abandoned: str | None = None
        # Shared visibility for callers outside the executor thread so they
        # fail fast instead of queueing behind a long compaction.
        self._compaction_in_progress = threading.Event()
        # Same idea, for the window where the Rust pipeline owns write
        # access to the DB file (Python's connection is closed).
        self._rust_pipeline_in_progress = threading.Event()
        # Heartbeat of the Rust run holding the file: when the hold started,
        # and the (monotonic time, phase) of the last progress callback from
        # each stage. The main stage is the main, parse and embed threads; the
        # store stage is the store thread alone. Written directly, never
        # through execute/submit, which fast-fail while the Rust flag is set.
        # The Rust threads write them off the event loop
        # (note_rust_pipeline_progress); the event loop reads them when it
        # derives the live status (rust_pipeline_progress,
        # rust_pipeline_store_phase). No lock: each stage's report is one
        # attribute store under the GIL, so its time and phase never tear,
        # and a read can at worst combine one stage's newer report with the
        # other's previous one, which only changes that one read's idle time
        # or stall ceiling.
        self._rust_hold_started_at: float | None = None
        self._rust_main_progress: tuple[float, str] | None = None
        self._rust_store_progress: tuple[float, str] | None = None
        self._execute_timeout_seconds = execute_timeout_seconds

    def resolve_timeout(self, operation_name: str) -> float:
        """Resolve the wait timeout for a named ``execute_sync`` operation.

        Used only by ``execute_sync`` (async dispatch has no timeout).
        When ``execute_timeout_seconds`` is configured, that value is used for
        every sync operation (including compaction). Otherwise compaction ops
        get the extended default and all other ops get 30s.
        """
        if self._execute_timeout_seconds is not None:
            return self._execute_timeout_seconds
        if operation_name.startswith("compact"):
            return COMPACTION_OPERATION_TIMEOUT_SECONDS
        return 30.0

    def set_compaction_in_progress(self, active: bool) -> None:
        """Publish compaction state to callers before they enqueue work."""
        if active:
            self._compaction_in_progress.set()
            return
        self._compaction_in_progress.clear()

    def is_compaction_in_progress(self) -> bool:
        """Return True when compaction is currently active."""
        return self._compaction_in_progress.is_set()

    def set_rust_pipeline_in_progress(self, active: bool) -> None:
        """Publish Rust-pipeline-owns-the-file state to callers before they enqueue work."""
        if active:
            self._rust_hold_started_at = time.monotonic()
            self._rust_main_progress = None
            self._rust_store_progress = None
            self._rust_pipeline_in_progress.set()
            return
        self._rust_pipeline_in_progress.clear()
        self._rust_hold_started_at = None
        self._rust_main_progress = None
        self._rust_store_progress = None

    def is_rust_pipeline_in_progress(self) -> bool:
        """Return True when the Rust pipeline currently owns the database file."""
        return self._rust_pipeline_in_progress.is_set()

    def note_rust_pipeline_progress(self, phase: str) -> None:
        """Record that the Rust run holding the file reported progress in phase."""
        # Rust's store thread reports only the write-* phases, and no other
        # thread does. See test_rust_progress_phases.
        if phase.startswith("write-"):
            self._rust_store_progress = (time.monotonic(), phase)
        else:
            self._rust_main_progress = (time.monotonic(), phase)

    def rust_pipeline_progress(self) -> tuple[float, str | None] | None:
        """Return (seconds since the last progress, its phase) during a Rust hold.

        The last progress is the later report of either stage; with no report
        yet, the idle time counts from the start of the hold and the phase is
        None. None when no Rust run holds the file.
        """
        # Load before checking the flag: the hold's end clears the flag first,
        # so a flag still set after these loads means they are this hold's.
        started_at = self._rust_hold_started_at
        main = self._rust_main_progress
        store = self._rust_store_progress
        if started_at is None or not self.is_rust_pipeline_in_progress():
            return None
        reports = [report for report in (main, store) if report is not None]
        if not reports:
            return time.monotonic() - started_at, None
        progress_at, phase = max(reports, key=lambda report: report[0])
        return time.monotonic() - progress_at, phase

    def rust_pipeline_store_phase(self) -> str | None:
        """Return the phase the store stage last reported during a Rust hold.

        None when no Rust run holds the file or its store thread has not
        reported yet.
        """
        store = self._rust_store_progress
        if store is None or not self.is_rust_pipeline_in_progress():
            return None
        return store[1]

    def _raise_if_db_unavailable_before_submit(
        self, operation_name: str, _bypass_rust_pipeline_guard: bool = False
    ) -> None:
        """Fast-fail new work while compaction or the Rust pipeline owns the database."""
        if self._abandoned is not None:
            raise DatabaseRecoveryRequiredError(self._abandoned)
        if self.is_compaction_in_progress():
            raise DatabaseCompactionInProgressError(
                "Database compaction in progress — retry in a few seconds"
            )
        if not _bypass_rust_pipeline_guard and self.is_rust_pipeline_in_progress():
            raise DatabaseRustPipelineInProgressError(
                "Rust indexing pipeline owns the database — retry once it finishes"
            )

    def execute_sync(
        self,
        provider: Any,
        operation_name: str,
        *args: Any,
        _bypass_rust_pipeline_guard: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Execute named operation synchronously in DB thread.

        All database operations MUST go through this method to ensure
        serialization. The connection and all state management happens
        exclusively in the executor thread.

        Args:
            provider: Database provider instance
            operation_name: Name of the executor method to call
                (e.g., 'search_semantic')
            *args: Positional arguments for the operation
            _bypass_rust_pipeline_guard: Skip only the Rust-pipeline fast-fail
                check (the compaction check still applies). Only for
                release_for_rust_pipeline()'s own "disconnect" submission —
                set_rust_pipeline_in_progress(True) is published before that
                call runs (to close a handoff race window), which would
                otherwise make the guard reject the very disconnect that
                releases the database to the Rust pipeline.
            **kwargs: Keyword arguments for the operation

        Returns:
            The result of the operation, fully materialized
        """

        self._raise_if_db_unavailable_before_submit(
            operation_name, _bypass_rust_pipeline_guard
        )

        def executor_operation() -> Any:
            # Get thread-local connection (created on first access)
            conn = get_thread_local_connection(provider)

            # Get thread-local state
            state = get_thread_local_state()

            # Update last activity time for ALL operations
            state["last_activity_time"] = time.time()

            # Include base directory if provider has it
            if hasattr(provider, "get_base_directory"):
                state["base_directory"] = provider.get_base_directory()

            # NOTE: The current operation owns the executor while it runs.
            # Compaction may be dispatched by the caller AFTER this operation
            # returns (post-operation auto-compaction).
            # No mid-operation compaction guard is needed.

            # Execute operation - look for method named _executor_{operation_name}
            op_func = getattr(provider, f"_executor_{operation_name}")
            self._running_operation = operation_name
            try:
                return op_func(conn, state, *args, **kwargs)
            finally:
                self._running_operation = None

        # Run in executor synchronously with configured timeout
        future = self._db_executor.submit(executor_operation)
        if operation_name == "disconnect" and not _bypass_rust_pipeline_guard:
            # The final close runs after all queued work: waiting for it is the
            # shutdown drain, bounded by the drain timeout instead.
            if not self._wait_for_drain(future):
                return None
            return future.result()
        timeout_s = self.resolve_timeout(operation_name)
        try:
            result = future.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            logger.error(
                f"Database operation '{operation_name}' timed out after "
                f"{timeout_s} seconds"
            )
            raise TimeoutError(f"Operation '{operation_name}' timed out")

        self._maybe_run_sampled_auto_compaction(provider, operation_name)
        return result

    async def execute_async(
        self, provider: Any, operation_name: str, *args, **kwargs
    ) -> Any:
        """Execute named operation asynchronously in DB thread.

        All database operations MUST go through this method to ensure
        serialization. The connection and all state management happens
        exclusively in the executor thread.

        Args:
            provider: Database provider instance
            operation_name: Name of the executor method to call
                (e.g., 'search_semantic')
            *args: Positional arguments for the operation
            **kwargs: Keyword arguments for the operation

        Returns:
            The result of the operation, fully materialized
        """
        self._raise_if_db_unavailable_before_submit(operation_name)
        loop = asyncio.get_running_loop()

        def executor_operation():
            # Get thread-local connection (created on first access)
            conn = get_thread_local_connection(provider)

            # Get thread-local state
            state = get_thread_local_state()

            # Update last activity time for ALL operations
            state["last_activity_time"] = time.time()

            # Include base directory if provider has it
            if hasattr(provider, "get_base_directory"):
                state["base_directory"] = provider.get_base_directory()

            # NOTE: The current operation owns the executor while it runs.
            # Compaction may be dispatched by the caller AFTER this operation
            # returns (post-operation auto-compaction).
            # No mid-operation compaction guard is needed.

            # Execute operation - look for method named _executor_{operation_name}
            op_func = getattr(provider, f"_executor_{operation_name}")
            self._running_operation = operation_name
            try:
                return op_func(conn, state, *args, **kwargs)
            finally:
                self._running_operation = None

        # Capture context for async compatibility
        ctx = contextvars.copy_context()

        # Run in executor with context
        result = await loop.run_in_executor(
            self._db_executor, ctx.run, executor_operation
        )

        await self._maybe_run_sampled_auto_compaction_async(provider, operation_name)
        return result

    def _maybe_run_sampled_auto_compaction(
        self, provider: Any, operation_name: str
    ) -> None:
        """Run sampled auto-compaction without failing the triggering operation."""
        if not _should_sample_auto_compaction(operation_name):
            return
        try:
            provider.compact_if_needed()
        except Exception as error:
            log_if_not_mcp(
                "warning", f"Sampled auto-compaction skipped after failure: {error}"
            )

    async def _maybe_run_sampled_auto_compaction_async(
        self, provider: Any, operation_name: str
    ) -> None:
        """Async variant of sampled auto-compaction failure isolation."""
        if not _should_sample_auto_compaction(operation_name):
            return
        try:
            await provider.compact_if_needed_async()
        except Exception as error:
            log_if_not_mcp(
                "warning", f"Sampled auto-compaction skipped after failure: {error}"
            )

    def shutdown(self, wait: bool = True) -> None:
        """Shutdown the executor with proper cleanup.

        With ``wait``, work queued before the shutdown runs first, for up to
        the drain timeout. If it is still running then, the executor gives up
        on it (see ``_abandon``) and returns without closing its connection.

        Args:
            wait: Whether to wait for pending operations to complete
        """
        try:
            if self._abandoned is None and wait:
                self._wait_for_drain(self._db_executor.submit(lambda: None))
            if self._abandoned is not None:
                # The stuck call may still use its connection: leave it open.
                self._db_executor.shutdown(wait=False, cancel_futures=True)
                return

            # Force close any thread-local connections first
            self._force_close_connections()

            # Shutdown the executor
            self._db_executor.shutdown(wait=wait)

            # Windows-specific: Small delay to allow file handles to be released
            if IS_WINDOWS:
                time.sleep(WINDOWS_FILE_HANDLE_DELAY)

        except Exception as e:
            logger.error(f"Error during executor shutdown: {e}")

    def _wait_for_drain(self, future: Future[Any]) -> bool:
        """Wait up to the drain timeout for a call queued behind all other work.

        Returns False, after giving up on the running call, when it does not
        finish in time. A second Ctrl-C during the wait exits the process.
        """
        deadline = time.monotonic() + self._shutdown_drain_timeout
        with _second_interrupt_exits():
            # Short waits, so the signal handler runs promptly on Windows too,
            # where a lock wait is not interrupted by Ctrl-C.
            while not future.done():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._abandon()
                    return False
                concurrent.futures.wait((future,), min(remaining, _DRAIN_POLL_SECONDS))
        return True

    def _abandon(self) -> None:
        """Give up on the running call: no further call may use this executor."""
        operation = self._running_operation or "unknown"
        self._abandoned = (
            f"Database shutdown stopped waiting after "
            f"{self._shutdown_drain_timeout:g}s for the '{operation}' operation; "
            "its connection was left open. Reopen the database or restart."
        )
        # At interpreter exit, do not wait for it again.
        self._db_executor.exit_drain_seconds = 0
        logger.warning(self._abandoned)

    def _force_close_connections(self) -> None:
        """Force close any thread-local database connections."""

        def close_connection():
            try:
                if hasattr(_executor_local, "connection"):
                    conn = _executor_local.connection
                    if conn and hasattr(conn, "close"):
                        conn.close()
                        logger.debug("Forced close of thread-local connection")
            except Exception as e:
                logger.error(f"Error force-closing connection: {e}")

        # Submit the close operation to the executor thread
        try:
            future = self._db_executor.submit(close_connection)
            future.result(timeout=2.0)  # Short timeout for cleanup
        except Exception as e:
            logger.error(f"Error during force connection close: {e}")

    def clear_thread_local(self) -> None:
        """Clear thread-local storage (for cleanup).

        This should be called when disconnecting to ensure clean state.
        """
        if hasattr(_executor_local, "connection"):
            delattr(_executor_local, "connection")
        if hasattr(_executor_local, "state"):
            delattr(_executor_local, "state")

    def get_last_activity_time(self) -> float | None:
        """Get the last activity time from the executor thread.

        Returns:
            Last activity timestamp, or None if no activity yet
        """

        def get_activity_time():
            state = get_thread_local_state()
            return state.get("last_activity_time", None)

        try:
            future = self._db_executor.submit(get_activity_time)
            return future.result(timeout=1.0)  # Quick operation, short timeout
        except Exception:
            return None
