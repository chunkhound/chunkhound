"""Base class for MCP servers providing common initialization and lifecycle management.

This module provides a base class that handles:
- Service initialization (database, embeddings)
- Configuration validation
- Lifecycle management (startup/shutdown)
- Common error handling patterns

Architecture Note: every transport (stdio, HTTP) inherits from this base
to ensure consistent initialization while respecting protocol-specific constraints.
"""

import asyncio
import copy
import os
import re
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from chunkhound.core import analytics as ch_analytics
from chunkhound.core.config import EmbeddingProviderFactory
from chunkhound.core.config.config import Config
from chunkhound.core.exceptions.core import ConfigurationError
from chunkhound.database_factory import DatabaseServices, create_services
from chunkhound.embeddings import EmbeddingManager
from chunkhound.llm_manager import LLMManager
from chunkhound.providers.database.serial_executor import (
    DatabaseCompactionInProgressError,
    DatabaseRustPipelineInProgressError,
)
from chunkhound.services.directory_indexing_service import (
    DirectoryIndexingError,
    DirectoryIndexingService,
)
from chunkhound.services.realtime import RealtimeStartupStatusTracker
from chunkhound.services.realtime.service import RealtimeIndexingService
from chunkhound.utils import update_check
from chunkhound.utils.logging_guard import log_if_not_mcp
from chunkhound.version import __version__
from chunkhound.watchman_runtime.loader import (
    default_realtime_backend_for_current_install,
)

# Try to import the official MCP SDK; both transports (stdio and HTTP) share
# this availability flag. Deferred/optional so importing this module never
# hard-fails in environments without the SDK installed.
_MCP_AVAILABLE = True
try:  # runtime path
    import mcp.types as types  # noqa: F401
    from mcp.server import Server
    from mcp_types.version import MODERN_PROTOCOL_VERSIONS
except ImportError:  # pragma: no cover - optional dependency path
    _MCP_AVAILABLE = False

if TYPE_CHECKING:  # type-checkers only; avoid runtime hard deps on import
    import mcp.types as types  # noqa: F401
    from mcp.server import Server  # noqa: F401
    from mcp.server.context import ServerRequestContext
    from mcp.server.session import ServerSession

# Imported at module level (not deferred) so tests can patch
# ``chunkhound.mcp_server.base.handle_tool_call`` and have every transport's
# already-registered call_tool handler observe the patched behavior — the
# handler closure below resolves this name from these module globals on
# every call, not from a value captured once at registration time.
from .common import (  # noqa: E402
    handle_tool_call,
    parse_mcp_arguments,
    tool_call_failed,
)

_DATABASE_CLOSE_TIMEOUT_SECONDS = 10.0

# New-version prompt: the key of the request in an InputRequiredResult, and a
# form without fields, since accept, decline and cancel are the only answers.
_NOTICE_KEY = "announce"
_NOTICE_FORM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {},
    "required": [],
}


class MCPServerBase(ABC):
    """Base class for MCP server implementations.

    Provides common initialization, configuration validation, and lifecycle
    management shared by every transport (stdio, HTTP).

    Subclasses must implement:
    - _register_tools(): Register protocol-specific tool handlers
    - run(): Main server execution loop
    """

    # Waits before each retry of an initial scan that failed transiently (a
    # parse worker died). Two retries, three attempts in all.
    _INITIAL_SCAN_RETRY_DELAYS_SECONDS: tuple[float, ...] = (15.0, 60.0)

    # Whether a new-version prompt may use this machine: a standalone prompt on
    # handshake-era connections, and opening the release page on Accept. Only
    # transports whose machine is the user's own set it (stdio, local daemon).
    local_notice_transport = False

    def __init__(self, config: Config, debug_mode: bool = False, args: Any = None):
        """Initialize base MCP server.

        Args:
            config: Validated configuration object
            debug_mode: Enable debug logging to stderr
            args: Original CLI arguments for direct path access
        """
        self.config = config
        self.args = args  # Store original CLI args for direct path access
        self.debug_mode = debug_mode or os.getenv("CHUNKHOUND_DEBUG", "").lower() in (
            "true",
            "1",
            "yes",
        )

        # Service components - initialized lazily or eagerly based on subclass
        self.services: DatabaseServices | None = None
        self.embedding_manager: EmbeddingManager | None = None
        self.llm_manager: LLMManager | None = None
        self.realtime_indexing: RealtimeIndexingService | None = None

        # Constructed once for this server process's lifetime (opt-in via
        # config.analytics.enabled; always a safe, usable object -- see
        # build_recorder()'s docstring). Every tool call shares this one
        # recorder/buffer, matching the design's per-process buffer model.
        self.analytics_recorder = ch_analytics.build_recorder(
            getattr(config, "analytics", None),
            getattr(config, "target_dir", None) or Path.cwd(),
        )

        # Underlying MCP protocol server. Constructed in
        # _register_common_tool_handlers(), which every concrete subclass's
        # _register_tools() calls (stdio, HTTP, and the daemon) so that
        # serve_connection()/build_streamable_http_app() always have a
        # non-None self.server to drive.
        self._initialization_complete = asyncio.Event()
        self.server: Server | None = None

        # Initialization state
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._connect_lock = asyncio.Lock()
        self._provider_close_future: asyncio.Future[None] | None = None

        # Background tasks
        self._deferred_start_task: asyncio.Task | None = None
        self._realtime_start_task: asyncio.Task | None = None
        self._realtime_failure_recorded = False
        self._scan_task: asyncio.Task | None = None
        self._scan_lock = asyncio.Lock()
        # The number of scans started, and the number of the latest scan that
        # succeeded. Both are written under _scan_lock. The initial-scan retry
        # reads _scan_generation without it: on the event loop that read is
        # atomic, and a stale value costs at most one redundant scan.
        self._scan_generation = 0
        self._last_successful_scan_generation = 0
        self._scan_target_path: Path | None = None
        self._startup_failure_message: str | None = None
        self._startup_publish_complete = asyncio.Event()
        if self._realtime_startup_mode() != "daemon":
            self._startup_publish_complete.set()
        self._startup_tracker = RealtimeStartupStatusTracker(
            mode=self._realtime_startup_mode(),
            debug_sink=self._startup_log,
        )
        self._reset_warm_ready_tracking()

        # New-version notification: running prompts and page openers, and the
        # latest (version, monotonic issue time) prompted on a modern connection.
        self._notice_tasks: set[asyncio.Task[Any]] = set()
        self._notice_prompt: tuple[str, float] | None = None

        # Scan progress tracking
        self._scan_progress: dict[str, Any] = {
            "files_processed": 0,
            "chunks_created": 0,
            "is_scanning": False,
            "scan_started_at": None,
            "query_ready_at": None,
            "realtime": RealtimeIndexingService.health_snapshot_for_config(
                config,
                startup_mode=self._realtime_startup_mode(),
            ),
        }

        # Register tools with the underlying MCP server
        self._register_tools()

    def debug_log(self, message: str, *, always: bool = False) -> None:
        """Log to the MCP debug file without risking JSON-RPC corruption."""
        if not (always or self.debug_mode):
            return

        # Write to a file instead of stderr/stdout to preserve JSON-RPC protocol.
        debug_file = os.getenv("CHUNKHOUND_DEBUG_FILE", "/tmp/chunkhound_mcp_debug.log")
        try:
            with open(debug_file, "a") as f:
                timestamp = datetime.now().isoformat()
                f.write(f"[{timestamp}] [MCP] {message}\n")
                f.flush()
        except Exception:
            # Silently fail if we can't write to debug file
            pass

    def _startup_log(self, message: str) -> None:
        """Emit startup breadcrumbs to debug logs and the daemon stderr log path."""
        self.debug_log(message)
        if self._realtime_startup_mode() != "daemon":
            return
        try:
            timestamp = datetime.now().isoformat()
            sys.stderr.write(f"[{timestamp}] [startup] {message}\n")
            sys.stderr.flush()
        except Exception:
            pass

    def _realtime_startup_mode(self) -> str:
        """Return the status mode for startup timing surfaces."""
        return "stdio"

    def _reset_warm_ready_tracking(self) -> None:
        """Reset all warm-ready timing state for a fresh initialization cycle.

        Called at the start of every ``initialize()`` invocation so that
        repeated calls (e.g., after a failed init) produce fresh metrics.
        """
        self._warm_ready_started_monotonic: float | None = None
        self._warm_ready_summary_emitted = False
        self._warm_ready_initial_scan_total_seconds: float | None = None
        self._warm_ready_initial_scan_completed_monotonic: float | None = None
        self._warm_ready_initial_scan_skipped_monotonic: float | None = None
        self._warm_ready_fresh_instance_resync_requested = False
        self._warm_ready_fresh_instance_resync_total_seconds: float | None = None
        self._warm_ready_fresh_instance_resync_completed_monotonic: float | None = None
        self._warm_ready_fresh_instance_resync_outcome: str | None = None
        self._warm_ready_fresh_instance_resync_authoritative = False
        self._warm_ready_double_work_logged = False

    @staticmethod
    def _duration_seconds(
        start_monotonic: float | None,
        end_monotonic: float | None,
    ) -> float | None:
        if start_monotonic is None or end_monotonic is None:
            return None
        return round(max(end_monotonic - start_monotonic, 0.0), 3)

    @staticmethod
    def _format_duration(duration_seconds: float | None) -> str:
        if duration_seconds is None:
            return "n/a"
        return f"{duration_seconds:.3f}s"

    @staticmethod
    def _is_fresh_instance_resync(
        reason: str,
        details: dict[str, Any] | None,
    ) -> bool:
        return (
            reason == "realtime_loss_of_sync"
            and isinstance(details, dict)
            and details.get("loss_of_sync_reason") == "fresh_instance"
        )

    def _warm_ready_window_active(self) -> bool:
        """Return True if the warm-ready measurement window is still open.

        The window opens when ``initialize()`` records the start monotonic
        clock and closes once ``_emit_warm_ready_summary_if_ready()`` has
        fired (i.e., the one-shot summary has been emitted). While the
        window is active, timing logs for resync and scan events include
        ``daemon_visible=True`` so operators see them on stderr.
        """
        return (
            self._warm_ready_started_monotonic is not None
            and not self._warm_ready_summary_emitted
        )

    @staticmethod
    def _is_authoritative_fresh_instance_resync_outcome(outcome: str | None) -> bool:
        return outcome in {"success", "complete", "up_to_date", "embeddings_disabled"}

    def _should_skip_initial_scan_for_startup_fresh_instance(self) -> bool:
        return (
            self._warm_ready_fresh_instance_resync_authoritative
            and self._warm_ready_fresh_instance_resync_completed_monotonic is not None
        )

    def _timing_log(self, message: str, *, daemon_visible: bool = False) -> None:
        formatted = f"warm-ready: {message}"
        if daemon_visible:
            self._startup_log(formatted)
            return
        self.debug_log(formatted)

    def _emit_warm_ready_summary_if_ready(self) -> None:
        """Emit a one-shot timing summary if all scan work has completed.

        Aggregates ``blocking_startup`` (phases tracked by
        ``RealtimeStartupStatusTracker``) with ``warm_ready`` (total
        wall time including deferred initial scan and/or fresh-instance
        resync). Emitted exactly once; subsequent calls are no-ops.
        """
        # Early exit: already emitted, never started, no scan work done,
        # or a pending fresh-instance resync is still in-flight.
        if (
            self._warm_ready_summary_emitted
            or self._warm_ready_started_monotonic is None
            or (
                self._warm_ready_initial_scan_completed_monotonic is None
                and self._warm_ready_initial_scan_skipped_monotonic is None
            )
            or (
                self._warm_ready_fresh_instance_resync_requested
                and self._warm_ready_fresh_instance_resync_completed_monotonic is None
            )
        ):
            return

        startup_snapshot = self._startup_tracker.snapshot()
        blocking_startup = startup_snapshot.get("total_duration_seconds")
        if not isinstance(blocking_startup, (int, float)):
            return

        # Find the latest completion time across initial scan, skip, and resync.
        completed_candidates = [
            v
            for v in [
                self._warm_ready_initial_scan_completed_monotonic,
                self._warm_ready_initial_scan_skipped_monotonic,
                self._warm_ready_fresh_instance_resync_completed_monotonic,
            ]
            if v is not None
        ]
        if not completed_candidates:
            return
        last_adjacent_completed = max(completed_candidates)
        warm_ready_total = self._duration_seconds(
            self._warm_ready_started_monotonic,
            last_adjacent_completed,
        )
        summary_parts = [
            f"blocking_startup={self._format_duration(float(blocking_startup))}",
            f"warm_ready={self._format_duration(warm_ready_total)}",
        ]
        if self._warm_ready_fresh_instance_resync_total_seconds is not None:
            summary_parts.append(
                "fresh_instance_resync="
                f"{self._format_duration(self._warm_ready_fresh_instance_resync_total_seconds)}"
            )
        if self._warm_ready_initial_scan_total_seconds is not None:
            summary_parts.append(
                "initial_scan="
                f"{self._format_duration(self._warm_ready_initial_scan_total_seconds)}"
            )
        self._timing_log(
            "summary " + " ".join(summary_parts),
            daemon_visible=self._realtime_startup_mode() == "daemon",
        )
        self._warm_ready_summary_emitted = True

    def _default_realtime_scan_status(self) -> dict[str, Any]:
        return RealtimeIndexingService.health_snapshot_for_config(
            self.config,
            startup_mode=self._realtime_startup_mode(),
        )

    def _sync_startup_snapshot(self) -> None:
        realtime = copy.deepcopy(
            self._scan_progress.get("realtime") or self._default_realtime_scan_status()
        )
        realtime["startup"] = self._startup_tracker.snapshot()
        self._scan_progress["realtime"] = realtime

    def _start_startup_phase(self, phase_name: str) -> None:
        self._startup_tracker.start_phase(phase_name)
        self._sync_startup_snapshot()

    def _complete_startup_phase(self, phase_name: str) -> None:
        self._startup_tracker.complete_phase(phase_name)
        self._sync_startup_snapshot()

    def _fail_startup(self, message: str, *, phase_name: str | None = None) -> None:
        self._startup_tracker.fail_startup(message, phase_name=phase_name)
        self._sync_startup_snapshot()

    def _complete_startup(self) -> None:
        self._startup_tracker.complete_startup()
        self._sync_startup_snapshot()

    def _mark_startup_exposure_ready(self) -> None:
        self._startup_tracker.mark_exposure_ready()
        self._sync_startup_snapshot()

    def _current_startup_failure_message(self) -> str | None:
        return self._startup_failure_message

    def _resolve_startup_publish_complete(self) -> None:
        """Resolve the daemon publish barrier so waiters stop blocking."""
        self._startup_publish_complete.set()

    async def initialize(self) -> None:
        """Initialize services and database connection.

        This method is idempotent - safe to call multiple times.
        Uses locking to ensure thread-safe initialization.

        Raises:
            ValueError: If required configuration is missing
            Exception: If services fail to initialize
        """
        async with self._init_lock:
            if self._initialized:
                return

            self.debug_log("Starting service initialization")
            update_check.start_background_fetch_if_stale(
                update_check.is_enabled(self.config)
            )
            self._startup_failure_message = None
            self._startup_tracker.reset(self._realtime_startup_mode())
            self._reset_warm_ready_tracking()
            self._warm_ready_started_monotonic = time.monotonic()
            self._scan_progress["realtime"] = self._default_realtime_scan_status()
            self._realtime_failure_recorded = False
            # A start task left from an earlier run belongs to a stopped service.
            self._realtime_start_task = None
            if self._realtime_startup_mode() == "daemon":
                self._startup_publish_complete.clear()
            else:
                self._startup_publish_complete.set()
            self._start_startup_phase("initialize")

            try:
                # Validate database configuration
                if not self.config.database or not self.config.database.path:
                    raise ValueError("Database configuration not initialized")

                db_path = Path(self.config.database.path)
                if not self.config.database.read_only:
                    db_path.parent.mkdir(parents=True, exist_ok=True)

                # Initialize embedding manager
                self.embedding_manager = EmbeddingManager()

                # Setup embedding provider (optional - continue if it fails)
                try:
                    if self.config.embedding:
                        provider = EmbeddingProviderFactory.create_provider(
                            self.config.embedding
                        )
                        self.embedding_manager.register_provider(
                            provider,
                            set_default=True,
                        )
                        self.debug_log(
                            "Embedding provider registered: "
                            f"{self.config.embedding.provider}"
                        )
                except ValueError as e:
                    # API key or configuration issue - expected for search-only usage
                    msg = f"Embedding provider setup skipped: {e}"
                    logger.warning(msg)
                    self.debug_log(msg)
                except Exception as e:
                    # Unexpected error - log but continue
                    msg = f"Unexpected error setting up embedding provider: {e}"
                    logger.error(msg)
                    self.debug_log(msg)

                # Initialize LLM manager with dual providers
                # (optional - continue if it fails)
                try:
                    if self.config.llm:
                        utility_config, synthesis_config = (
                            self.config.llm.get_provider_configs()
                        )
                        self.llm_manager = LLMManager(
                            utility_config,
                            synthesis_config,
                        )
                        self.debug_log(
                            f"LLM providers registered: {self.config.llm.provider} "
                            f"(utility: {utility_config['model']}, "
                            f"synthesis: {synthesis_config['model']})"
                        )
                except (ValueError, ConfigurationError) as e:
                    # API key or configuration issue - expected if LLM not needed
                    msg = f"LLM provider setup skipped: {e}"
                    logger.warning(msg)
                    self.debug_log(msg)
                except Exception as e:
                    # Unexpected error - log but continue
                    msg = f"Unexpected error setting up LLM provider: {e}"
                    logger.error(msg)
                    self.debug_log(msg)

                # Create services using unified factory (lazy connect for fast init)
                self.services = create_services(
                    db_path=db_path,
                    config=self.config,
                    embedding_manager=self.embedding_manager,
                )

                # Determine target path for scanning and watching
                if self.args and hasattr(self.args, "path"):
                    target_path = Path(self.args.path)
                    self.debug_log(f"Using direct path from args: {target_path}")
                else:
                    # Fallback to config resolution (shouldn't happen in normal usage)
                    target_path = self.config.target_dir or db_path.parent.parent
                    self.debug_log(f"Using fallback path resolution: {target_path}")
                self._scan_target_path = self._normalize_requested_target_path(
                    target_path
                )

                # Mark as initialized immediately (tools available)
                self._initialized = True
                self.debug_log("Service initialization complete")
                self._complete_startup_phase("initialize")

                # Defer DB connect + realtime start to background so initialize is fast
                self._deferred_start_task = asyncio.create_task(
                    self._deferred_connect_and_start(self._scan_target_path)
                )
            except Exception as error:
                self._fail_startup(
                    f"Initialization failed: {error}",
                    phase_name="initialize",
                )
                raise

    def _configured_realtime_backend(self) -> str | None:
        """Return the configured realtime backend when it is explicitly supported."""
        try:
            backend = getattr(
                getattr(self.config, "indexing", None), "realtime_backend", None
            )
        except Exception:
            return None
        if backend in {"watchman", "watchdog", "polling"}:
            return str(backend)
        return None

    @staticmethod
    def _normalize_requested_target_path(path: Path) -> Path:
        """Return an absolute target path without resolving junctions/symlinks."""
        return path.expanduser().absolute()

    def _realtime_disabled(self) -> bool:
        """Return whether deferred startup skips realtime and the initial scan."""
        return self.config.database.read_only or not self.config.mcp.realtime_indexing

    def requires_strict_startup_barrier(self) -> bool:
        """Return whether daemon startup must block on realtime readiness."""
        if self._realtime_disabled():
            # Deferred startup skips realtime entirely (no scan, no monitoring
            # task), so there is nothing for the barrier to block on.
            return False
        backend = self._configured_realtime_backend()
        if backend is None:
            backend = default_realtime_backend_for_current_install()
        return backend == "watchman"

    def _set_startup_failure(
        self,
        message: str,
        *,
        phase_name: str | None = None,
    ) -> None:
        """Persist a startup failure for later fail-fast barrier checks."""
        self._startup_failure_message = message
        if phase_name is None:
            current_phase = self._startup_tracker.snapshot().get("current_phase")
            phase_name = current_phase if isinstance(current_phase, str) else None
        self._fail_startup(message, phase_name=phase_name)
        self._record_realtime_failure(message)

    async def _deferred_connect_and_start(self, target_path: Path) -> None:
        """Connect DB and start realtime monitoring in background."""
        try:
            # Ensure services exist
            if not self.services:
                return
            # Connect to database lazily without blocking the event loop.
            self._start_startup_phase("db_connect")
            await self._connect_provider()
            self._complete_startup_phase("db_connect")

            if self.config.database.read_only:
                self.debug_log(
                    "Read-only mode: skipping realtime indexing and initial scan"
                )
                # Read-only sessions have nothing to scan; mark the index queryable now.
                self._scan_progress["query_ready_at"] = datetime.now().isoformat()
                self._complete_startup()
                return

            if not self.config.mcp.realtime_indexing:
                self._startup_log(
                    "mcp.realtime_indexing=false: skipping realtime indexing "
                    "and initial scan"
                )
                # The connect creates a missing database and nothing here fills
                # it, so judge the index by its contents, not by the file.
                stats = await self.services.provider.get_stats_async()
                if stats["files"] == 0:
                    self._scan_progress["scan_error"] = (
                        "The index is empty and mcp.realtime_indexing=false means "
                        "nothing fills it. Stop the MCP server and run "
                        "`chunkhound index`."
                    )
                else:
                    self._scan_progress["query_ready_at"] = datetime.now().isoformat()
                # The daemon completes startup itself after it publishes.
                if self._realtime_startup_mode() == "stdio":
                    self._complete_startup()
                return

            # Start real-time indexing service
            self.debug_log("Starting real-time indexing service (deferred)")
            self._start_startup_phase("realtime_start")
            self.realtime_indexing = RealtimeIndexingService(
                self.services,
                self.config,
                debug_sink=self.debug_log,
                startup_log_sink=self._startup_log,
                status_callback=self._update_realtime_status,
                resync_callback=self._request_realtime_resync,
                startup_tracker=self._startup_tracker,
            )
            monitoring_task = asyncio.create_task(
                self.realtime_indexing.start(target_path)
            )
            self._realtime_start_task = monitoring_task
            monitoring_task.add_done_callback(self._handle_realtime_start_task_done)
            # Schedule background scan AFTER monitoring is confirmed ready
            self._scan_task = asyncio.create_task(
                self._coordinated_initial_scan(target_path, monitoring_task)
            )
        except Exception as e:
            self.debug_log(f"Deferred connect/start failed: {e}")
            self._set_startup_failure(
                f"Deferred connect/start failed: {e}",
            )

    async def await_startup_barrier(self) -> None:
        """Block daemon exposure until strict realtime startup requirements pass.

        Raises:
            RuntimeError: If the startup barrier fails for any reason (Watchman
                not configured, deferred startup not started, task cancelled,
                realtime monitoring not ready, etc.). Daemon must always raise
                rather than silently returning, ensuring the caller sees every
                failure and can trigger graceful shutdown via the finally block.
        """
        self._start_startup_phase("startup_barrier")
        if not self.requires_strict_startup_barrier():
            self._complete_startup_phase("startup_barrier")
            return

        if self._deferred_start_task is None:
            message = "Watchman startup barrier requested before deferred startup began"
            self.debug_log(f"Startup barrier: {message}")
            self._set_startup_failure(message, phase_name="startup_barrier")
            self._record_realtime_failure(message)
            raise RuntimeError(message)

        try:
            await asyncio.shield(self._deferred_start_task)
        except asyncio.CancelledError:
            message = "Watchman deferred startup was cancelled before readiness"
            self.debug_log(f"Startup barrier: {message}")
            self._set_startup_failure(message, phase_name="startup_barrier")
            self._record_realtime_failure(message)
            raise RuntimeError(message)

        if self._startup_failure_message is not None:
            msg = self._startup_failure_message
            self.debug_log(f"Startup barrier: {msg}")
            self._set_startup_failure(msg, phase_name="startup_barrier")
            self._record_realtime_failure(msg)
            raise RuntimeError(msg)

        if self._realtime_start_task is None:
            message = (
                "Watchman startup barrier requested but realtime startup task "
                "was never created"
            )
            self.debug_log(f"Startup barrier: {message}")
            self._set_startup_failure(message, phase_name="startup_barrier")
            self._record_realtime_failure(message)
            raise RuntimeError(message)

        try:
            await asyncio.shield(self._realtime_start_task)
        except asyncio.CancelledError:
            message = "Watchman realtime startup was cancelled before readiness"
            self.debug_log(f"Startup barrier: {message}")
            self._set_startup_failure(message, phase_name="startup_barrier")
            self._record_realtime_failure(message)
            raise RuntimeError(message)
        except Exception as error:
            message = self._startup_failure_message or str(error)
            self.debug_log(f"Startup barrier: {message}")
            self._set_startup_failure(message, phase_name="startup_barrier")
            self._record_realtime_failure(message)
            raise RuntimeError(message)

        startup_failure_message = self._current_startup_failure_message()
        if startup_failure_message is not None:
            msg = startup_failure_message
            self.debug_log(f"Startup barrier: {msg}")
            self._set_startup_failure(msg, phase_name="startup_barrier")
            self._record_realtime_failure(msg)
            raise RuntimeError(msg)

        if (
            self.realtime_indexing is None
            or not self.realtime_indexing.monitoring_ready.is_set()
        ):
            message = "Watchman startup finished without monitoring readiness"
            self.debug_log(f"Startup barrier: {message}")
            self._set_startup_failure(message, phase_name="startup_barrier")
            self._record_realtime_failure(message)
            raise RuntimeError(message)
        self._complete_startup_phase("startup_barrier")

    async def _coordinated_initial_scan(
        self, target_path: Path, monitoring_task: asyncio.Task[Any]
    ) -> None:
        """Perform initial scan after monitoring is confirmed ready."""
        realtime_indexing = self.realtime_indexing
        if realtime_indexing is None:
            raise RuntimeError(
                "Initial scan requested before realtime indexing was initialized"
            )

        ready_task = asyncio.create_task(realtime_indexing.monitoring_ready.wait())
        try:
            timeout = realtime_indexing._MONITORING_READY_TIMEOUT_SECONDS
            done, pending = await asyncio.wait(
                {ready_task, monitoring_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if ready_task in done:
                daemon_visible = self._realtime_startup_mode() == "daemon"
                monitoring_ready_monotonic = time.monotonic()
                publish_wait_started_monotonic = monitoring_ready_monotonic
                if self._realtime_startup_mode() == "daemon":
                    if not self._startup_publish_complete.is_set():
                        self.debug_log(
                            "Monitoring confirmed ready; waiting for daemon publish "
                            "before initial scan"
                        )
                    await self._startup_publish_complete.wait()
                    if self._startup_failure_message is not None:
                        self.debug_log(
                            "Daemon publish never completed; skipping initial scan"
                        )
                        return
                publish_wait_duration = self._duration_seconds(
                    publish_wait_started_monotonic,
                    time.monotonic(),
                )
                self._timing_log(
                    "initial scan coordination "
                    f"monitoring_ready_to_publish={self._format_duration(publish_wait_duration)}",
                    daemon_visible=daemon_visible,
                )
                self.debug_log("Monitoring confirmed ready, coordinating initial scan")
                # Add small delay to ensure any startup files are captured
                # by monitoring.
                self._timing_log(
                    "initial scan coordination settle_sleep=1.000s",
                    daemon_visible=daemon_visible,
                )
                settle_sleep_started_monotonic = time.monotonic()
                await asyncio.sleep(1.0)
                settle_sleep_duration = self._duration_seconds(
                    settle_sleep_started_monotonic,
                    time.monotonic(),
                )
                self._timing_log(
                    "initial scan coordination "
                    f"settle_sleep_completed={self._format_duration(settle_sleep_duration)}",
                    daemon_visible=daemon_visible,
                )
                if self._should_skip_initial_scan_for_startup_fresh_instance():
                    self._warm_ready_initial_scan_skipped_monotonic = time.monotonic()
                    self._timing_log(
                        "startup reused successful fresh-instance reconciliation "
                        "and skipped the deferred initial scan",
                        daemon_visible=daemon_visible,
                    )
                    self._emit_warm_ready_summary_if_ready()
                    return
                if (
                    self._warm_ready_fresh_instance_resync_total_seconds is not None
                    and not self._warm_ready_double_work_logged
                ):
                    self._timing_log(
                        "startup paid both fresh-instance resync and initial scan "
                        "back-to-back",
                        daemon_visible=daemon_visible,
                    )
                    self._warm_ready_double_work_logged = True
                self.debug_log("Monitoring confirmed ready, starting initial scan")
                initial_scan_started_monotonic = time.monotonic()
                monitoring_ready_to_scan_start = self._duration_seconds(
                    monitoring_ready_monotonic,
                    initial_scan_started_monotonic,
                )
                self._timing_log(
                    "initial scan starting "
                    "monitoring_ready_to_scan_start="
                    f"{self._format_duration(monitoring_ready_to_scan_start)}",
                    daemon_visible=daemon_visible,
                )
            elif monitoring_task in done:
                try:
                    monitoring_task.result()
                except Exception as e:
                    self.debug_log(
                        f"Realtime startup failed before monitoring readiness: {e}"
                    )
                    self._record_realtime_failure(f"Realtime startup failed: {e}")
                    if self.requires_strict_startup_barrier():
                        self.debug_log(
                            "Strict realtime startup barrier failed; "
                            "skipping initial scan"
                        )
                        return
                else:
                    self.debug_log(
                        "Realtime startup completed without monitoring readiness; "
                        "proceeding with initial scan"
                    )
            else:
                self.debug_log(
                    "Monitoring setup timeout - proceeding with initial scan anyway"
                )
                for task in pending:
                    if task is not monitoring_task:
                        task.cancel()

            await self._run_initial_scan_with_retry(target_path)
            if ready_task in done:
                initial_scan_completed_monotonic = time.monotonic()
                initial_scan_total_duration = self._duration_seconds(
                    monitoring_ready_monotonic,
                    initial_scan_completed_monotonic,
                )
                self._timing_log(
                    "initial scan completed "
                    f"total={self._format_duration(initial_scan_total_duration)}",
                    daemon_visible=daemon_visible,
                )
                self._warm_ready_initial_scan_total_seconds = (
                    initial_scan_total_duration
                )
                self._warm_ready_initial_scan_completed_monotonic = (
                    initial_scan_completed_monotonic
                )
                self._emit_warm_ready_summary_if_ready()
        finally:
            if not ready_task.done():
                ready_task.cancel()
                try:
                    await ready_task
                except asyncio.CancelledError:
                    pass

    def _update_realtime_status(self, status: dict[str, Any]) -> None:
        """Persist the latest realtime snapshot for daemon status surfaces."""
        realtime = copy.deepcopy(status)
        realtime["startup"] = self._startup_tracker.snapshot()
        self._scan_progress["realtime"] = realtime

    def _current_scan_progress(self) -> dict[str, Any]:
        """scan_progress for a status read, with the realtime section built now.

        The realtime service publishes its snapshot only when it records
        something, so between publishes the published section can show a
        drained queue as `busy` and cannot show `stalled`. A status
        read therefore takes the service's state as of now. It keeps the
        published section while the service has not started cleanly, once a
        realtime failure was recorded (that record exists only in the published
        section), and if building the snapshot fails: status must never break
        a status read. Nothing is written back.
        """
        service = self.realtime_indexing
        task = self._realtime_start_task
        if (
            service is None
            or task is None
            or not task.done()
            or task.cancelled()
            or task.exception() is not None
            or self._realtime_failure_recorded
        ):
            return self._scan_progress
        try:
            realtime = service.health_snapshot()
            realtime["startup"] = self._startup_tracker.snapshot()
        except Exception as error:
            self.debug_log(f"Realtime status read used the published one: {error}")
            return self._scan_progress
        return {**self._scan_progress, "realtime": realtime}

    def _scan_progress_for_tool(self, tool_name: str) -> dict[str, Any]:
        """The scan_progress a tool call gets; only daemon_status reads it."""
        if tool_name == "daemon_status":
            return self._current_scan_progress()
        return self._scan_progress

    def _record_realtime_failure(self, message: str) -> None:
        """Persist a startup failure into the shared realtime status snapshot."""
        self._realtime_failure_recorded = True
        realtime = copy.deepcopy(
            self._scan_progress.get("realtime") or self._default_realtime_scan_status()
        )
        realtime["service_state"] = "degraded"
        realtime["last_error"] = message
        realtime["last_error_at"] = datetime.now().isoformat()
        realtime["startup"] = self._startup_tracker.snapshot()
        self._scan_progress["realtime"] = realtime

    def _handle_realtime_start_task_done(self, task: asyncio.Task) -> None:
        """Capture realtime startup task failures so they are never silent."""
        if task.cancelled():
            if self._startup_tracker.snapshot()["state"] == "running":
                self._set_startup_failure(
                    "Realtime startup task was cancelled before completion",
                    phase_name="realtime_start",
                )
            return

        try:
            exc = task.exception()
        except Exception as error:
            self.debug_log(f"Failed to inspect realtime startup task: {error}")
            return

        if exc is None:
            if self._realtime_startup_mode() == "stdio":
                self._complete_startup()
            return

        self.debug_log(f"Realtime startup task failed: {exc}")
        self._set_startup_failure(
            f"Realtime startup task failed: {exc}",
            phase_name="realtime_start",
        )

    async def _request_realtime_resync(
        self, reason: str, details: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Run a serialized reconciliation scan and return the embed result."""
        if not self._scan_target_path:
            raise RuntimeError("Realtime resync requested before target path resolved")

        resync_started_monotonic = time.monotonic()
        loss_of_sync_reason = (
            details.get("loss_of_sync_reason") if isinstance(details, dict) else None
        )
        is_fresh_instance = self._is_fresh_instance_resync(reason, details)
        daemon_visible = self._realtime_startup_mode() == "daemon" and (
            self._warm_ready_window_active()
        )
        if is_fresh_instance and daemon_visible:
            self._warm_ready_fresh_instance_resync_requested = True
        detail_suffix = f" details={details}" if details else ""
        self.debug_log(f"Realtime resync requested: reason={reason}{detail_suffix}")
        self._timing_log(
            "realtime resync requested "
            f"reason={reason} loss_of_sync_reason={loss_of_sync_reason or 'none'} "
            f"fresh_instance={is_fresh_instance}",
            daemon_visible=daemon_visible,
        )
        resync_outcome = "scan_only"
        try:
            rescan_started_monotonic = time.monotonic()
            self._timing_log(
                "realtime resync directory scan starting "
                f"reason={reason} loss_of_sync_reason={loss_of_sync_reason or 'none'}",
                daemon_visible=daemon_visible,
            )
            await self._run_directory_scan(
                self._scan_target_path,
                trigger="realtime_resync",
                reason=reason,
                no_embeddings=True,
            )
            rescan_duration = self._duration_seconds(
                rescan_started_monotonic,
                time.monotonic(),
            )
            self._timing_log(
                "realtime resync directory scan completed "
                f"reason={reason} duration={self._format_duration(rescan_duration)}",
                daemon_visible=daemon_visible,
            )
            if self.services is None:
                return None
            embeddings_disabled = getattr(self.config, "embeddings_disabled", False)
            if not isinstance(embeddings_disabled, bool):
                embeddings_disabled = False
            if embeddings_disabled:
                resync_outcome = "embeddings_disabled"
                self._timing_log(
                    "realtime resync embedding follow-up skipped "
                    "reason=embeddings_disabled",
                    daemon_visible=daemon_visible,
                )
                self.debug_log(
                    "Realtime resync embedding follow-up skipped: "
                    "embeddings explicitly disabled"
                )
                return {
                    "status": "complete",
                    "generated": 0,
                    "message": "Embeddings explicitly disabled",
                }

            exclude_patterns = list(getattr(self.config.indexing, "exclude", []) or [])
            embed_started_monotonic = time.monotonic()
            self._timing_log(
                "realtime resync embedding follow-up starting "
                f"reason={reason} loss_of_sync_reason={loss_of_sync_reason or 'none'}",
                daemon_visible=daemon_visible,
            )
            embed_result = await (
                self.services.indexing_coordinator.generate_missing_embeddings(
                    exclude_patterns=exclude_patterns
                )
            )
            generated = embed_result.get("generated", 0)
            resync_outcome = str(embed_result.get("status") or "unknown")
            embed_duration = self._duration_seconds(
                embed_started_monotonic,
                time.monotonic(),
            )
            self._timing_log(
                "realtime resync embedding follow-up completed "
                "duration="
                f"{self._format_duration(embed_duration)} "
                f"status={embed_result.get('status')} generated={generated}",
                daemon_visible=daemon_visible,
            )
            self.debug_log(
                "Realtime resync embedding follow-up completed: "
                f"status={embed_result.get('status')} generated={generated}"
            )
            return embed_result
        except Exception:
            resync_outcome = "error"
            raise
        finally:
            resync_completed_monotonic = time.monotonic()
            total_duration = self._duration_seconds(
                resync_started_monotonic,
                resync_completed_monotonic,
            )
            self._timing_log(
                "realtime resync completed "
                f"reason={reason} loss_of_sync_reason={loss_of_sync_reason or 'none'} "
                f"fresh_instance={is_fresh_instance} outcome={resync_outcome} "
                f"total={self._format_duration(total_duration)}",
                daemon_visible=daemon_visible,
            )
            if is_fresh_instance and daemon_visible:
                self._warm_ready_fresh_instance_resync_total_seconds = total_duration
                self._warm_ready_fresh_instance_resync_completed_monotonic = (
                    resync_completed_monotonic
                )
                self._warm_ready_fresh_instance_resync_outcome = resync_outcome
                self._warm_ready_fresh_instance_resync_authoritative = (
                    self._is_authoritative_fresh_instance_resync_outcome(resync_outcome)
                )
                self._emit_warm_ready_summary_if_ready()

    async def _run_initial_scan_with_retry(self, target_path: Path) -> None:
        """Run the initial scan, retrying it after a transient failure.

        A scan fails transiently when a parse worker dies. The
        worker pool is replaced at that point, so a later scan can succeed,
        but nothing else would scan again until a realtime resync. Retries
        wait _INITIAL_SCAN_RETRY_DELAYS_SECONDS first, and a retry is skipped
        when a newer scan has succeeded meanwhile. A retry also runs the
        missing-embedding pass: the failed run may have committed files
        without embeddings, which the retry skips as unchanged.

        Raises:
            Exception: A non-transient failure at once, or the last transient
                failure once every retry has failed. scan_error stays set.
        """
        delays = self._INITIAL_SCAN_RETRY_DELAYS_SECONDS
        daemon_visible = self._realtime_startup_mode() == "daemon"
        try:
            await self._run_directory_scan(target_path, trigger="initial")
            return
        except DirectoryIndexingError as error:
            if not error.transient or not delays:
                raise
            last_error = error
        for attempt, delay in enumerate(delays, start=1):
            failed_generation = self._scan_generation
            self._timing_log(
                "initial scan failed transiently; "
                f"retry {attempt}/{len(delays)} in {delay:.0f}s error={last_error}",
                daemon_visible=daemon_visible,
            )
            await asyncio.sleep(delay)
            try:
                await self._run_directory_scan(
                    target_path,
                    trigger="initial",
                    reason=f"retry {attempt}/{len(delays)}",
                    superseded_after=failed_generation,
                    check_missing_embeddings=True,
                )
                return
            except DirectoryIndexingError as error:
                if not error.transient:
                    raise
                last_error = error
        raise last_error

    async def _run_directory_scan(
        self,
        target_path: Path,
        trigger: str,
        reason: str | None = None,
        no_embeddings: bool = False,
        superseded_after: int | None = None,
        check_missing_embeddings: bool = False,
    ) -> bool:
        """Perform an initial or reconciliation scan without overlapping other scans.

        Args:
            target_path: Directory to scan.
            trigger: Label for logs ("initial", "realtime_resync").
            reason: Optional detail for logs.
            no_embeddings: Skip embedding generation.
            superseded_after: A scan generation. If a scan started after it
                has succeeded by the time this one holds the lock, this scan
                is skipped: that scan already brought the index up to date.
            check_missing_embeddings: Always run the missing-embedding pass;
                see DirectoryIndexingService.process_directory().

        Returns:
            True if the scan ran and succeeded, False if it was skipped.

        Raises:
            Exception: Whatever the scan raised, after recording scan_error.
        """
        scan_lock_wait_started_monotonic = time.monotonic()
        daemon_visible = self._realtime_startup_mode() == "daemon" and (
            trigger == "initial" or self._warm_ready_window_active()
        )
        async with self._scan_lock:
            if (
                superseded_after is not None
                and self._last_successful_scan_generation > superseded_after
            ):
                self._timing_log(
                    "directory scan skipped: a newer scan succeeded "
                    f"trigger={trigger} reason={reason or 'none'}",
                    daemon_visible=daemon_visible,
                )
                return False
            self._scan_generation += 1
            generation = self._scan_generation
            execution_started_monotonic = time.monotonic()
            lock_wait_duration = self._duration_seconds(
                scan_lock_wait_started_monotonic,
                execution_started_monotonic,
            )
            self._timing_log(
                "directory scan lock acquired "
                f"trigger={trigger} reason={reason or 'none'} "
                f"wait={self._format_duration(lock_wait_duration)}",
                daemon_visible=daemon_visible,
            )
            try:
                self._scan_progress["is_scanning"] = True
                self._scan_progress["scan_started_at"] = datetime.now().isoformat()
                self._scan_progress["scan_error"] = None
                self.debug_log(
                    f"Starting {trigger} directory scan"
                    + (f" ({reason})" if reason else "")
                )

                # Progress callback to update scan state
                def progress_callback(message: str) -> None:
                    # Parse progress messages to update counters
                    if "files processed" in message:
                        # Extract numbers from progress messages

                        match = re.search(
                            r"(\d+) files processed.*?(\d+) chunks", message
                        )
                        if match:
                            self._scan_progress["files_processed"] = int(match.group(1))
                            self._scan_progress["chunks_created"] = int(match.group(2))
                    self.debug_log(message)

                # Create indexing service for background scan
                services = self.services
                if services is None:
                    raise RuntimeError("Services were not initialized before scanning")
                indexing_service = DirectoryIndexingService(
                    indexing_coordinator=services.indexing_coordinator,
                    config=self.config,
                    progress_callback=progress_callback,
                )

                # Perform scan with lower priority
                stats = await indexing_service.process_directory(
                    target_path,
                    no_embeddings=no_embeddings,
                    check_missing_embeddings=check_missing_embeddings,
                )

                # Update final stats
                self._scan_progress.update(
                    {
                        "files_processed": stats.files_processed,
                        "chunks_created": stats.chunks_created,
                        "is_scanning": False,
                        "query_ready_at": datetime.now().isoformat(),
                    }
                )

                self.debug_log(
                    f"{trigger} scan completed: "
                    f"{stats.files_processed} files, {stats.chunks_created} chunks"
                )
                execution_duration = self._duration_seconds(
                    execution_started_monotonic,
                    time.monotonic(),
                )
                self._timing_log(
                    "directory scan completed "
                    f"trigger={trigger} reason={reason or 'none'} "
                    f"duration={self._format_duration(execution_duration)} "
                    f"files={stats.files_processed} chunks={stats.chunks_created}",
                    daemon_visible=daemon_visible,
                )
                self._last_successful_scan_generation = generation
                return True

            except Exception as e:
                self.debug_log(f"{trigger} scan failed: {e}")
                self._scan_progress["is_scanning"] = False
                self._scan_progress["scan_error"] = str(e)
                execution_duration = self._duration_seconds(
                    execution_started_monotonic,
                    time.monotonic(),
                )
                self._timing_log(
                    "directory scan failed "
                    f"trigger={trigger} reason={reason or 'none'} "
                    f"duration={self._format_duration(execution_duration)} "
                    f"error={e}",
                    daemon_visible=daemon_visible,
                )
                raise

    def _close_provider_in_background(self) -> asyncio.Future[None]:
        """Start or reuse the provider close attempt on a daemon thread."""
        if self._provider_close_future is not None:
            return self._provider_close_future

        if self.services is None:
            raise RuntimeError("Services not initialized")

        provider = self.services.provider
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        def _complete_with_result() -> None:
            if not future.done():
                future.set_result(None)

        def _complete_with_exception(error: Exception) -> None:
            if not future.done():
                future.set_exception(error)

        def _try_call_soon_threadsafe(callback: Callable[[], None]) -> None:
            """Call loop.call_soon_threadsafe safely, even after loop is closed.

            The daemon thread may outlive the event loop (cleanup timed out,
            provider.close() is still running on the background thread).
            call_soon_threadsafe on a closed loop raises RuntimeError;
            we swallow it here since the future is already done/abandoned.
            """
            try:
                loop.call_soon_threadsafe(callback)
            except RuntimeError:
                pass

        def _run_close() -> None:
            error: Exception | None = None
            try:
                # close() is the authoritative cleanup API when available.
                # Do not fall back to disconnect() after a close() failure: some
                # providers implement close() by delegating to disconnect(), so a
                # fallback would hide the original error and risk double teardown.
                if hasattr(provider, "close"):
                    provider.close()
                else:
                    provider.disconnect()
            except Exception as exc:
                error = exc
                self.debug_log(
                    f"Provider close on daemon thread failed: {exc}",
                    always=True,
                )
            if error is not None:
                _try_call_soon_threadsafe(lambda: _complete_with_exception(error))
            else:
                _try_call_soon_threadsafe(_complete_with_result)

        threading.Thread(target=_run_close, daemon=True).start()
        self._provider_close_future = future
        return future

    async def cleanup(self) -> None:
        """Clean up resources and start at most one provider close attempt.

        The timeout only bounds how long each cleanup call waits. A blocking
        synchronous provider close keeps running on its daemon thread, and later
        cleanup calls reuse that same in-flight attempt instead of starting a
        second one.
        """
        # First, so that a prompt nobody answered is recorded as not delivered.
        notice_tasks = list(self._notice_tasks)
        for notice_task in notice_tasks:
            notice_task.cancel()
        await asyncio.gather(*notice_tasks, return_exceptions=True)

        if (
            self._deferred_start_task is not None
            and not self._deferred_start_task.done()
        ):
            self.debug_log("Cancelling deferred realtime startup task")
            self._deferred_start_task.cancel()
            try:
                await self._deferred_start_task
            except asyncio.CancelledError:
                pass

        if (
            self._realtime_start_task is not None
            and not self._realtime_start_task.done()
        ):
            self.debug_log("Cancelling realtime start task")
            self._realtime_start_task.cancel()
            try:
                await self._realtime_start_task
            except asyncio.CancelledError:
                pass

        # Cancel background scan task if still running
        if self._scan_task is not None and not self._scan_task.done():
            self.debug_log("Cancelling background scan task")
            self._scan_task.cancel()
            try:
                await self._scan_task
            except asyncio.CancelledError:
                pass

        # Stop real-time indexing
        if self.realtime_indexing:
            self.debug_log("Stopping real-time indexing service")
            await self.realtime_indexing.stop()

        if self.services and (
            self.services.provider.is_connected
            or self._provider_close_future is not None
        ):
            self.debug_log("Closing database connection")
            # Run sync provider cleanup on a dedicated daemon thread so cleanup()
            # never depends on asyncio's default executor shutdown behavior.
            try:
                await asyncio.wait_for(
                    asyncio.shield(self._close_provider_in_background()),
                    timeout=_DATABASE_CLOSE_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                self.debug_log(
                    "Database close exceeded "
                    f"{_DATABASE_CLOSE_TIMEOUT_SECONDS:.1f}s and will continue in "
                    "the background daemon thread",
                    always=True,
                )
            except Exception as e:
                self.debug_log(f"Database close failed: {e}", always=True)
            finally:
                self._initialized = False

        # Best-effort final flush, bounded so a slow/unreachable S3 endpoint
        # can never hang server shutdown. Deliberately a plain synchronous
        # call, not asyncio.to_thread: AnalyticsRecorder.shutdown() already
        # bounds its own blocking time in Rust via timeout_ms, and
        # asyncio.to_thread's own completion signaling depends on
        # call_soon_threadsafe succeeding -- a dependency this path doesn't
        # need and that can itself hang if the loop is already shutting down
        # (see test_cleanup_ignores_closed_loop_race_when_close_thread_finishes,
        # which mocks call_soon_threadsafe to fail for exactly this reason).
        # A hard kill (SIGKILL) skips this entirely and relies on the orphan
        # sweep on a subsequent process's startup instead.
        ch_analytics.shutdown(self.analytics_recorder)

    async def ensure_tool_services(self, tool_name: str) -> DatabaseServices:
        """Return services for one tool without conflating daemon and DB lifecycles.

        Non-DB tools must not trigger provider reconnect/open work. The daemon
        can serve multiple MCP clients while one authoritative provider instance
        owns the database lifecycle.
        """
        if not self.services:
            raise RuntimeError("Services not initialized. Call initialize() first.")
        from chunkhound.mcp_server.tools import tool_requires_db

        if tool_requires_db(tool_name):
            await self._connect_provider()
        return self.services

    async def _connect_provider(self) -> None:
        """Connect the database provider if not already connected.

        Uses a lock to prevent concurrent connect() calls which would
        leak a DuckDB connection handle.

        During DuckDB compaction, or while the Rust indexing pipeline owns
        write access to the database file, the connection is temporarily
        closed (is_connected \u2192 False).  Non-DB tools (daemon_status,
        websearch, git history diff search) are handled by
        ensure_tool_services() which skips reconnect for tools without
        *requires_db*.

        For DB-backed tools the compaction/Rust-pipeline guard in the
        provider raises DatabaseCompactionInProgressError /
        DatabaseRustPipelineInProgressError, which we re-raise so the
        calling MCP tool handler returns an explicit error instead of
        silently returning empty results.  _compact_finalize() /
        run_rust_indexing_phase() restore the connection when the
        respective owner finishes.
        """
        assert self.services is not None
        if self.services.provider.is_connected:
            return
        async with self._connect_lock:
            if not self.services.provider.is_connected:
                loop = asyncio.get_running_loop()
                try:
                    await loop.run_in_executor(None, self.services.provider.connect)
                except DatabaseCompactionInProgressError:
                    log_if_not_mcp(
                        "info",
                        "Database compaction in progress \u2014 DB-backed MCP tools "
                        "will be unavailable until compaction finishes. "
                        "Non-DB tools (daemon_status, websearch) are unaffected.",
                    )
                    raise
                except DatabaseRustPipelineInProgressError:
                    log_if_not_mcp(
                        "info",
                        "Rust indexing pipeline owns the database \u2014 DB-backed MCP "
                        "tools will be unavailable until it finishes. "
                        "Non-DB tools (daemon_status, websearch) are unaffected.",
                    )
                    raise

    def ensure_embedding_manager(self) -> EmbeddingManager:
        """Ensure embedding manager is available and has providers.

        Returns:
            EmbeddingManager instance

        Raises:
            RuntimeError: If no embedding providers are available
        """
        if not self.embedding_manager or not self.embedding_manager.list_providers():
            raise RuntimeError(
                "No embedding providers available. Configure an embedding provider "
                "in .chunkhound.json or set "
                "CHUNKHOUND_EMBEDDING__API_KEY environment variable."
            )
        return self.embedding_manager

    def _build_filtered_tool_dicts(self) -> list[dict[str, Any]]:
        """Build a JSON-serialisable list of available tool schemas.

        Filters tools based on embedding/LLM/reranker availability and
        dynamically restricts schema enums when capabilities are unavailable.

        Returns:
            List of dicts with keys ``name``, ``description``, ``inputSchema``.
        """
        from .common import has_reranker_support
        from .tools import TOOL_REGISTRY

        tools = []
        for tool_name, tool in TOOL_REGISTRY.items():
            if tool.requires_embeddings and (
                not self.embedding_manager
                or not self.embedding_manager.list_providers()
            ):
                continue
            if tool.requires_llm and not self.llm_manager:
                continue
            if tool.requires_reranker and not has_reranker_support(
                self.embedding_manager
            ):
                continue

            tool_params = copy.deepcopy(tool.parameters)
            description = tool.description

            if tool_name == "search":
                if (
                    not self.embedding_manager
                    or not self.embedding_manager.list_providers()
                ):
                    if "type" in tool_params.get("properties", {}):
                        tool_params["properties"]["type"]["enum"] = ["regex"]
                if not self.llm_manager:
                    from .tools import SEARCH_DESCRIPTION_NO_RESEARCH

                    description = SEARCH_DESCRIPTION_NO_RESEARCH

            tools.append(
                {
                    "name": tool_name,
                    "description": description,
                    "inputSchema": tool_params,
                }
            )

        filtered_count = len(TOOL_REGISTRY) - len(tools)
        if filtered_count > 0:
            has_llm = self.llm_manager is not None
            has_emb = self.embedding_manager is not None and bool(
                self.embedding_manager.list_providers()
            )
            has_reranker = has_reranker_support(self.embedding_manager)
            if debug_log := getattr(self, "debug_log", None):
                debug_log(
                    f"{filtered_count} tool(s) hidden due to missing capabilities "
                    f"(llm={'yes' if has_llm else 'no'}, "
                    f"embeddings={'yes' if has_emb else 'no'}, "
                    f"reranker={'yes' if has_reranker else 'no'})"
                )

        return tools

    def _validate_advertised_tool_arguments(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> str | None:
        """Validate arguments against the schema advertised via tools/list.

        The MCP SDK 2.x no longer validates ``tools/call`` arguments, so do it
        here. Uses ``_build_filtered_tool_dicts()`` -- the same source as
        ``build_available_tools()`` -- so validation cannot diverge from what
        clients are shown. Tools that are not advertised (unknown or hidden by
        missing capabilities) are left to ``handle_tool_call``'s own error path.
        """
        from jsonschema import ValidationError
        from jsonschema.validators import validator_for

        schema = next(
            (
                d["inputSchema"]
                for d in self._build_filtered_tool_dicts()
                if d["name"] == tool_name
            ),
            None,
        )
        if schema is None:
            return None
        try:
            # Skip validate()'s per-call check_schema(): the schema is ours.
            validator_for(schema)(schema).validate(arguments)
        except ValidationError as e:
            return e.message
        return None

    def _update_notice_step(
        self,
        ctx: ServerRequestContext[Any, Any],
        params: types.CallToolRequestParams,
    ) -> types.InputRequiredResult | None:
        """Tell the user about a newer release, if one is due. Never raises.

        Form elicitation is the only channel. Eligibility depends on protocol
        version, declared capability and transport, never on who the client is.

        Returns:
            On a modern (2026-07-28) connection with a due notice, the result to
            return instead of running the tool; the client answers and retries.
            Otherwise ``None``: run the tool now.
        """
        try:
            enabled = update_check.is_enabled(self.config)
            if update_check.is_check_disabled(enabled):
                return None
            update_check.start_background_fetch_if_stale(enabled)

            if params.input_responses is not None:
                # A retry never announces again, so it cannot loop.
                self._handle_notice_answer(params.input_responses)
                return None

            session = ctx.session
            if not update_check.declares_form_elicitation(session.client_capabilities):
                return None
            if ctx.protocol_version in MODERN_PROTOCOL_VERSIONS:
                return self._modern_notice_prompt()
            if self.local_notice_transport and self._standalone_channel_usable(session):
                self._start_standalone_notice(session)
        except Exception as e:
            self.debug_log(f"Update notice failed: {e}")
        return None

    @staticmethod
    def _standalone_channel_usable(session: ServerSession) -> bool:
        """Whether the server can send a request outside of any client request.

        ``ServerSession.can_send_request`` covers only the request-scoped
        channel, and the SDK exposes the connection only as a private attribute.
        """
        return session._connection.has_standalone_channel

    def _modern_notice_prompt(self) -> types.InputRequiredResult | None:
        version = update_check.reserve()
        message = update_check.prompt_text(version) if version else None
        if version is None or message is None:
            return None
        self._notice_prompt = (version, time.monotonic())
        return types.InputRequiredResult(
            result_type="input_required",
            input_requests={
                _NOTICE_KEY: types.ElicitRequest(
                    params=types.ElicitRequestFormParams(
                        message=message, requested_schema=_NOTICE_FORM_SCHEMA
                    )
                )
            },
        )

    def _handle_notice_answer(self, responses: types.InputResponses) -> None:
        """Open the release page for an Accept of a prompt this process issued."""
        answer = responses.get(_NOTICE_KEY)
        if answer is None:
            return
        # Any answer uses up the prompt, so a replayed Accept opens nothing.
        prompt, self._notice_prompt = self._notice_prompt, None
        if prompt is None or not self.local_notice_transport:
            return
        if not isinstance(answer, types.ElicitResult) or answer.action != "accept":
            return
        version, issued_at = prompt
        if time.monotonic() - issued_at >= update_check.ACCEPT_MAX_AGE_SECONDS:
            return
        if update_check.accept_allowed_2026(version):
            self._open_release_page(version)

    def _start_standalone_notice(self, session: ServerSession) -> None:
        """Prompt in the background; the tool call does not wait for the answer."""
        version = update_check.reserve()
        message = update_check.prompt_text(version) if version else None
        if version is None or message is None:
            return

        def on_done(prompt: asyncio.Task[types.ElicitResult]) -> None:
            # A callback also runs for a task cancelled before its first step.
            if prompt.cancelled() or prompt.exception() is not None:
                update_check.mark_failure(version)
            elif prompt.result().action == "accept":
                self._open_release_page(version)

        self._track_notice_task(
            asyncio.create_task(
                session.elicit_form(
                    message, _NOTICE_FORM_SCHEMA, related_request_id=None
                )
            )
        ).add_done_callback(on_done)

    def _open_release_page(self, version: str) -> None:
        self._track_notice_task(
            asyncio.create_task(
                asyncio.to_thread(update_check.open_release_page, version)
            )
        )

    def _track_notice_task[T](self, task: asyncio.Task[T]) -> asyncio.Task[T]:
        """Keep a strong reference until done; ``cleanup`` cancels the rest."""
        self._notice_tasks.add(task)
        task.add_done_callback(self._notice_tasks.discard)
        return task

    def _register_common_tool_handlers(self) -> None:
        """Build the shared SDK Server with tool-call/list-tools callbacks.

        This is the single place in the codebase that builds an
        ``mcp.server.Server``. Every transport (daemon, stdio, HTTP) reaches
        it only through the inherited ``serve_connection()`` /
        ``build_streamable_http_app()`` methods below -- none of them import
        ``mcp`` directly.
        """
        if not _MCP_AVAILABLE:
            return  # no-op when SDK not available

        def _validation_error_result(message: str) -> types.CallToolResult:
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text", text=f"Input validation error: {message}"
                    )
                ],
                is_error=True,
            )

        async def on_call_tool(
            ctx: ServerRequestContext[Any, Any],
            params: types.CallToolRequestParams,
        ) -> types.CallToolResult | types.InputRequiredResult:
            """Universal tool handler that routes to the unified handler."""
            arguments = params.arguments or {}
            # Coerce first (e.g. ``page_size: "10"``) so validation sees the
            # same values the tool will receive.
            try:
                arguments = parse_mcp_arguments(arguments)
            except (ValueError, TypeError) as e:
                return _validation_error_result(str(e))
            validation_error = self._validate_advertised_tool_arguments(
                params.name, arguments
            )
            if validation_error is not None:
                return _validation_error_result(validation_error)
            update_prompt = self._update_notice_step(ctx, params)
            if update_prompt is not None:
                return update_prompt
            text_contents = await handle_tool_call(
                tool_name=params.name,
                arguments=arguments,
                services=self.services,
                embedding_manager=self.embedding_manager,
                initialization_complete=self._initialization_complete,
                debug_mode=self.debug_mode,
                scan_progress=self._scan_progress_for_tool(params.name),
                llm_manager=self.llm_manager,
                config=self.config,
                ensure_services=self.ensure_tool_services,
                analytics_recorder=self.analytics_recorder,
            )
            return types.CallToolResult(
                content=list(text_contents),
                is_error=tool_call_failed(text_contents),
            )

        async def on_list_tools(
            ctx: Any,
            params: types.PaginatedRequestParams | None,
        ) -> types.ListToolsResult:
            # Wait for initialization
            try:
                await asyncio.wait_for(
                    self._initialization_complete.wait(), timeout=5.0
                )
            except TimeoutError:
                # Return basic tools even if not fully initialized
                pass
            return types.ListToolsResult(tools=self.build_available_tools())

        self.server = Server(
            "ChunkHound Code Search",
            version=__version__,
            on_call_tool=on_call_tool,
            on_list_tools=on_list_tools,
        )

    def build_available_tools(self) -> list[types.Tool]:
        """Build list of tools available based on current configuration.

        Returns:
            List of MCP Tool objects with filtered schemas.
        """
        return [
            types.Tool(
                name=d["name"],
                description=d["description"],
                input_schema=d["inputSchema"],
            )
            for d in self._build_filtered_tool_dicts()
        ]

    async def serve_connection(
        self,
        read_frame: Callable[[], Awaitable[dict[str, Any] | None]],
        write_frame: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        """Drive one dual-era SDK session over a generic duplex-frame transport.

        ``read_frame``/``write_frame`` exchange plain JSON-RPC dicts; this
        method owns everything SDK-specific. Callers never see an mcp type.

        A frame that fails JSON-RPC shape validation is logged, and if it
        carries a readable ``id`` this method replies itself with a -32600
        "Invalid Request" error. The frame is then forwarded to the session as
        an exception (mirroring the SDK's ``stdio_server``), which the SDK
        dispatcher logs and drops; the session keeps serving. The error reply
        is written inline before the exception is forwarded, so a slow client
        whose ``write_frame`` blocks (drain) also stalls inbound reads. Only
        ``read_frame`` returning ``None`` (or ``run()`` returning) ends it.

        Used by:
        - ChunkHoundDaemon, once per client IPC connection.
        - StdioMCPServer, once per process, with read_frame/write_frame backed
          by stdio line framing (no daemon, no IPC hop).
        """
        import anyio
        from mcp.server.lowlevel import NotificationOptions
        from mcp.server.models import InitializationOptions
        from mcp.shared.message import SessionMessage
        from mcp_types.jsonrpc import jsonrpc_message_adapter

        assert self.server is not None  # _register_tools() always builds it

        init_options = InitializationOptions(
            server_name="ChunkHound Code Search",
            server_version=__version__,
            capabilities=self.server.get_capabilities(
                notification_options=NotificationOptions(),
                experimental_capabilities={},
            ),
        )

        # Plain anyio streams satisfy the SDK's public ReadStream/WriteStream
        # protocols; avoid the SDK-private context-stream wrappers.
        read_stream_writer, read_stream = anyio.create_memory_object_stream[
            SessionMessage | Exception
        ](0)
        write_stream, write_stream_reader = anyio.create_memory_object_stream[
            SessionMessage
        ](0)

        # pump_in (invalid-request replies) and pump_out both write frames.
        write_lock = anyio.Lock()

        async def send_frame(payload: dict[str, Any]) -> None:
            async with write_lock:
                await write_frame(payload)

        async def pump_in() -> None:
            async with read_stream_writer:
                while True:
                    frame = await read_frame()
                    if frame is None:
                        break
                    try:
                        message = SessionMessage(
                            message=jsonrpc_message_adapter.validate_python(frame)
                        )
                    except Exception as exc:
                        self.debug_log(
                            f"serve_connection: invalid JSON-RPC frame: {exc}"
                        )
                        request_id = (
                            frame.get("id") if isinstance(frame, dict) else None
                        )
                        if isinstance(request_id, (str, int)) and not isinstance(
                            request_id, bool
                        ):
                            # JSON-RPC 2.0: a request whose id is readable must
                            # get an error reply, or the caller waits forever.
                            await send_frame(
                                {
                                    "jsonrpc": "2.0",
                                    "id": request_id,
                                    "error": {
                                        "code": -32600,
                                        "message": "Invalid Request",
                                    },
                                }
                            )
                        await read_stream_writer.send(exc)
                        continue
                    await read_stream_writer.send(message)

        async def pump_out() -> None:
            async with write_stream_reader:
                async for session_message in write_stream_reader:
                    payload = session_message.message.model_dump(
                        by_alias=True, mode="json", exclude_unset=True
                    )
                    await send_frame(payload)

        async with anyio.create_task_group() as tg:
            # pump_in has its own scope so it can be cancelled alone: pump_out
            # must keep draining responses already queued when run() returns.
            in_scope = anyio.CancelScope()

            async def pump_in_scoped() -> None:
                with in_scope:
                    try:
                        await pump_in()
                    except (anyio.ClosedResourceError, anyio.BrokenResourceError):
                        # run() ended (and closed read_stream) while a frame
                        # was in flight; that is a normal shutdown, not an error.
                        pass

            tg.start_soon(pump_in_scoped)
            tg.start_soon(pump_out)
            try:
                await self.server.run(read_stream, write_stream, init_options)
            finally:
                # Cancel before closing: pump_in may be blocked in read_frame()
                # with no EOF coming, or in send() on the zero-buffer stream;
                # closing the writer under it would raise inside pump_in.
                in_scope.cancel()
                await read_stream_writer.aclose()
                # Closing the write side lets pump_out finish after delivering
                # every response still in flight.
                await write_stream.aclose()

    def build_streamable_http_app(self, **kwargs: Any) -> Any:
        """Wrap StreamableHTTPSessionManager construction for HttpMCPServer."""
        from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

        assert self.server is not None
        return StreamableHTTPSessionManager(app=self.server, **kwargs)

    @abstractmethod
    def _register_tools(self) -> None:
        """Register tools with the server implementation.

        Subclasses must implement this to register tools using their
        protocol-specific decorators/patterns.
        """
        pass

    @abstractmethod
    async def run(self) -> None:
        """Run the server.

        Subclasses must implement their protocol-specific server loop.
        """
        pass
