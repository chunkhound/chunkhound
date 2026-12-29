"""Opt-in Rust realtime indexing consumer (Milestone 2).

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
  extension filters and symlink handling stay identical to the producer.

Default behavior is unchanged: nothing constructs this class unless the flag is
``"rust"`` (see ``realtime.rs``-style opt-in; the default is ``"python"``).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from chunkhound.core.utils.path_utils import get_relative_path_safe
from chunkhound.pipeline_bridge import run_rust_pipeline_sync
from chunkhound.services.rust_handover import rust_database_handover

# Exceptions that mean "the database is momentarily unavailable" rather than a
# hard failure. The core requeues the batch with backoff on this outcome.
_BUSY_EXCEPTION_NAMES = (
    "DatabaseTemporarilyUnavailableError",
    "RustPipelineActiveError",
)


def _is_busy(error: Exception) -> bool:
    return type(error).__name__ in _BUSY_EXCEPTION_NAMES


class RustRealtimeConsumer:
    """Thread-safe facade over the native consumer for the realtime service."""

    def __init__(
        self,
        *,
        services: Any,
        config: Any,
        project_root: Path,
        folder_discovery: Callable[[Path], list[Path]] | None = None,
        max_files: int = 100,
        max_wait_seconds: float = 10.0,
    ) -> None:
        self._services = services
        self._config = config
        self._project_root = Path(project_root).resolve()
        self._folder_discovery = folder_discovery
        self._max_files = max_files
        self._max_wait_seconds = max_wait_seconds
        self._native: Any | None = None
        self._lock = threading.Lock()

    # ── lifecycle ───────────────────────────────────────────────────

    def start(self) -> None:
        """Build and start the native consumer + its worker thread."""
        with self._lock:
            if self._native is None:
                self._native = self._build_native()
            self._native.start()

    def stop(self) -> None:
        """Stop the worker thread and join it."""
        with self._lock:
            if self._native is not None:
                self._native.stop()

    def submit_event(self, event_type: str, path: Path | str) -> tuple[bool, str | None]:
        """Hand one producer event to the native buffer (thread-safe)."""
        with self._lock:
            native = self._native
        if native is None:
            return (False, "not_started")
        accepted, reason = native.submit_event(str(event_type), str(path))
        return (bool(accepted), reason)

    def status(self) -> dict[str, Any]:
        """Compact status snapshot for ``daemon_status``."""
        with self._lock:
            native = self._native
        if native is None:
            return {"state": "uninitialized"}
        snapshot = dict(native.status())
        snapshot["state"] = "stopped" if snapshot.get("stopped") else "running"
        return snapshot

    def _build_native(self) -> Any:
        from chunkhound_native import RustRealtimeConsumer as _NativeConsumer

        return _NativeConsumer(
            self._run_batch,
            folder_discovery=(
                self._discover_folder if self._folder_discovery is not None else None
            ),
            max_files=self._max_files,
            max_wait_seconds=self._max_wait_seconds,
        )

    # ── callbacks ───────────────────────────────────────────────────

    def _run_batch(self, batch: dict[str, Any]) -> str:
        """Run one batch and report ``"done"`` / ``"database_busy"`` / ``"failed"``.

        The caller is the native worker thread; it holds the GIL, and the shared
        pipeline run core releases it internally, so a long run does not block
        the daemon.
        """
        provider = self._services.provider
        files_to_change = [Path(p) for p in batch.get("files_to_change", [])]
        # Delete paths may arrive either as absolute event paths or as relative
        # database keys (folder reconciliation); normalize to the relative key
        # the database stores.
        files_to_delete = [
            key for p in batch.get("files_to_delete", []) if (key := self._relative_key(p))
        ]
        try:
            with rust_database_handover(provider):
                if files_to_delete:
                    provider.delete_files_batch(files_to_delete)
                if files_to_change:
                    run_rust_pipeline_sync(
                        [(path, None) for path in files_to_change],
                        db_path=Path(str(provider.db_path)),
                        project_root=self._project_root,
                        cleanup_scope=None,
                        force_reindex=False,
                        skip_embeddings=self._skip_embeddings(),
                        # Deletes are computed by expansion and executed once
                        # above; per-chunk cleanup must not fight that.
                        do_cleanup=False,
                        config=self._config,
                    )
        except Exception as error:  # noqa: BLE001 - mapped to a core outcome
            logger.debug(f"realtime rust consumer batch failed: {error}")
            return "database_busy" if _is_busy(error) else "failed"
        return "done"

    def _discover_folder(self, directory: str) -> dict[str, list[str]]:
        """Reconcile one folder: on-disk files to index, plus rows to delete.

        Files on disk come from the daemon's existing folder discovery (so
        filtering rules cannot drift). Deletes are the database rows under the
        same prefix that are no longer on disk — the rename/delete-then-create
        case the ordering-agnostic reconcile removes.
        """
        dir_path = Path(directory)
        files: list[str] = []
        if self._folder_discovery is not None:
            try:
                files = [str(p) for p in self._folder_discovery(dir_path)]
            except Exception as error:
                # A walk error means discovery is incomplete: skip deletes, as
                # the orphan-cleanup rule does, and let the change list through.
                logger.warning(
                    f"realtime rust consumer folder discovery failed for {dir_path}: "
                    f"{error}"
                )
                raise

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
        return {"files": files, "deletes": deletes}

    def _relative_key(self, path: Path | str) -> str | None:
        """Return the database-relative key for a path, or None outside the root."""
        try:
            return get_relative_path_safe(Path(path), self._project_root).as_posix()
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
