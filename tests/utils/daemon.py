"""Lightweight startup for tests that exercise ChunkHoundDaemon.run()."""

import asyncio
from collections.abc import Awaitable, Callable

from chunkhound.daemon.server import ChunkHoundDaemon


def mock_daemon_startup(
    daemon: ChunkHoundDaemon,
    *,
    barrier: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Skip database and sidecar startup while preserving phase recording."""

    async def initialize() -> None:
        daemon._start_startup_phase("initialize")
        daemon._initialized = True
        daemon._scan_target_path = daemon._normalize_requested_target_path(
            daemon._project_dir
        )
        daemon._startup_publish_complete.clear()
        daemon._deferred_start_task = asyncio.create_task(asyncio.sleep(0))
        daemon._startup_failure_message = None

    async def ready() -> None:
        daemon._start_startup_phase("startup_barrier")

    daemon.initialize = initialize  # type: ignore[assignment]
    daemon.await_startup_barrier = barrier or ready  # type: ignore[assignment]
