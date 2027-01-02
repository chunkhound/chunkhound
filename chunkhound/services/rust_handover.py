"""Shared Rust-pipeline database handover.

Both bulk indexing (`run_rust_indexing_phase`) and the opt-in realtime Rust
consumer run the native pipeline, which opens its own DuckDB connection under a
lease. Python must disconnect first and reconnect afterwards. Releasing opens a
Python connection and checkpoints, which damages a file another Rust run is
writing, so a handover first waits for `db.rust_pipeline_ownership` and keeps it
until Python has reconnected. The sequence —
publish the ownership flag *before* the (possibly slow) release so concurrent
submissions fast-fail for the whole window, tear down both the connection
manager's and the serial executor's connections, and reconnect in `finally` even
when the run raised — is subtle enough that it must live in one place.

Extracted from `rust_pipeline_runner.run_rust_indexing_phase` so the bulk path
and the realtime consumer share one definition.
"""

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

_OWNERSHIP_POLL_SECONDS = 0.05


@contextmanager
def rust_database_handover(db: Any | None) -> Iterator[None]:
    """Hand the database file to a native Rust run once no other run owns it.

    Blocks the calling thread while it waits. On an event loop, use
    ``rust_database_handover_async``.
    """
    if db is None:
        yield
        return
    with db.rust_pipeline_ownership, _release_and_reconnect(db):
        yield


@asynccontextmanager
async def rust_database_handover_async(db: Any) -> AsyncIterator[None]:
    """``rust_database_handover`` that waits without blocking the event loop."""
    # Polled, not awaited in a thread: a cancelled wait then never leaves a
    # thread behind that takes the lock with nobody to release it.
    while not db.rust_pipeline_ownership.acquire(blocking=False):
        await asyncio.sleep(_OWNERSHIP_POLL_SECONDS)
    try:
        with _release_and_reconnect(db):
            yield
    finally:
        db.rust_pipeline_ownership.release()


@contextmanager
def _release_and_reconnect(db: Any) -> Iterator[None]:
    """Release the database file, then reconnect. The caller holds ownership.

    Publishes ``set_rust_pipeline_in_progress(True)`` before the release (so the
    fast-fail guard is live for the whole, possibly seconds-long, checkpoint),
    releases the database, and reconnects afterwards — including on failure —
    so a long-lived server process is never left disconnected.

    Deliberately not gated on ``db.is_connected``: that property only reflects
    the connection manager's connection, not the executor's separate
    thread-local one, and a prior run that failed mid-release can leave the two
    out of sync. ``release_for_rust_pipeline()`` is idempotent, so it is always
    safe to call.

    A release failure propagates (a native run must not start on an ambiguously
    closed connection) but the reconnect below still runs.
    """
    release_error: Exception | None = None
    db.set_rust_pipeline_in_progress(True)
    try:
        db.release_for_rust_pipeline()
    except Exception as error:  # noqa: BLE001 - re-raised below after the flag reset
        release_error = error
        # Release failed, so Rust never takes ownership — don't leave other
        # callers fast-failing against a database Python still owns.
        db.set_rust_pipeline_in_progress(False)

    try:
        if release_error is not None:
            raise release_error
        yield
    finally:
        # Reopen the Python-side DuckDB connection whether or not the Rust run
        # succeeded. Clear the flag before connect(): connect()'s own
        # defense-in-depth check would otherwise reject this trusted reconnect.
        db.set_rust_pipeline_in_progress(False)
        db.connect()
