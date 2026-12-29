"""Shared Rust-pipeline database handover.

Both bulk indexing (`run_rust_indexing_phase`) and the opt-in realtime Rust
consumer run the native pipeline, which opens its own DuckDB connection under a
lease. Python must disconnect first and reconnect afterwards. The sequence —
publish the ownership flag *before* the (possibly slow) release so concurrent
submissions fast-fail for the whole window, tear down both the connection
manager's and the serial executor's connections, and reconnect in `finally` even
when the run raised — is subtle enough that it must live in one place.

Extracted from `rust_pipeline_runner.run_rust_indexing_phase` so the bulk path
and the realtime consumer share one definition (Milestone 2, DRY).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def rust_database_handover(db: Any | None) -> Iterator[None]:
    """Hand the database file to a native Rust run, then reconnect.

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
    released_for_rust = False
    release_error: Exception | None = None
    if db is not None:
        released_for_rust = True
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
        if released_for_rust and db is not None:
            db.set_rust_pipeline_in_progress(False)
            db.connect()
