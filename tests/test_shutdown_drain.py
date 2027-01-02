"""Contract: closing the database waits a bounded time for queued work (#759).

The fake provider stands in for DuckDB only at the boundary: its calls block
or record on demand, so a wedged database call can be simulated.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from loguru import logger

from chunkhound.core.config.config import Config
from chunkhound.providers.database.serial_executor import (
    DatabaseRecoveryRequiredError,
    SerialDatabaseExecutor,
)


class _Connection:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Backend:
    """Operations the executor runs; ``wedged`` blocks until released."""

    def __init__(self) -> None:
        self.connection = _Connection()
        self.applied: list[str] = []
        self.release = threading.Event()
        self.started = threading.Event()

    def _create_connection(self) -> _Connection:
        return self.connection

    def _executor_write(self, conn: Any, state: Any, value: str) -> None:
        time.sleep(0.2)
        self.applied.append(value)

    def _executor_wedged(self, conn: Any, state: Any) -> None:
        self.started.set()
        self.release.wait(timeout=60)


def _in_background(executor: SerialDatabaseExecutor, backend: _Backend, *call: Any):
    thread = threading.Thread(
        target=lambda: executor.execute_sync(backend, *call), daemon=True
    )
    thread.start()
    return thread


def test_shutdown_applies_queued_database_work_before_closing() -> None:
    executor = SerialDatabaseExecutor(execute_timeout_seconds=30)
    backend = _Backend()
    writers = [_in_background(executor, backend, "write", str(i)) for i in range(3)]
    time.sleep(0.05)  # let the writes reach the queue

    executor.shutdown()

    assert sorted(backend.applied) == ["0", "1", "2"]
    assert backend.connection.closed
    for writer in writers:
        writer.join(timeout=5)


def _wedge(drain_seconds: float) -> tuple[SerialDatabaseExecutor, _Backend]:
    executor = SerialDatabaseExecutor(
        execute_timeout_seconds=60, shutdown_drain_timeout_seconds=drain_seconds
    )
    backend = _Backend()
    _in_background(executor, backend, "wedged")
    assert backend.started.wait(timeout=5)
    return executor, backend


def test_shutdown_stops_waiting_after_the_bound_and_warns() -> None:
    executor, backend = _wedge(0.5)
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        started = time.monotonic()
        executor.shutdown()
        elapsed = time.monotonic() - started
    finally:
        logger.remove(sink)
        backend.release.set()

    assert elapsed < 3.0
    assert any("'wedged'" in message for message in warnings), warnings


def test_backend_refuses_new_calls_after_an_abandoned_drain() -> None:
    executor, backend = _wedge(0.3)
    try:
        executor.shutdown()

        with pytest.raises(DatabaseRecoveryRequiredError, match="'wedged'"):
            executor.execute_sync(backend, "write", "late")
        # The stuck call may still use its connection, so it was left open.
        assert not backend.connection.closed
    finally:
        backend.release.set()


def test_drain_timeout_is_configurable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHUNKHOUND_DATABASE__SHUTDOWN_DRAIN_TIMEOUT_SECONDS", "0.4")
    config = Config(target_dir=tmp_path, skip_layers={"global", "local_config"})
    assert config.database.shutdown_drain_timeout_seconds == 0.4

    from chunkhound.providers.database.duckdb_provider import DuckDBProvider

    provider = DuckDBProvider(tmp_path / "db.duckdb", tmp_path, config=config.database)
    backend = _Backend()
    _in_background(provider._executor, backend, "wedged")
    assert backend.started.wait(timeout=5)
    try:
        started = time.monotonic()
        provider._executor.shutdown()
        assert time.monotonic() - started < 3.0
    finally:
        backend.release.set()


_SECOND_INTERRUPT = """
import signal, sys, threading, time
from chunkhound.providers.database.serial_executor import SerialDatabaseExecutor

class Backend:
    started = threading.Event()
    def _create_connection(self):
        return object()
    def _executor_wedged(self, conn, state):
        self.started.set()
        time.sleep(120)

backend = Backend()
executor = SerialDatabaseExecutor(
    execute_timeout_seconds=300, shutdown_drain_timeout_seconds=60
)
threading.Thread(
    target=executor.execute_sync, args=(backend, "wedged"), daemon=True
).start()
backend.started.wait(10)
# The first Ctrl-C started this shutdown; the second arrives during its wait.
threading.Timer(0.5, signal.raise_signal, (signal.SIGINT,)).start()
executor.shutdown()
print("shutdown returned")
"""


def test_second_interrupt_exits_immediately() -> None:
    started = time.monotonic()
    child = subprocess.run(
        [sys.executable, "-c", _SECOND_INTERRUPT],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )

    assert child.returncode == 130, child.stderr
    assert time.monotonic() - started < 30  # far below the 60 s bound
    assert "abandoning queued database work" in child.stderr
    assert "shutdown returned" not in child.stdout
