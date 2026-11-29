"""Shared steps for realtime tests that start the real watchdog observer.

A read must not take a queue slot, and a later write must. Callers differ on
the access-time stimulus and on which write event they accept.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.services.realtime.events import (
    SimpleEventHandler,
    watchdog_event_filter,
)
from chunkhound.services.realtime.service import RealtimeIndexingService

# A missing event has to be waited out. The sentinel and the write use the
# caller's filesystem timeout.
_SILENCE_TIMEOUT_SECONDS = 1.5


def _restore_windows_notify_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put watchdog's process-wide Windows mask back after the test.

    watchdog 6 assigns that global while the observer is constructed.
    """
    if sys.platform != "win32":
        return
    winapi = pytest.importorskip("watchdog.observers.winapi")
    monkeypatch.setattr(
        winapi, "WATCHDOG_FILE_NOTIFY_FLAGS", winapi.WATCHDOG_FILE_NOTIFY_FLAGS
    )


def _age_access_time(path: Path, *, hours: float) -> int:
    """Move last access backward. Returns the aged access time in nanoseconds.

    Done before the watch exists: ``os.utime`` itself notifies.
    """
    stat_result = path.stat()
    aged = stat_result.st_atime_ns - int(hours * 3600 * 1e9)
    os.utime(path, ns=(aged, stat_result.st_mtime_ns))
    return path.stat().st_atime_ns


def _handler(
    tmp_path: Path, queue: asyncio.Queue, loop: asyncio.AbstractEventLoop
) -> SimpleEventHandler:
    return SimpleEventHandler(
        queue,
        config=Config(target_dir=tmp_path),
        loop=loop,
        root_path=tmp_path,
    )


async def _drain_until(
    queue: asyncio.Queue, predicate, timeout: float
) -> list[tuple[str, Path]]:
    """Collect queue items until one matches `predicate` or `timeout` passes."""
    items: list[tuple[str, Path]] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            item = await asyncio.wait_for(queue.get(), 0.1)
        except asyncio.TimeoutError:
            continue
        items.append(item)
        if predicate(item):
            break
    return items


async def _assert_quiet(
    queue: asyncio.Queue, timeout: float = _SILENCE_TIMEOUT_SECONDS
) -> None:
    assert await _drain_until(queue, lambda item: False, timeout) == []


async def _write_events_after_a_quiet_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    source_text: str,
    age_access_hours: float | None,
    arm_timeout: float,
    write_timeout: float,
    skip_if_access_time_stays: bool = False,
    before_start: Callable[[object], None] | None = None,
    after_quiet_read: Callable[[Path, asyncio.Queue[tuple[str, Path]]], Awaitable[None]]
    | None = None,
) -> tuple[Path, list[tuple[str, Path]]]:
    """Arm the real observer, require a read to stay quiet, and return the write.

    ``before_start`` runs after ``schedule`` and before ``start``. The emitter
    exists only then, which is when a notify-mask check can see it.
    """
    import chunkhound.services.realtime.startup as startup_module

    _restore_windows_notify_flags(monkeypatch)
    source = tmp_path / "module.py"
    sentinel = tmp_path / "sentinel.py"
    source.write_text(source_text)
    aged_atime = (
        None
        if age_access_hours is None
        else _age_access_time(source, hours=age_access_hours)
    )
    queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue(
        maxsize=RealtimeIndexingService._EVENT_QUEUE_MAXSIZE
    )
    handler = _handler(tmp_path, queue, asyncio.get_running_loop())
    observer = startup_module._create_watchdog_observer()
    observer.schedule(
        handler, str(tmp_path), recursive=True, event_filter=watchdog_event_filter()
    )
    if before_start is not None:
        before_start(observer)
    observer.start()
    try:
        sentinel.write_text("y = 1\n")
        armed = await _drain_until(
            queue, lambda item: item[1] == sentinel.resolve(), arm_timeout
        )
        assert armed and armed[-1][1] == sentinel.resolve()
        await asyncio.sleep(0.5)
        while not queue.empty():
            queue.get_nowait()

        with source.open("rb") as handle:
            handle.read()
        if (
            skip_if_access_time_stays
            and aged_atime is not None
            and source.stat().st_atime_ns == aged_atime
        ):
            pytest.skip("last-access updates are off on this volume")
        await _assert_quiet(queue)
        if after_quiet_read is not None:
            await after_quiet_read(source, queue)

        with source.open("a", encoding="utf-8") as handle:
            handle.write("z = 2\n")
        events = await _drain_until(
            queue, lambda item: item[1] == source.resolve(), write_timeout
        )
        return source, events
    finally:
        observer.stop()
        observer.join(5)
