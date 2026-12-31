"""Shared steps for realtime tests that start the real watchdog observer.

A read must not reach the consumer, and a later write must. Callers differ on
the access-time stimulus and on which write event they accept.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.services.realtime.events import (
    SimpleEventHandler,
    watchdog_event_filter,
)

# A missing event has to be waited out. The sentinel and the write use the
# caller's filesystem timeout.
_SILENCE_TIMEOUT_SECONDS = 1.5


def _age_access_time(path: Path, *, hours: float) -> int:
    """Move last access backward. Returns the aged access time in nanoseconds.

    Done before the watch exists: ``os.utime`` itself notifies.
    """
    stat_result = path.stat()
    aged = stat_result.st_atime_ns - int(hours * 3600 * 1e9)
    os.utime(path, ns=(aged, stat_result.st_mtime_ns))
    return path.stat().st_atime_ns


def _handler(
    tmp_path: Path, submitted: list[tuple[str, Path]], loop: asyncio.AbstractEventLoop
) -> SimpleEventHandler:
    def submit(event_type: str, file_path: Path) -> tuple[bool, None]:
        submitted.append((event_type, file_path))
        return True, None

    return SimpleEventHandler(
        Config(target_dir=tmp_path),
        loop,
        root_path=tmp_path,
        submit_callback=submit,
    )


async def _drain_until(
    submitted: list[tuple[str, Path]], predicate, timeout: float
) -> list[tuple[str, Path]]:
    """Collect submitted events until one matches `predicate` or `timeout` passes."""
    start = len(submitted)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        items = submitted[start:]
        if any(predicate(item) for item in items):
            break
        await asyncio.sleep(0.05)
    return submitted[start:]


async def _assert_quiet(
    submitted: list[tuple[str, Path]], timeout: float = _SILENCE_TIMEOUT_SECONDS
) -> None:
    assert await _drain_until(submitted, lambda item: False, timeout) == []


async def _write_events_after_a_quiet_read(
    tmp_path: Path,
    *,
    source_text: str,
    age_access_hours: float | None,
    arm_timeout: float,
    write_timeout: float,
    skip_if_access_time_stays: bool = False,
    before_start: Callable[[object], None] | None = None,
    after_quiet_read: Callable[[Path, list[tuple[str, Path]]], Awaitable[None]]
    | None = None,
) -> tuple[Path, list[tuple[str, Path]]]:
    """Arm the real observer, require a read to stay quiet, and return the write.

    ``before_start`` runs after ``schedule`` and before ``start``. The emitter
    exists only then, which is when a notify-mask check can see it.
    """
    import chunkhound.services.realtime.startup as startup_module

    source = tmp_path / "module.py"
    sentinel = tmp_path / "sentinel.py"
    source.write_text(source_text)
    aged_atime = (
        None
        if age_access_hours is None
        else _age_access_time(source, hours=age_access_hours)
    )
    submitted: list[tuple[str, Path]] = []
    handler = _handler(tmp_path, submitted, asyncio.get_running_loop())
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
            submitted, lambda item: item[1] == sentinel.resolve(), arm_timeout
        )
        assert armed and armed[-1][1] == sentinel.resolve()
        await asyncio.sleep(0.5)
        submitted.clear()

        with source.open("rb") as handle:
            handle.read()
        if (
            skip_if_access_time_stays
            and aged_atime is not None
            and source.stat().st_atime_ns == aged_atime
        ):
            pytest.skip("last-access updates are off on this volume")
        await _assert_quiet(submitted)
        if after_quiet_read is not None:
            await after_quiet_read(source, submitted)

        with source.open("a", encoding="utf-8") as handle:
            handle.write("z = 2\n")
        events = await _drain_until(
            submitted, lambda item: item[1] == source.resolve(), write_timeout
        )
        return source, events
    finally:
        observer.stop()
        observer.join(5)
