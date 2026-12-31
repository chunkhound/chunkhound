"""Read-only filesystem events never reach the realtime consumer.

On Linux, watchdog's inotify emitter reports every open and close of a file. A
plain read (ChunkHound's own start-up scan, or tsc/vitest/lint over a worktree)
then produced `opened` + `closed_no_write` per file, each of which would have
taken an event-buffer slot before being dropped; a scan of a large tree
overflowed the buffer and queued a full resync.

The consumer-side contracts these events used to exercise (a write during a
running pass is re-indexed, a burst of saves debounces to one pass) now live
in the Rust consumer core and are covered by its scenario tests
(``src/realtime/tests.rs``) and the black-box Rust consumer tests.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chunkhound.core.config.config import Config
from chunkhound.services.realtime.events import SimpleEventHandler
from chunkhound.services.realtime.service import RealtimeIndexingService


def _event(event_type: str, path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        event_type=event_type, is_directory=False, src_path=str(path)
    )


@pytest.mark.asyncio
async def test_read_only_events_take_no_queue_slot(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text("x = 1\n")
    config = Config(target_dir=tmp_path)
    submitted: list[tuple[str, Path]] = []
    results: list[tuple[str, Path, bool, str | None]] = []
    seen: list[tuple[str, Path]] = []

    def submit(event_type: str, file_path: Path) -> tuple[bool, None]:
        submitted.append((event_type, file_path))
        return True, None

    handler = SimpleEventHandler(
        config=config,
        loop=asyncio.get_running_loop(),
        root_path=tmp_path,
        queue_result_callback=lambda *args: results.append(args),
        source_event_callback=lambda *args: seen.append(args),
        filtered_event_callback=lambda *args: seen.append(args),
        submit_callback=submit,
    )

    burst = RealtimeIndexingService._EVENT_QUEUE_MAXSIZE + 500
    for _ in range(burst):
        handler.dispatch(_event("opened", source))
        handler.dispatch(_event("closed_no_write", source))
        handler.dispatch(_event("closed", source))
    handler.dispatch(_event("modified", source))
    await asyncio.sleep(0)  # run the loop-forwarded queue-result callback

    assert submitted == [("modified", source.resolve())]
    assert [r for r in results if not r[2]] == []
    assert [s for s in seen if s[0] != "modified"] == []


def test_watches_are_scheduled_without_read_only_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watchdog_events = pytest.importorskip("watchdog.events")
    import chunkhound.services.realtime.startup as startup_module

    scheduled: list[dict[str, Any]] = []

    class FakeObserver:
        def schedule(self, handler: Any, path: str, **kwargs: Any) -> None:
            scheduled.append(kwargs)

        def start(self) -> None: ...

        def is_alive(self) -> bool:
            return True

        def stop(self) -> None: ...

        def join(self, timeout: float | None = None) -> None: ...

    def fake_create() -> FakeObserver:
        return FakeObserver()

    monkeypatch.setattr(startup_module, "_create_watchdog_observer", fake_create)
    config = Config(target_dir=tmp_path, indexing={"realtime_backend": "watchdog"})
    service = RealtimeIndexingService(SimpleNamespace(provider=None), config)
    loop = asyncio.new_event_loop()
    try:
        bootstrap = service._bootstrap_fs_monitor(tmp_path, loop, threading.Event())
        assert bootstrap is not None
    finally:
        loop.close()

    # One recursive watch; new directories are reported by that watch itself
    # (dir_created events), not by extra per-directory watches.
    assert len(scheduled) == 1
    read_only = {
        watchdog_events.FileOpenedEvent,
        watchdog_events.FileClosedEvent,
        watchdog_events.FileClosedNoWriteEvent,
    }
    content = {
        watchdog_events.FileCreatedEvent,
        watchdog_events.FileModifiedEvent,
        watchdog_events.FileDeletedEvent,
        watchdog_events.FileMovedEvent,
        watchdog_events.DirCreatedEvent,
        watchdog_events.DirDeletedEvent,
        watchdog_events.DirMovedEvent,
    }
    if hasattr(watchdog_events, "FileAttribEvent"):  # watchdog 7: can be a write
        content.add(watchdog_events.FileAttribEvent)
    for kwargs in scheduled:
        event_filter = set(kwargs.get("event_filter") or ())
        assert content <= event_filter
        assert not (read_only & event_filter)
