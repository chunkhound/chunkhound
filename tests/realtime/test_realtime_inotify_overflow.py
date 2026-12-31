"""A kernel inotify queue overflow requests a realtime resync.

watchdog 7.1.1 emits EventsLostEvent after it rebuilds the watches a kernel
IN_Q_OVERFLOW dropped. ChunkHound accepts that event and asks for a resync.
A later content write is still a content change.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from watchdog.events import EventsLostEvent, FileModifiedEvent

from chunkhound.core.config.config import Config
from chunkhound.services.realtime.events import (
    SimpleEventHandler,
    watchdog_event_filter,
)
from chunkhound.services.realtime.service import RealtimeIndexingService


def test_events_lost_is_in_the_linux_filter_only() -> None:
    """Linux admits EventsLostEvent. Other platforms keep it out of the filter."""
    classes = watchdog_event_filter()
    if sys.platform.startswith("linux"):
        assert EventsLostEvent in classes
    else:
        assert EventsLostEvent not in classes


def test_events_lost_requests_a_resync_and_a_write_stays_a_change(
    tmp_path: Path,
) -> None:
    """EventsLostEvent calls the overflow callback. A content write still queues."""
    calls: list[None] = []
    seen: list[str] = []
    submitted: list[tuple[str, Path]] = []

    def submit(event_type: str, file_path: Path) -> tuple[bool, None]:
        submitted.append((event_type, file_path))
        return True, None

    handler = SimpleEventHandler(
        Config(target_dir=tmp_path),
        None,
        root_path=tmp_path,
        source_event_callback=lambda kind, _path: seen.append(kind),
        events_lost_callback=lambda: calls.append(None),
        submit_callback=submit,
    )
    source = tmp_path / "module.py"
    source.write_text("x = 1\n", encoding="utf-8")

    handler.dispatch(FileModifiedEvent(str(source)))
    handler.dispatch(EventsLostEvent(str(tmp_path), is_directory=True))

    assert seen == ["modified"]
    assert submitted == [("modified", source.resolve())]
    assert calls == [None]


@pytest.mark.asyncio
async def test_overflow_requests_a_loss_of_sync_resync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chunkhound.services.realtime.startup as startup_module

    class FakeObserver:
        def schedule(self, handler: Any, path: str, **kwargs: Any) -> None: ...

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

    async def resync_callback(reason: str, details: Any) -> None:
        return None

    service._resync_callback = resync_callback
    resync_requested = asyncio.Event()
    original_request_resync = service.request_resync

    async def recording_request_resync(
        reason: str, details: dict[str, Any] | None = None
    ) -> bool:
        result = await original_request_resync(reason, details)
        resync_requested.set()
        return result

    monkeypatch.setattr(service, "request_resync", recording_request_resync)
    loop = asyncio.get_running_loop()
    try:
        bootstrap = service._bootstrap_fs_monitor(tmp_path, loop, threading.Event())
        assert bootstrap is not None
        service._adopt_watchdog_monitor(
            bootstrap.observer,
            bootstrap.event_handler,
            tmp_path,
        )

        bootstrap.event_handler.dispatch(
            EventsLostEvent(str(tmp_path), is_directory=True)
        )
        await asyncio.wait_for(resync_requested.wait(), timeout=5.0)

        health = await service.get_health()
        assert health["resync"]["request_count"] == 1
        assert health["resync"]["last_reason"] == "realtime_loss_of_sync"
        details = health["resync"]["last_details"]
        assert details["loss_of_sync_reason"] == "inotify_queue_overflow"
        overflow = health["inotify_overflow"]
        assert overflow["count"] == 1
        assert overflow["last_at"] is not None
    finally:
        await service.stop()
