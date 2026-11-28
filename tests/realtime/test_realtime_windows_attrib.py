"""Every in-place write is indexed, and a plain read costs nothing.

On Windows, watchdog 7 reports a FILE_ACTION_MODIFIED as `attrib` whenever the
record's change time is ahead of its write time, a race an ordinary append
usually loses: on NTFS most in-place writes arrive as `attrib` alone, and an
`attrib` the consumer does not act on is a write that is never indexed. And
while watchdog subscribes to last-access changes, every read of a file not
read for an hour raises a notification too (7: `attrib`; 6: `modified`), each
taking an event-queue slot; the start-up scan reads every file.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from chunkhound.core.config.config import Config
from chunkhound.services.realtime.events import SimpleEventHandler
from chunkhound.services.realtime.service import RealtimeIndexingService
from tests.realtime._watchdog_watch import _write_events_after_a_quiet_read


def _handler(
    tmp_path: Path, queue: asyncio.Queue, loop: asyncio.AbstractEventLoop
) -> tuple[SimpleEventHandler, list[tuple]]:
    accepted: list[tuple] = []
    handler = SimpleEventHandler(
        queue,
        config=Config(target_dir=tmp_path),
        loop=loop,
        root_path=tmp_path,
        queue_result_callback=lambda *args: accepted.append(args),
    )
    return handler, accepted


@pytest.mark.asyncio
async def test_attrib_event_is_queued_as_a_change(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text("x = 1\n")
    queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue(
        maxsize=RealtimeIndexingService._EVENT_QUEUE_MAXSIZE
    )
    handler, accepted = _handler(tmp_path, queue, asyncio.get_running_loop())

    handler.dispatch(
        SimpleNamespace(event_type="attrib", is_directory=False, src_path=str(source))
    )
    await asyncio.sleep(0)  # run the call_soon_threadsafe enqueue

    assert queue.get_nowait() == ("modified", source.resolve())
    assert [(event_type, ok) for event_type, _, ok, _ in accepted] == [
        ("modified", True)
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="ReadDirectoryChangesW only")
@pytest.mark.asyncio
async def test_windows_read_raises_no_event_and_write_is_a_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, after_write = await _write_events_after_a_quiet_read(
        tmp_path,
        monkeypatch,
        source_text="x = 1\n" * 50,
        age_access_hours=3.0,
        arm_timeout=5.0,
        write_timeout=3.0,
        skip_if_access_time_stays=True,
    )
    assert ("modified", source.resolve()) in after_write
