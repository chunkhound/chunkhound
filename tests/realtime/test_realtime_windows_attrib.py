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
from tests.realtime._watchdog_watch import _write_events_after_a_quiet_read


def _handler(
    tmp_path: Path, submitted: list[tuple[str, Path]], loop: asyncio.AbstractEventLoop
) -> tuple[SimpleEventHandler, list[tuple]]:
    accepted: list[tuple] = []

    def submit(event_type: str, file_path: Path) -> tuple[bool, None]:
        submitted.append((event_type, file_path))
        return True, None

    handler = SimpleEventHandler(
        config=Config(target_dir=tmp_path),
        loop=loop,
        root_path=tmp_path,
        queue_result_callback=lambda *args: accepted.append(args),
        submit_callback=submit,
    )
    return handler, accepted


@pytest.mark.asyncio
async def test_attrib_event_is_queued_as_a_change(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text("x = 1\n")
    submitted: list[tuple[str, Path]] = []
    handler, accepted = _handler(tmp_path, submitted, asyncio.get_running_loop())

    handler.dispatch(
        SimpleNamespace(event_type="attrib", is_directory=False, src_path=str(source))
    )
    await asyncio.sleep(0)  # run the loop-forwarded queue-result callback

    assert submitted == [("modified", source.resolve())]
    assert [(event_type, ok) for event_type, _, ok, _ in accepted] == [
        ("modified", True)
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="ReadDirectoryChangesW only")
@pytest.mark.asyncio
async def test_windows_read_raises_no_event_and_write_is_a_change(
    tmp_path: Path,
) -> None:
    source, after_write = await _write_events_after_a_quiet_read(
        tmp_path,
        source_text="x = 1\n" * 50,
        age_access_hours=3.0,
        arm_timeout=5.0,
        write_timeout=3.0,
        skip_if_access_time_stays=True,
    )
    assert ("modified", source.resolve()) in after_write
