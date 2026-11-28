"""An access is not a content change on Windows, Linux, and macOS.

The watchdog observer is the one ChunkHound starts. A read must not take an
event-queue slot, and a later write must. On Windows a read often does not
touch last-access time, so the test also sets that timestamp on its own.
Linux inotify does not watch IN_ACCESS, and macOS FSEvents does not report a
read as a content change. An atime-only utime on those platforms is generic
metadata (chmod and touch use the same signal) and stays a change.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from tests.realtime._watchdog_watch import (
    _assert_quiet,
    _write_events_after_a_quiet_read,
)
from tests.utils.windows_compat import get_fs_event_timeout

pytestmark = pytest.mark.skipif(
    sys.platform not in {"win32", "linux", "darwin"},
    reason="covered on Windows, Linux, and macOS",
)


def _set_access_time_only(path: Path) -> None:
    """Set last-access through SetFileTime and leave last-write unchanged.

    ``os.utime`` on Windows also updates file attributes, so ReadDirectoryChangesW
    reports it through FILE_NOTIFY_CHANGE_ATTRIBUTES. SetFileTime of the access
    time alone is the last-access notification.
    """
    import ctypes
    from ctypes import wintypes

    class _FileTime(ctypes.Structure):
        _fields_ = (
            ("dwLowDateTime", wintypes.DWORD),
            ("dwHighDateTime", wintypes.DWORD),
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    invalid = ctypes.c_void_p(-1).value
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.GetFileTime.restype = wintypes.BOOL
    kernel32.SetFileTime.restype = wintypes.BOOL
    kernel32.CloseHandle.restype = wintypes.BOOL

    before = path.stat()
    handle = kernel32.CreateFileW(
        str(path),
        0x100,  # FILE_WRITE_ATTRIBUTES
        0x01 | 0x02 | 0x04,
        None,
        3,  # OPEN_EXISTING
        0x80,  # FILE_ATTRIBUTE_NORMAL
        None,
    )
    if handle == invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        accessed = _FileTime()
        if not kernel32.GetFileTime(handle, None, ctypes.byref(accessed), None):
            raise ctypes.WinError(ctypes.get_last_error())
        ticks = (accessed.dwHighDateTime << 32) | accessed.dwLowDateTime
        ticks += 3600 * 10_000_000
        accessed.dwLowDateTime = ticks & 0xFFFFFFFF
        accessed.dwHighDateTime = (ticks >> 32) & 0xFFFFFFFF
        if not kernel32.SetFileTime(handle, None, ctypes.byref(accessed), None):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel32.CloseHandle(handle)

    after = path.stat()
    assert after.st_mtime_ns == before.st_mtime_ns
    assert after.st_atime_ns != before.st_atime_ns


def _assert_windows_notify_filter_omits_last_access(observer: object) -> None:
    """When this watchdog accepts notify_filter, the emitter uses it.

    watchdog 6 has no emitter attribute and clears the module global instead.
    That path is covered by the read and SetFileTime checks below.
    """
    import watchdog.observers.winapi as winapi

    emitters = list(getattr(observer, "emitters", ()))
    assert len(emitters) == 1
    notify_filter = getattr(emitters[0], "notify_filter", None)
    if not isinstance(notify_filter, int):
        return
    last_access = winapi.FILE_NOTIFY_CHANGE_LAST_ACCESS
    assert winapi.WATCHDOG_FILE_NOTIFY_FLAGS & last_access
    assert notify_filter & last_access == 0
    assert notify_filter == (winapi.WATCHDOG_FILE_NOTIFY_FLAGS & ~last_access)


async def _windows_access_time_stays_quiet(
    source: Path, queue: asyncio.Queue[tuple[str, Path]]
) -> None:
    _set_access_time_only(source)
    await _assert_quiet(queue)


@pytest.mark.asyncio
async def test_access_is_not_a_content_change_and_a_write_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read and a Windows access-time update stay quiet. A write does not."""
    on_windows = sys.platform == "win32"
    source, after_write = await _write_events_after_a_quiet_read(
        tmp_path,
        monkeypatch,
        source_text="x = 1\n",
        age_access_hours=1.0 if on_windows else None,
        arm_timeout=get_fs_event_timeout(),
        write_timeout=get_fs_event_timeout(),
        before_start=(
            _assert_windows_notify_filter_omits_last_access if on_windows else None
        ),
        after_quiet_read=_windows_access_time_stays_quiet if on_windows else None,
    )
    # macOS FSEvents reports the first change to a file that already
    # existed as created, and modified may follow in a later batch.
    # Either event is a content change. The drain stops at the first
    # event for this path, so the assertion accepts that event.
    assert any(
        kind in {"created", "modified"} and path == source.resolve()
        for kind, path in after_write
    )
