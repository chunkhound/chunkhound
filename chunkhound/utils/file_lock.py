"""An exclusive inter-process lock on an open file, on POSIX and Windows.

Standard library only: ``chunkhound.watchman_runtime.loader`` uses it in the
isolated build environment, where the rest of ChunkHound is not importable.
"""

import os
import sys
from typing import BinaryIO

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


def acquire_file_lock(handle: BinaryIO) -> None:
    """Wait for an exclusive lock on ``handle``, a file opened with ``"a+b"``.

    On Windows the lock covers the file's first byte, so an empty file gets
    one written to it first.
    """
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    if sys.platform == "win32":
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


def release_file_lock(handle: BinaryIO) -> None:
    """Release a lock taken with ``acquire_file_lock``."""
    handle.seek(0)
    if sys.platform == "win32":
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
