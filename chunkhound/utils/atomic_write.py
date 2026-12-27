"""Atomic JSON write helper shared across daemon discovery, remote-config
persistence, and the auth token store.

Truncate-then-write (``open(path, "w")`` + ``json.dump``) leaves the target
in a partially-written state on SIGKILL, disk-full, or concurrent writers.
This helper writes to a sibling temp file, then commits via
``Path.replace`` — atomic on POSIX; on Windows the ``replace`` step is
retried through a short backoff to absorb transient ``PermissionError``
from antivirus scanners or other short-lived open-handle contention.

``fsync=True`` additionally flushes the temp file to disk before the rename
and fsyncs the parent directory after it, so a committed rename survives a
crash. Callers storing credentials (the auth token store) opt into it; other
callers leave it off to keep writes cheap.

Public entry point: :func:`write_json_atomically`.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_WINDOWS_REPLACE_RETRIES = 20
_WINDOWS_REPLACE_RETRY_DELAY = 0.01


def _is_windows_platform() -> bool:
    return sys.platform == "win32"


def _fsync_directory(directory: Path) -> None:
    """Best-effort fsync of ``directory`` so a committed rename survives a crash.

    Renaming a temp file over the target updates a directory entry; fsyncing the
    file alone does not persist that entry. This is a no-op where directory fsync
    is unavailable (no ``O_DIRECTORY``, e.g. Windows) or fails, since durability
    of the written data is not worth failing a successful write over.
    """
    if not hasattr(os, "O_DIRECTORY"):
        return
    try:
        dir_fd = os.open(directory, os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def write_json_atomically(
    path: Path,
    data: dict[str, Any],
    *,
    private: bool = False,
    indent: int | None = None,
    sort_keys: bool = False,
    trailing_newline: bool = False,
    fsync: bool = False,
) -> None:
    """Write ``data`` as JSON to ``path`` atomically via a sibling temp file.

    ``indent`` and ``sort_keys`` are forwarded to ``json.dump``; other
    ``json.dump`` formatting is fixed to keep the helper small.
    ``private=True`` chmods the final file to ``0o600`` on POSIX (Windows
    no-op) — for lock/registry files that may embed secrets.
    ``trailing_newline=True`` appends a final ``\\n`` for human-readable
    config files. ``fsync=True`` flushes the temp file to disk before the
    rename and fsyncs the parent directory after it, so the committed rename
    is durable across a crash (POSIX only for the directory commit; Windows
    relies on its own flush semantics).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=indent, sort_keys=sort_keys)
            if trailing_newline:
                f.write("\n")
            if fsync:
                f.flush()
                os.fsync(f.fileno())
        for attempt in range(_WINDOWS_REPLACE_RETRIES):
            try:
                tmp_path.replace(path)
                break
            except PermissionError:
                if (
                    not _is_windows_platform()
                    or attempt >= _WINDOWS_REPLACE_RETRIES - 1
                ):
                    raise
                time.sleep(_WINDOWS_REPLACE_RETRY_DELAY)
        if fsync:
            # Commit the rename itself, not just the file contents.
            _fsync_directory(path.parent)
    except Exception:
        # Best-effort tmp cleanup; swallow unlink errors so the original
        # write failure is what surfaces to the caller.
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass
        raise
    if private and sys.platform != "win32":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
