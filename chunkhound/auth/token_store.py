"""On-disk token storage shared by interactive OAuth providers.

The store persists the token payload as a JSON file that is readable only by
its owner (mode ``0600``). Writes are atomic (temp file + rename) so a crash
never truncates a previously valid file, and a cross-process file lock
serializes writers so two processes cannot corrupt or double-refresh the same
credentials.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from filelock import FileLock

__all__ = ["TokenStore"]

#: Owner-only permissions for the token file.
_FILE_MODE = 0o600

#: How long a caller waits for the cross-process lock before giving up.
_LOCK_TIMEOUT_SECONDS = 30.0


class TokenStore:
    """A mode-0600 JSON token file with an atomic writer and a process lock.

    The class is intentionally agnostic about the payload schema: providers
    choose the keys they persist. The one key the store understands is
    ``access_token``, which :meth:`has_credential` inspects.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = FileLock(f"{self.path}.lock", timeout=_LOCK_TIMEOUT_SECONDS)

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Hold the cross-process lock for the duration of the block.

        Callers should :meth:`load` again inside the block: another process may
        have rotated the token between their first read and the lock.
        """
        with self._lock:
            yield

    def load(self) -> dict[str, Any] | None:
        """Return the stored payload, or ``None`` when nothing is stored.

        A file that exists but is empty or unreadable is treated as absent
        rather than raising, so a half-written or truncated file from an older
        version fails safe (the provider then asks the user to log in again).
        """
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        if not raw.strip():
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        return data

    def save(self, tokens: dict[str, Any]) -> None:
        """Atomically write ``tokens`` as JSON, mode 0600, under the lock.

        The payload is written to a temp file in the same directory, flushed to
        disk, chmod-ed to 0600 and renamed over the target. If anything fails
        before the rename, the previous file (and its permissions) is left
        untouched and the temp file is removed.
        """
        payload = json.dumps(tokens, indent=2, sort_keys=True)
        with self.lock():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=self.path.parent, prefix=f".{self.path.name}.", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(tmp_name, _FILE_MODE)
                os.replace(tmp_name, self.path)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except FileNotFoundError:
                    pass
                raise

    def has_credential(self) -> bool:
        """Whether a stored credential exists, without any network I/O.

        Used by the synchronous availability check: it answers "has the user
        logged in?" and never triggers a refresh. A credential counts as present
        when the stored payload carries a non-empty access token.
        """
        tokens = self.load()
        if not tokens:
            return False
        return bool(tokens.get("access_token"))
