"""On-disk token storage shared by interactive OAuth providers.

The store persists the token payload as a JSON file that is readable only by
its owner (mode ``0600`` on POSIX). Writes are atomic (temp file + rename) so a
crash never truncates a previously valid file, and a cross-process file lock
serializes writers so two processes cannot corrupt or double-refresh the same
credentials.

On Windows ``chmod 0600`` is a no-op -- NTFS does not use POSIX permission bits
-- so the file there relies on the account's own directory ACLs. The directory
fsync that durably commits a rename is likewise POSIX-only.

Writes go through :func:`chunkhound.utils.atomic_write.write_json_atomically`
with ``private=True, fsync=True``: the shared helper carries the Windows
``os.replace`` retry/backoff (absorbing transient ``PermissionError`` from
antivirus scanners or open handles) and fsyncs both the file and its parent
directory. The token file additionally has to be written while the caller
already holds the lock (:meth:`TokenStore.save_unlocked`), which the helper
supports since it never takes a lock itself.

Async callers must use :meth:`TokenStore.async_lock` rather than :meth:`lock`:
acquiring a blocking ``filelock.FileLock`` on the event-loop thread would stall
every other coroutine on that loop -- including the MCP server's -- for as long
as another process holds the lock. :meth:`save_unlocked` is the writer to use
inside either lock.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

from filelock import AsyncFileLock, FileLock
from filelock import Timeout as FileLockTimeout

from chunkhound.utils.atomic_write import write_json_atomically

__all__ = ["TokenRecord", "TokenStore", "TokenStoreTimeoutError"]

logger = logging.getLogger(__name__)

#: How long a caller waits for the cross-process lock before giving up.
_LOCK_TIMEOUT_SECONDS = 30.0

#: Keys whose values are redacted from :class:`TokenRecord` representations.
_SENSITIVE_KEYS = frozenset(
    {"access_token", "refresh_token", "id_token", "client_secret", "device_code"}
)

_REDACTED = "***"


class TokenStoreTimeoutError(TimeoutError):
    """The cross-process token lock could not be acquired in time."""

    def __init__(self, path: str | Path, timeout: float) -> None:
        self.path = Path(path)
        self.timeout = timeout
        super().__init__(
            f"Timed out after {timeout:g}s waiting for the token lock at "
            f"{self.path}.lock. Another ChunkHound process is holding it."
        )


class TokenRecord(dict[str, Any]):
    """A token payload whose ``repr()`` never reveals token values.

    Token payloads are plain mappings, so the provider stack and the JSON file
    both see an ordinary ``dict``. The subclass exists purely so that an
    accidental ``repr()``, ``str()`` or log formatting of a loaded record
    cannot print a bearer or refresh token.
    """

    def __repr__(self) -> str:
        redacted = {
            key: (_REDACTED if key in _SENSITIVE_KEYS and value else value)
            for key, value in self.items()
        }
        return f"{type(self).__name__}({redacted!r})"

    __str__ = __repr__


class TokenStore:
    """A mode-0600 JSON token file with an atomic writer and a process lock.

    The class is intentionally agnostic about the payload schema: providers
    choose the keys they persist. The one key the store understands is
    ``access_token``, which :meth:`has_credential` inspects.

    Use one instance per token file. ``filelock`` locks are reentrant per
    instance, so a second in-process caller sharing one store would not be
    excluded by :meth:`lock`/:meth:`async_lock` -- it would simply acquire the
    lock the first holder already holds. Two providers that must serialise
    against each other should therefore share a single :class:`TokenStore`
    instance for the same file, not construct one each.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        lock_path = f"{self.path}.lock"
        self._lock = FileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS)
        # A separate handle on the same lock file for async callers. Sync and
        # async callers must not hold both at once: flock() on two descriptors
        # of the same file in one process would deadlock, which is why the
        # async path writes through :meth:`save_unlocked` instead of
        # :meth:`save`.
        self._async_lock = AsyncFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS)

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Hold the cross-process lock for the duration of the (sync) block.

        Callers should :meth:`load` again inside the block: another process may
        have rotated the token between their first read and the lock. Raises
        :class:`TokenStoreTimeoutError` when the lock stays held too long.
        """
        try:
            self._lock.acquire()
        except FileLockTimeout as exc:
            raise TokenStoreTimeoutError(self.path, _LOCK_TIMEOUT_SECONDS) from exc
        try:
            yield
        finally:
            self._lock.release()

    @asynccontextmanager
    async def async_lock(self) -> AsyncIterator[None]:
        """Async-safe :meth:`lock` for callers on an event loop.

        The lock is held across ``await`` points without stalling the loop, so
        a provider can serialize a refresh (including its network round-trip)
        across processes. Raises :class:`TokenStoreTimeoutError` on timeout.
        """
        try:
            await self._async_lock.acquire()
        except FileLockTimeout as exc:
            raise TokenStoreTimeoutError(self.path, _LOCK_TIMEOUT_SECONDS) from exc
        try:
            yield
        finally:
            await self._async_lock.release()

    def load(self) -> TokenRecord | None:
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
            logger.warning(
                "Token file %s is not valid JSON; ignoring it and treating the "
                "provider as unauthenticated.",
                self.path,
            )
            return None
        if not isinstance(data, Mapping):
            logger.warning(
                "Token file %s does not hold a JSON object (got %s); ignoring it.",
                self.path,
                type(data).__name__,
            )
            return None
        return TokenRecord(data)

    def save(self, tokens: Mapping[str, Any]) -> None:
        """Atomically write ``tokens`` as JSON, mode 0600, under the lock.

        Sync entry point. Async callers that already hold
        :meth:`async_lock` must call :meth:`save_unlocked` instead, so the
        write does not try to take the lock a second time.
        """
        with self.lock():
            self.save_unlocked(tokens)

    def save_unlocked(self, tokens: Mapping[str, Any]) -> None:
        """Atomically write ``tokens`` assuming the caller holds the lock.

        Pair this with :meth:`lock` or :meth:`async_lock`; it performs the
        atomic write only and never acquires the lock itself. The write goes
        through :func:`write_json_atomically` (``private=True, fsync=True``):
        temp file + rename, 0600 on POSIX, fsync of the file and its parent
        directory, and the helper's Windows ``os.replace`` retry/backoff. If
        anything fails before the rename the previous file (and its
        permissions) is left untouched and the temp file is removed.
        """
        write_json_atomically(
            self.path,
            dict(tokens),
            private=True,
            indent=2,
            sort_keys=True,
            fsync=True,
        )
        logger.debug("Saved %d token field(s) to %s", len(tokens), self.path)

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
