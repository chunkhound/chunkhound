"""New-version notification: PyPI check, local records and the due decision.

Transport-independent half of the feature. It imports no MCP or CLI types; the
CLI (``chunkhound/api/cli/main.py``) and the MCP servers
(``chunkhound/mcp_server/base.py``) only deliver what this module decides.

Two records live in ``platform_cache_root()``:

- ``latest_release.json``: written only by the PyPI check.
- ``last_notice.json``: written only by ``reserve`` and ``mark_failure``. The CLI
  and MCP share it on purpose, so a notice through one path suppresses both.

Nothing here may affect the command or tool call it runs in: every public
function that does I/O logs failures at debug level and returns.
"""

import errno
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from packaging.version import InvalidVersion, Version

from chunkhound.utils.atomic_write import write_json_atomically
from chunkhound.utils.cache_paths import platform_cache_root

PYPI_URL = "https://pypi.org/pypi/chunkhound/json"

_LATEST_RECORD = "latest_release.json"
_NOTICE_RECORD = "last_notice.json"
_NOTICE_LOCK = "last_notice.lock"

_DAY_SECONDS = 24 * 60 * 60.0
_LATEST_FRESH_SECONDS = _DAY_SECONDS
_REPEAT_AFTER_FAILURE_SECONDS = _DAY_SECONDS
_REPEAT_AFTER_SUCCESS_SECONDS = 7 * _DAY_SECONDS
ACCEPT_MAX_AGE_SECONDS = 60 * 60.0

_FETCH_TIMEOUT_SECONDS = 2.0
_FETCH_MAX_BYTES = 1_000_000
_LOCK_BUDGET_SECONDS = 0.1
_LOCK_POLL_SECONDS = 0.01
_OPENER_TIMEOUT_SECONDS = 2.0

_STRICT_RELEASE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
_LOCK_CONTENTION_ERRNOS = frozenset({errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK})

_notice_thread_lock = threading.Lock()
_fetch_lock = threading.Lock()
_fetch_thread: threading.Thread | None = None
# Set when the latest-release record could not be written. Without it, a
# read-only cache directory would turn every tool call into a PyPI request.
_fetch_unrecorded_at: float | None = None


@dataclass(frozen=True)
class _LatestRecord:
    version: Version | None
    checked_at: float


@dataclass(frozen=True)
class _NoticeRecord:
    version: Version
    last_attempted: float
    succeeded: bool


# ----------------------------------------------------------------------
# Version and install facts
# ----------------------------------------------------------------------


def _strict_release(value: object) -> Version | None:
    """Parse a strict ``X.Y.Z`` release; anything else is ``None``."""
    if not isinstance(value, str) or not _STRICT_RELEASE.fullmatch(value):
        return None
    try:
        return Version(value)
    except ValueError:  # InvalidVersion, or an integer too long to convert
        return None


@cache
def _notifiable_install() -> Version | None:
    """Installed version, or ``None`` when this install must not be notified.

    That covers an unknown version, a dev build, a local ``+`` segment and an
    editable install. Git and URL installs are not skipped.
    """
    try:
        distribution = importlib.metadata.distribution("chunkhound")
        installed = Version(distribution.version)
        direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    except (importlib.metadata.PackageNotFoundError, InvalidVersion, ValueError):
        return None
    if installed.is_devrelease or installed.local is not None:
        return None
    dir_info = direct_url.get("dir_info") if isinstance(direct_url, dict) else None
    if isinstance(dir_info, dict) and dir_info.get("editable") is True:
        return None
    return installed


def reset_install_cache() -> None:
    """Forget the cached install facts (tests only)."""
    _notifiable_install.cache_clear()


def is_enabled(config: Any) -> bool:
    """Return ``config.update_check.enabled``, ``True`` when absent."""
    return bool(getattr(getattr(config, "update_check", None), "enabled", True))


def is_check_disabled(config_enabled: bool) -> bool:
    """Whether neither a request nor a notice may happen in this process."""
    if not config_enabled:
        return True
    if os.environ.get("CI", "").strip().lower() not in ("", "0", "false"):
        return True
    return _notifiable_install() is None


# ----------------------------------------------------------------------
# Records
# ----------------------------------------------------------------------


def _read_record(path: Path) -> dict[str, Any]:
    """Read a JSON object; a missing or corrupt file is an empty record."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _timestamp(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _read_latest(cache_dir: Path) -> _LatestRecord | None:
    data = _read_record(cache_dir / _LATEST_RECORD)
    checked_at = _timestamp(data.get("checked_at"))
    if checked_at is None or not isinstance(data.get("ok"), bool):
        return None
    if "latest" not in data:
        return None
    version = _strict_release(data["latest"])
    if version is None and data["latest"] is not None:
        return None
    return _LatestRecord(version, checked_at)


def _read_notice(cache_dir: Path) -> _NoticeRecord | None:
    data = _read_record(cache_dir / _NOTICE_RECORD)
    version = _strict_release(data.get("version"))
    last_attempted = _timestamp(data.get("last_attempted"))
    outcome = data.get("last_outcome")
    if version is None or last_attempted is None:
        return None
    if outcome not in ("success", "failure"):
        return None
    return _NoticeRecord(version, last_attempted, outcome == "success")


def _write_notice(
    cache_dir: Path,
    version: str,
    now: float,
    outcome: Literal["success", "failure"],
) -> None:
    write_json_atomically(
        cache_dir / _NOTICE_RECORD,
        {"version": version, "last_attempted": now, "last_outcome": outcome},
    )


# ----------------------------------------------------------------------
# PyPI check
# ----------------------------------------------------------------------


def _download_latest() -> str:
    with urllib.request.urlopen(PYPI_URL, timeout=_FETCH_TIMEOUT_SECONDS) as response:
        declared = response.headers.get("Content-Length")
        body = response.read(_FETCH_MAX_BYTES + 1)
    if len(body) > _FETCH_MAX_BYTES:
        raise ValueError("PyPI response is too large")
    # http.client returns a short body from read(amt) without raising.
    if declared is not None and len(body) < int(declared):
        raise ValueError("PyPI response is truncated")
    version = _strict_release(json.loads(body)["info"]["version"])
    if version is None:
        raise ValueError("PyPI version is not a strict X.Y.Z release")
    return str(version)


def fetch_latest(now: float | None = None, cache_dir: Path | None = None) -> None:
    """Refresh ``latest_release.json``. Never raises.

    A failed fetch keeps the last known version and is retried after a day.
    """
    global _fetch_unrecorded_at
    latest: str | None = None
    try:
        latest = _download_latest()
    except Exception as e:
        logger.debug(f"Update check: PyPI request failed: {e}")
    try:
        directory = cache_dir or platform_cache_root()
        ok = latest is not None
        if latest is None:
            previous = _read_latest(directory)
            if previous is not None and previous.version is not None:
                latest = str(previous.version)
        write_json_atomically(
            directory / _LATEST_RECORD,
            {
                "latest": latest,
                "checked_at": time.time() if now is None else now,
                "ok": ok,
            },
        )
        _fetch_unrecorded_at = None
    except Exception as e:
        _fetch_unrecorded_at = time.monotonic()
        logger.debug(f"Update check: could not record the latest release: {e}")


def _latest_is_stale() -> bool:
    if (
        _fetch_unrecorded_at is not None
        and time.monotonic() - _fetch_unrecorded_at < _LATEST_FRESH_SECONDS
    ):
        return False
    record = _read_latest(platform_cache_root())
    if record is None:
        return True
    # A timestamp in the future is stale, and the next fetch rewrites it.
    return not 0 <= time.time() - record.checked_at < _LATEST_FRESH_SECONDS


def start_background_fetch_if_stale(enabled: bool) -> threading.Thread | None:
    """Start one daemon thread when the record is stale and none is running."""
    global _fetch_thread
    try:
        if is_check_disabled(enabled):
            return None
        with _fetch_lock:
            if _fetch_thread is not None and _fetch_thread.is_alive():
                return None
            if not _latest_is_stale():
                return None
            thread = threading.Thread(
                target=fetch_latest, name="chunkhound-update-check", daemon=True
            )
            thread.start()
            _fetch_thread = thread
            return thread
    except Exception as e:
        logger.debug(f"Update check: could not start: {e}")
        return None


def join_fetch(timeout: float) -> None:
    """Wait at most ``timeout`` seconds for the running fetch."""
    thread = _fetch_thread
    if thread is not None:
        thread.join(timeout)


# ----------------------------------------------------------------------
# Notice decision
# ----------------------------------------------------------------------


def due(now: float | None = None, cache_dir: Path | None = None) -> str | None:
    """Return the version to announce now, or ``None``. Pure read."""
    directory = cache_dir or platform_cache_root()
    installed = _notifiable_install()
    latest = _read_latest(directory)
    if installed is None or latest is None or latest.version is None:
        return None
    if latest.version <= installed:
        return None
    notice = _read_notice(directory)
    if notice is not None and latest.version <= notice.version:
        current = time.time() if now is None else now
        # Negative for a time in the future, so that counts as just attempted.
        elapsed = current - notice.last_attempted
        interval = (
            _REPEAT_AFTER_SUCCESS_SECONDS
            if notice.succeeded
            else _REPEAT_AFTER_FAILURE_SECONDS
        )
        if elapsed < interval:
            return None
    return str(latest.version)


def _try_lock_file(fd: int) -> None:
    """Lock byte 0 without blocking; raises ``OSError`` when it is held."""
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def _notice_lock(cache_dir: Path) -> Iterator[None]:
    """Hold the cross-process notice lock, or raise within the 100 ms budget.

    Callers run on the event loop, so this never waits longer than the budget.
    Contention is retried inside it; any other lock error is raised at once.
    """
    deadline = time.monotonic() + _LOCK_BUDGET_SECONDS
    if not _notice_thread_lock.acquire(timeout=_LOCK_BUDGET_SECONDS):
        raise TimeoutError("notice lock is held by another thread")
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(cache_dir / _NOTICE_LOCK, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            while True:
                try:
                    _try_lock_file(fd)
                    break
                except OSError as e:
                    if e.errno not in _LOCK_CONTENTION_ERRNOS:
                        raise
                    if time.monotonic() + _LOCK_POLL_SECONDS >= deadline:
                        raise TimeoutError(
                            "notice lock is held by another process"
                        ) from e
                time.sleep(_LOCK_POLL_SECONDS)
            try:
                yield
            finally:
                _unlock_file(fd)
        finally:
            os.close(fd)
    finally:
        _notice_thread_lock.release()


def reserve(now: float | None = None, cache_dir: Path | None = None) -> str | None:
    """Atomically claim the due notice. ``None`` means do not announce.

    Fails closed: when the lock is held elsewhere or the record cannot be
    written, nothing is announced this time.
    """
    try:
        directory = cache_dir or platform_cache_root()
        if due(now, directory) is None:
            return None
        with _notice_lock(directory):
            version = due(now, directory)
            if version is not None:
                _write_notice(
                    directory, version, time.time() if now is None else now, "success"
                )
            return version
    except Exception as e:
        logger.debug(f"Update check: notice not reserved: {e}")
        return None


def mark_failure(
    version: str, now: float | None = None, cache_dir: Path | None = None
) -> None:
    """Record a failed delivery while the record still holds ``version``."""
    try:
        directory = cache_dir or platform_cache_root()
        with _notice_lock(directory):
            notice = _read_notice(directory)
            if notice is None or notice.version != _strict_release(version):
                return
            _write_notice(
                directory, version, time.time() if now is None else now, "failure"
            )
    except Exception as e:
        logger.debug(f"Update check: failed notice not recorded: {e}")


def accept_allowed_2026(
    version: str, now: float | None = None, cache_dir: Path | None = None
) -> bool:
    """Record-based half of the Accept gate for a 2026-07-28 retry."""
    directory = cache_dir or platform_cache_root()
    prompted = _strict_release(version)
    notice = _read_notice(directory)
    latest = _read_latest(directory)
    if prompted is None or notice is None or latest is None:
        return False
    current = time.time() if now is None else now
    age = current - notice.last_attempted
    return notice.version == prompted == latest.version and age < ACCEPT_MAX_AGE_SECONDS


# ----------------------------------------------------------------------
# Texts and release page
# ----------------------------------------------------------------------


def cli_notice_text(version: str) -> str | None:
    if _strict_release(version) is None:
        return None
    return (
        f"A new version of ChunkHound ({version}) is available. "
        "To update, run: uv tool upgrade chunkhound"
    )


def release_url(version: str) -> str | None:
    if _strict_release(version) is None:
        return None
    return f"https://github.com/chunkhound/chunkhound/releases/tag/v{version}"


def prompt_text(version: str) -> str | None:
    notice = cli_notice_text(version)
    if notice is None:
        return None
    return f"{notice}. Accept opens the release notes: {release_url(version)}"


def _can_show_browser() -> bool:
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    has_display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    return bool(has_display) or not sys.platform.startswith("linux")


def open_release_page(version: str) -> None:
    """Open the release page in the desktop browser. Call it off the event loop.

    ``webbrowser`` is avoided because it can start a terminal browser that takes
    over the tty. Nothing reaches stdout, which carries MCP frames.
    """
    url = release_url(version)
    if url is None or not _can_show_browser():
        return
    try:
        if sys.platform == "win32":
            os.startfile(url)
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.Popen(
                [opener, url],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            ).wait(timeout=_OPENER_TIMEOUT_SECONDS)
    except Exception as e:
        logger.debug(f"Update check: could not open the release page: {e}")


def declares_form_elicitation(client_capabilities: Any) -> bool:
    """Whether the client declared form-mode elicitation.

    An empty ``elicitation: {}`` means form mode (backwards-compatibility rule
    of the MCP elicitation spec); a ``url``-only client does not support forms.
    """
    elicitation = getattr(client_capabilities, "elicitation", None)
    if elicitation is None:
        return False
    return elicitation.form is not None or elicitation.url is None
