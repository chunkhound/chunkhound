"""Daemon discovery via lock file and IPC transport.

Handles:
- Runtime-scoped lock file creation/reading for a canonical project root
- Runtime-scoped IPC address derivation from project directory hash
- Daemon liveness checking (PID + connectivity)
- Starting a new daemon subprocess when none is running
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from chunkhound.utils.atomic_write import write_json_atomically
from chunkhound.utils.python_command import python_module_command
from chunkhound.utils.windows_constants import IS_WINDOWS

from .process import pid_alive

# Runtime-scoped lock files keyed by canonical project root hash
_LOCKS_DIR_NAME = "daemon-locks"
# Runtime-scoped starter locks — prevent duplicate spawns within one environment
_STARTER_LOCKS_DIR_NAME = "daemon-starter-locks"
# User-scoped runtime directory override (used by tests and debugging)
_RUNTIME_DIR_ENV = "CHUNKHOUND_DAEMON_RUNTIME_DIR"
# User-scoped registry of running daemons, keyed by canonical project root hash
_REGISTRY_DIR_NAME = "daemon-registry"
# Dedicated user-scoped registry directory override (used by tests and
# debugging). The registry dir is intentionally not resolved from the runtime
# dir so two daemons under different CHUNKHOUND_DAEMON_RUNTIME_DIR values can
# still discover each other through the cross-runtime overlap gate.
_REGISTRY_DIR_ENV = "CHUNKHOUND_DAEMON_REGISTRY_DIR"
# Runtime-scoped startup lock — serializes overlap checks across project roots
# within one runtime dir (note: the name is historical; this lock is NOT
# user-scoped — see _CROSS_RUNTIME_STARTUP_LOCKS_DIR_NAME for the cross-runtime
# per-root barrier).
_GLOBAL_STARTUP_LOCK_NAME = "daemon.global.startup.lock"
# User-scoped, user-wide cross-runtime startup lock — a single file that
# serializes the find_conflicting_daemon → spawn critical section across every
# canonical project root. Hash-keying this lock per-root only covers exact
# same-root startups and lets two proxies on parent/child roots (e.g. /proj and
# /proj/sub) race past each other before either publishes a registry entry, so
# the barrier is deliberately user-wide. Daemon startup is infrequent and
# brief, so serializing unrelated-root startups is acceptable.
# Stored as a sibling of the user-scoped daemon-registry dir so
# CHUNKHOUND_DAEMON_REGISTRY_DIR overrides isolate this lock in tests.
_CROSS_RUNTIME_STARTUP_LOCK_NAME = "daemon-startup.lock"
# Short runtime-scoped socket root (Linux/macOS) to stay within AF_UNIX limits
_SOCKETS_DIR_NAME = "chunkhound-daemon-sockets"
_WINDOWS_LOOPBACK_HOST = "127.0.0.1"
_WINDOWS_PORT_BASE = 49_152
_WINDOWS_PORT_SPAN = 16_384
# How long to wait out another process that has our lock file open (200 ms)
_WINDOWS_FILE_IN_USE_RETRIES = 20
_WINDOWS_FILE_IN_USE_RETRY_DELAY = 0.01
# Startup polling interval and timeout
_STARTUP_POLL_INTERVAL = 0.1
_STARTUP_TIMEOUT = float(os.environ.get("CHUNKHOUND_DAEMON_STARTUP_TIMEOUT", "60"))


def _wait_while_in_use[T](operation: Callable[[], T]) -> T:
    """Run a lock file operation, retrying while Windows reports the file in use."""
    for _ in range(_WINDOWS_FILE_IN_USE_RETRIES - 1):
        try:
            return operation()
        except PermissionError:
            if not IS_WINDOWS:
                raise
            time.sleep(_WINDOWS_FILE_IN_USE_RETRY_DELAY)
    return operation()


def _canonical_project_dir(project_dir: Path) -> Path:
    """Return the canonical project root used for daemon identity."""
    return project_dir.resolve()


def _normalized_project_dir(project_dir: Path) -> Path:
    """Return the comparison-safe project root for overlap checks."""
    canonical = _canonical_project_dir(project_dir)
    if sys.platform == "win32":
        return Path(os.path.normcase(str(canonical)))
    return canonical


def _project_dir_identity(project_dir: Path) -> str:
    """Return the stable string identity used for hashing and comparisons."""
    return str(_normalized_project_dir(project_dir))


def _project_dir_hash(project_dir: Path, *, length: int) -> str:
    """Return a stable hash of the canonical project identity."""
    return hashlib.sha256(_project_dir_identity(project_dir).encode()).hexdigest()[
        :length
    ]


def _runtime_owner_tag() -> str:
    """Return a filesystem-safe tag for user-scoped runtime state."""
    if hasattr(os, "getuid"):
        return str(os.getuid())

    username = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
    safe = "".join(c if c.isalnum() or c in "-._" else "-" for c in username)
    return safe or "user"


def _default_runtime_dir() -> Path:
    """Return the user-scoped runtime directory for daemon metadata."""
    override = os.environ.get(_RUNTIME_DIR_ENV)
    if override:
        return Path(override).expanduser()

    suffix = f"chunkhound-{_runtime_owner_tag()}"
    if sys.platform != "win32":
        runtime_root = os.environ.get("XDG_RUNTIME_DIR")
        if runtime_root:
            return Path(runtime_root) / suffix

    return Path(tempfile.gettempdir()) / suffix


def _default_registry_dir() -> Path:
    """Return the user-scoped registry dir for the cross-runtime overlap gate.

    Deliberately independent of ``_default_runtime_dir`` so daemons launched
    under different ``CHUNKHOUND_DAEMON_RUNTIME_DIR`` values still discover
    each other through the cross-runtime registry pass. Callers that want
    test isolation should override the dedicated registry env var rather
    than leaning on the runtime-dir env var.
    """
    override = os.environ.get(_REGISTRY_DIR_ENV)
    if override:
        return Path(override).expanduser()

    suffix = f"chunkhound-{_runtime_owner_tag()}-registry"
    return Path(tempfile.gettempdir()) / suffix


def _runtime_dir_identity(runtime_dir: Path) -> str:
    """Return the comparison-safe runtime identity used for transport scoping."""
    resolved = runtime_dir.expanduser().resolve()
    if sys.platform == "win32":
        return os.path.normcase(str(resolved))
    return str(resolved)


def _runtime_scoped_transport_hash(project_dir: Path, runtime_dir: Path) -> str:
    """Return a stable transport hash scoped to the canonical root and runtime."""
    identity = (
        f"{_project_dir_identity(project_dir)}|{_runtime_dir_identity(runtime_dir)}"
    )
    return hashlib.sha256(identity.encode()).hexdigest()


def _runtime_socket_scope_hash(runtime_dir: Path) -> str:
    """Return a short stable hash for Unix socket directory scoping."""
    return hashlib.sha256(_runtime_dir_identity(runtime_dir).encode()).hexdigest()[:12]


def _unix_socket_root() -> Path:
    """Return a fixed short POSIX root for daemon Unix sockets."""
    return Path("/tmp") / _SOCKETS_DIR_NAME


def _parse_tcp_address(address: str) -> tuple[str, int] | None:
    """Parse a TCP loopback address or return None for other transports."""
    if not address.startswith("tcp:"):
        return None
    parts = address.split(":", 2)
    if len(parts) != 3:
        return None
    try:
        return parts[1], int(parts[2])
    except ValueError:
        return None


def _windows_loopback_port_is_bindable(host: str, port: int) -> bool:
    """Return True when a Windows loopback port can be bound right now."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, port))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def _roots_overlap(root_a: Path, root_b: Path) -> bool:
    """Return True if two canonical roots are identical or nested."""
    left = _normalized_project_dir(root_a)
    right = _normalized_project_dir(root_b)
    if left == right:
        return True
    try:
        right.relative_to(left)
        return True
    except ValueError:
        pass
    try:
        left.relative_to(right)
        return True
    except ValueError:
        return False


def _parse_startup_log_timestamp(line: str) -> datetime | None:
    if not line.startswith("["):
        return None
    closing = line.find("]")
    if closing <= 1:
        return None
    raw_timestamp = line[1:closing]
    normalized = (
        raw_timestamp.replace("Z", "+00:00")
        if raw_timestamp.endswith("Z")
        else raw_timestamp
    )
    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        return None


def _startup_elapsed_seconds(started_at: datetime) -> float:
    if started_at.tzinfo is None:
        return max((datetime.now() - started_at).total_seconds(), 0.0)
    return max((datetime.now(started_at.tzinfo) - started_at).total_seconds(), 0.0)


def _normalize_startup_breadcrumb_message(message: str) -> str:
    normalized = message.strip()
    if normalized.startswith("startup: "):
        return normalized.removeprefix("startup: ").strip()
    return normalized


def _startup_duration_seconds(message: str) -> float | None:
    if " duration=" not in message:
        return None
    duration_fragment = message.split(" duration=", 1)[1].split("s", 1)[0]
    try:
        return float(duration_fragment)
    except ValueError:
        return None


def _normalize_started_at(raw: object) -> float:
    """Coerce a started_at metadata field to float, defaulting on garbage.

    A malformed started_at must not raise during overlap-gate iteration.
    Losing the entry is precisely the failure mode that lets a second
    daemon slip past the cross-runtime overlap gate, so callers preserve
    the entry and only the timestamp degrades.
    """
    try:
        return float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


@dataclass(slots=True)
class DaemonStartupHandle:
    """Process handle and diagnostics surface for a daemon startup attempt."""

    process: subprocess.Popen[Any]
    log_path: Path


def _terminate_startup_handle_sync(startup: DaemonStartupHandle) -> None:
    """Best-effort terminate for a detached daemon startup child."""
    process = startup.process
    if process.poll() is not None:
        return
    try:
        process.terminate()
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2.0)
    except (OSError, subprocess.TimeoutExpired):
        return


async def _terminate_startup_handle(startup: DaemonStartupHandle) -> None:
    """Best-effort async wrapper for detached daemon child termination."""
    await asyncio.to_thread(_terminate_startup_handle_sync, startup)


def _startup_process_state(process: subprocess.Popen[Any]) -> str:
    """Return a compact process-state string for startup diagnostics."""
    details: list[str] = []
    pid = getattr(process, "pid", None)
    if isinstance(pid, int):
        details.append(f"pid={pid}")
    try:
        returncode = process.poll()
    except Exception as error:
        details.append(f"process_state=poll_error {error!r}")
    else:
        if returncode is None:
            details.append("process_state=running")
        else:
            details.append(f"process_state=exited rc={returncode}")
    return ", ".join(details) or "process_state=unknown"


class DaemonDiscovery:
    """Locate or start the daemon for a given project directory."""

    def __init__(self, project_dir: Path) -> None:
        self._project_dir = _canonical_project_dir(project_dir)

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    def get_lock_path(self) -> Path:
        """Return the absolute path of the lock file."""
        return (
            self.get_runtime_dir()
            / _LOCKS_DIR_NAME
            / (f"{_project_dir_hash(self._project_dir, length=16)}.json")
        )

    def get_starter_lock_path(self) -> Path:
        """Return the absolute path of the starter lock file."""
        return (
            self.get_runtime_dir()
            / _STARTER_LOCKS_DIR_NAME
            / (f"{_project_dir_hash(self._project_dir, length=16)}.json")
        )

    def get_runtime_dir(self) -> Path:
        """Return the user-scoped runtime directory for daemon metadata."""
        return _default_runtime_dir()

    def get_registry_dir(self) -> Path:
        """Return the user-scoped daemon registry directory.

        Not resolved under :py:meth:`get_runtime_dir` — the registry is the
        cross-runtime overlap gate, so two daemons under different
        runtime-dir env values must still see each other here.
        """
        return _default_registry_dir() / _REGISTRY_DIR_NAME

    def get_global_startup_lock_path(self) -> Path:
        """Return the runtime-scoped global startup lock path.

        Despite the historical name, this lock only serializes overlap checks
        *within* one ``CHUNKHOUND_DAEMON_RUNTIME_DIR``. Cross-runtime same-root
        serialization is owned by :py:meth:`get_cross_runtime_startup_lock_path`.
        """
        return self.get_runtime_dir() / _GLOBAL_STARTUP_LOCK_NAME

    def get_cross_runtime_startup_lock_path(self) -> Path:
        """Return the user-wide cross-runtime startup lock path.

        Deliberately stored under :py:func:`_default_registry_dir` — *not*
        under :py:meth:`get_runtime_dir` — and deliberately a single file
        (not hash-keyed per canonical project root). A per-root hash would
        only serialize exact same-root startups, but the pre-registry race
        extends to parent/child overlapping roots (e.g. ``/proj`` and
        ``/proj/sub``) whose hashes differ, so the barrier must be user-wide.
        Daemon startup is infrequent and brief, so serializing unrelated-root
        startups on this file is acceptable.
        """
        return _default_registry_dir() / _CROSS_RUNTIME_STARTUP_LOCK_NAME

    def get_registry_entry_path(self) -> Path:
        """Return the registry entry path for this canonical project root."""
        return self.get_registry_dir() / (
            f"{_project_dir_hash(self._project_dir, length=16)}.json"
        )

    def get_socket_dir(self) -> Path:
        """Return the runtime-scoped Unix socket directory."""
        return _unix_socket_root() / _runtime_socket_scope_hash(self.get_runtime_dir())

    def _preferred_windows_ipc_address(self) -> str:
        """Return the preferred Windows loopback address for this runtime/root."""
        transport_hash = _runtime_scoped_transport_hash(
            self._project_dir,
            self.get_runtime_dir(),
        )
        port = _WINDOWS_PORT_BASE + (int(transport_hash[:8], 16) % _WINDOWS_PORT_SPAN)
        return f"tcp:{_WINDOWS_LOOPBACK_HOST}:{port}"

    def _live_runtime_windows_ports(self) -> set[int]:
        """Return live loopback ports already claimed by runtime lock files."""
        ports: set[int] = set()
        for entry in self._iter_validated_lock_entries():
            parsed = _parse_tcp_address(entry["socket_path"])
            if parsed is None:
                continue
            host, port = parsed
            if host == _WINDOWS_LOOPBACK_HOST:
                ports.add(port)
        return ports

    def _select_startup_ipc_address(self) -> str:
        """Return the IPC address to hand to a newly spawned daemon."""
        if sys.platform != "win32":
            return self.get_ipc_address()

        preferred = self._preferred_windows_ipc_address()
        parsed = _parse_tcp_address(preferred)
        if parsed is None:
            return preferred

        _host, preferred_port = parsed
        used_ports = self._live_runtime_windows_ports()
        for offset in range(_WINDOWS_PORT_SPAN):
            port = _WINDOWS_PORT_BASE + (
                (preferred_port - _WINDOWS_PORT_BASE + offset) % _WINDOWS_PORT_SPAN
            )
            if port in used_ports:
                continue
            if _windows_loopback_port_is_bindable(_WINDOWS_LOOPBACK_HOST, port):
                return f"tcp:{_WINDOWS_LOOPBACK_HOST}:{port}"

        raise RuntimeError(
            "No free Windows daemon IPC ports remain in the current runtime scope"
        )

    def get_ipc_address(self) -> str:
        """Derive a unique IPC address from the project directory.

        Linux/macOS: runtime-scoped Unix socket path.
        Windows: preferred runtime-scoped TCP loopback port.
        """
        if sys.platform == "win32":
            return self._preferred_windows_ipc_address()
        transport_hash = _runtime_scoped_transport_hash(
            self._project_dir,
            self.get_runtime_dir(),
        )
        return os.path.join(
            str(self.get_socket_dir()),
            f"chunkhound-{transport_hash[:8]}.sock",
        )

    def get_socket_path(self) -> str:
        """Return the authoritative socket path when a lock is published."""
        lock = self.read_lock()
        if lock is not None:
            socket_path = lock.get("socket_path")
            if isinstance(socket_path, str) and socket_path:
                return socket_path
        return self.get_ipc_address()

    def get_daemon_log_path(self) -> Path:
        """Return the daemon log path used for startup diagnostics."""
        return self._project_dir / ".chunkhound" / "daemon.log"

    @staticmethod
    def read_publication_file(path: Path) -> dict[str, Any] | None:
        """Read without deleting. Propagate I/O errors so writers defer repair."""
        try:
            with open(path) as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            return None

    def _read_json_file(self, path: Path) -> dict[str, Any] | None:
        try:
            return self.read_publication_file(path)
        except OSError:
            return None

    # ------------------------------------------------------------------
    # Lock file I/O
    # ------------------------------------------------------------------

    def read_lock(self) -> dict[str, Any] | None:
        """Read and parse the lock file.

        Returns:
            Dict with keys ``pid``, ``socket_path``, ``started_at``,
            ``process_started_at``, ``auth_token``, ``project_dir``, or
            ``None`` if the file does not exist or is corrupt.
        """
        return self._read_json_file(self.get_lock_path())

    def read_starter_lock(self) -> dict[str, Any] | None:
        """Read and parse the starter lock file."""
        return self._read_json_file(self.get_starter_lock_path())

    def write_lock(
        self, pid: int, socket_path: str, auth_token: str | None = None
    ) -> None:
        """Write the lock file atomically.

        If *auth_token* is provided it is written as-is; otherwise a fresh
        token is generated.  On POSIX the file is chmod'd to 0o600 so only
        the owning user can read the auth token.
        """
        from .process import process_create_time

        lock_path = self.get_lock_path()
        data = {
            "pid": pid,
            "socket_path": socket_path,
            "started_at": time.time(),
            "process_started_at": process_create_time(pid),
            "project_dir": str(self._project_dir),
            "auth_token": (
                auth_token if auth_token is not None else secrets.token_hex(32)
            ),
        }
        write_json_atomically(lock_path, data, private=True)

    def lock_owner_pid(self) -> int | None:
        """Return the live PID this root's lock names, or ``None``.

        Propagates I/O errors so a daemon defers repair instead of overwriting.
        """
        lock = self.read_publication_file(self.get_lock_path())
        owner = lock.get("pid") if lock else None
        if isinstance(owner, int) and (owner == os.getpid() or pid_alive(owner)):
            return owner
        return None

    def remove_lock(self) -> None:
        """Remove the lock file, ignoring errors if it does not exist.

        Windows refuses the delete while another process reads or deletes the
        file, for example a second client starting on the same project. That
        lasts moments, so it is retried; a lasting refusal is raised.
        """
        _wait_while_in_use(lambda: self.get_lock_path().unlink(missing_ok=True))

    def _remove_lock_file(self, lock_path: Path) -> None:
        """Best-effort removal for stale or invalid runtime lock files.

        These belong to other projects, and the caller ignores the entry either
        way. On Windows the delete fails while another process has the file open.
        """
        try:
            lock_path.unlink()
        except OSError:
            pass

    def _validated_lock_entry(self, lock_path: Path) -> dict[str, Any] | None:
        """Return normalized live-daemon metadata from a runtime lock file."""
        lock = self._read_json_file(lock_path)
        if lock is None:
            return None

        project_dir_raw = lock.get("project_dir")
        pid = lock.get("pid")
        socket_path = lock.get("socket_path")
        started_at = lock.get("started_at", 0.0)
        if not isinstance(project_dir_raw, str) or not isinstance(pid, int):
            self._remove_lock_file(lock_path)
            return None
        if not isinstance(socket_path, str) or not socket_path:
            self._remove_lock_file(lock_path)
            return None

        root = _canonical_project_dir(Path(project_dir_raw))
        expected_lock_path = DaemonDiscovery(root).get_lock_path()
        if lock_path != expected_lock_path:
            self._remove_lock_file(lock_path)
            return None
        if not pid_alive(pid):
            self._remove_lock_file(lock_path)
            return None

        return {
            "project_dir": str(root),
            "pid": pid,
            "socket_path": socket_path,
            "lock_path": str(expected_lock_path),
            "started_at": _normalize_started_at(started_at),
        }

    def _iter_validated_lock_entries(self) -> list[dict[str, Any]]:
        """Return the current runtime's validated live daemon lock entries."""
        lock_dir = self.get_lock_path().parent
        if not lock_dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        for lock_path in lock_dir.glob("*.json"):
            entry = self._validated_lock_entry(lock_path)
            if entry is not None:
                entries.append(entry)
        return entries

    def _tail_daemon_log(
        self, log_path: Path | None = None, *, max_lines: int = 20
    ) -> str | None:
        """Return the recent daemon log tail, if one is available."""
        path = log_path or self.get_daemon_log_path()
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None
        if not text:
            return None
        return "\n".join(text.splitlines()[-max_lines:])

    def _startup_failure_context(
        self, log_path: Path | None = None
    ) -> dict[str, object] | None:
        """Extract phase/error context from daemon startup breadcrumbs."""
        log_tail = self._tail_daemon_log(log_path, max_lines=50)
        if not log_tail:
            return None

        startup_started_at: datetime | None = None
        last_phase: str | None = None
        last_error: str | None = None
        total_duration_seconds: float | None = None
        startup_completed = False
        completed_duration_seconds: float | None = None

        for raw_line in log_tail.splitlines():
            if "[startup]" not in raw_line:
                continue
            _, _, message = raw_line.partition("[startup]")
            message = _normalize_startup_breadcrumb_message(message)
            timestamp = _parse_startup_log_timestamp(raw_line)
            if message.startswith("startup tracking began"):
                startup_started_at = timestamp
                last_phase = None
                last_error = None
                total_duration_seconds = None
                startup_completed = False
                completed_duration_seconds = None
                continue
            if message.startswith("phase started: "):
                startup_completed = False
                completed_duration_seconds = None
                phase_name = message.removeprefix("phase started: ").strip()
                last_phase = phase_name or last_phase
                continue
            if message.startswith("phase completed: "):
                startup_completed = False
                completed_duration_seconds = None
                phase_name, _, _ = message.removeprefix("phase completed: ").partition(
                    " duration="
                )
                last_phase = phase_name.strip() or last_phase
                continue
            if message.startswith("phase failed: "):
                startup_completed = False
                completed_duration_seconds = None
                details = message.removeprefix("phase failed: ")
                phase_name, _, remainder = details.partition(" duration=")
                last_phase = phase_name.strip() or last_phase
                if " error=" in remainder:
                    error_text = remainder.split(" error=", 1)[1].strip()
                    if error_text:
                        last_error = error_text
                continue
            if message.startswith("startup completed"):
                startup_completed = True
                completed_duration_seconds = _startup_duration_seconds(message)
                continue
            if message.startswith("startup failed"):
                startup_completed = False
                total_duration_seconds = _startup_duration_seconds(message)
                if " error=" in message:
                    error_text = message.split(" error=", 1)[1].strip()
                    if error_text:
                        last_error = error_text
                continue

        if (
            last_phase is None
            and last_error is None
            and total_duration_seconds is None
            and startup_started_at is None
            and not startup_completed
        ):
            return None

        elapsed_seconds = total_duration_seconds
        if startup_completed:
            elapsed_seconds = completed_duration_seconds
        elif elapsed_seconds is None and startup_started_at is not None:
            elapsed_seconds = _startup_elapsed_seconds(startup_started_at)

        return {
            "last_phase": last_phase,
            "elapsed_seconds": elapsed_seconds,
            "last_error": last_error,
            "startup_completed": startup_completed,
            "completed_duration_seconds": completed_duration_seconds,
        }

    def format_startup_failure(
        self,
        *,
        prefix: str,
        log_path: Path | None = None,
        returncode: int | None = None,
    ) -> str:
        """Build a fast-fail startup error with optional daemon log context."""
        message = prefix
        if returncode is not None:
            message = f"{message} (exit code {returncode})"
        effective_log_path = log_path or self.get_daemon_log_path()
        startup_context = self._startup_failure_context(effective_log_path)
        if startup_context is not None:
            context_lines: list[str] = []
            if startup_context.get("startup_completed") is True:
                context_lines.append("Daemon startup status: completed")
            else:
                last_phase = startup_context.get("last_phase")
                if isinstance(last_phase, str) and last_phase:
                    context_lines.append(f"Last known startup phase: {last_phase}")
                elapsed_seconds = startup_context.get("elapsed_seconds")
                if isinstance(elapsed_seconds, float):
                    context_lines.append(
                        f"Elapsed startup duration so far: {elapsed_seconds:.3f}s"
                    )
                last_error = startup_context.get("last_error")
                if isinstance(last_error, str) and last_error:
                    context_lines.append(f"Last startup error: {last_error}")
            if context_lines:
                message = f"{message}\n" + "\n".join(context_lines)
        log_tail = self._tail_daemon_log(effective_log_path)
        log_context = f"Daemon log path: {effective_log_path}"
        if log_tail:
            return f"{message}\n{log_context}\nRecent daemon log output:\n{log_tail}"
        return f"{message}\n{log_context}\nDaemon log was empty or unavailable"

    def _registry_identity(self, socket_path: str) -> dict[str, str]:
        return {
            "project_dir": str(self._project_dir),
            "socket_path": socket_path,
            "lock_path": str(self.get_lock_path()),
        }

    def write_registry_entry(self, pid: int, socket_path: str) -> None:
        """Publish this daemon in the user-scoped registry."""
        data = {
            **self._registry_identity(socket_path),
            "pid": pid,
            "started_at": time.time(),
        }
        write_json_atomically(self.get_registry_entry_path(), data)

    def registry_owner_pid(self, socket_path: str) -> int | None:
        """Return the live PID that owns this root's registry entry, or ``None``.

        This process owns it only if the entry is what ``write_registry_entry``
        writes for *socket_path*. The registry is shared across runtimes, so a
        different PID owns it only if its own lock corroborates it.
        Propagates I/O errors so a daemon defers repair instead of overwriting.
        """
        entry = self.read_publication_file(self.get_registry_entry_path())
        owner = entry.get("pid") if entry else None
        if entry is None or not isinstance(owner, int):
            return None
        if owner == os.getpid():
            identity = self._registry_identity(socket_path)
            if all(entry.get(key) == value for key, value in identity.items()):
                return owner
            return None
        return owner if self.validate_registry_entry(entry) else None

    def remove_registry_entry(self) -> None:
        """Remove this daemon's registry entry if present."""
        try:
            self.get_registry_entry_path().unlink()
        except FileNotFoundError:
            pass

    def _overlap_error(self, conflict: dict[str, Any]) -> RuntimeError:
        """Build the overlap error raised when a conflicting daemon is live."""
        conflict_root = str(conflict["project_dir"])
        conflict_pid = conflict.get("pid")
        pid_suffix = f" (pid {conflict_pid})" if isinstance(conflict_pid, int) else ""
        return RuntimeError(
            f"Cannot start ChunkHound daemon for '{self._project_dir}' because "
            f"a daemon is already running for overlapping root '{conflict_root}'"
            f"{pid_suffix}. Overlapping daemon roots are not supported."
        )

    def _remove_registry_entry_file(self, entry_path: Path) -> None:
        """Best-effort removal for a stale registry entry."""
        try:
            entry_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def _validated_registry_entry(self, entry_path: Path) -> dict[str, Any] | None:
        """Prune invalid entries during discovery only."""
        try:
            entry = self.read_publication_file(entry_path)
            if entry is not None:
                validated = self.validate_registry_entry(entry)
                if validated is not None:
                    return validated
        except OSError:
            pass
        self._remove_registry_entry_file(entry_path)
        return None

    def validate_registry_entry(self, entry: dict[str, Any]) -> dict[str, Any] | None:
        """Return authoritative live-daemon metadata for a registry entry.

        Trusts the ``lock_path`` stored in the entry as the absolute path of
        the authoritative lock file for that daemon — not a path derived
        from the current process's runtime dir. That lets the cross-runtime
        overlap gate validate daemons whose lock files live under a
        different ``CHUNKHOUND_DAEMON_RUNTIME_DIR``.
        """
        project_dir_raw = entry.get("project_dir")
        pid = entry.get("pid")
        lock_path_raw = entry.get("lock_path")
        if (
            not isinstance(project_dir_raw, str)
            or not isinstance(pid, int)
            or not isinstance(lock_path_raw, str)
            or not lock_path_raw
        ):
            return None

        root = _canonical_project_dir(Path(project_dir_raw))

        if not pid_alive(pid):
            return None

        stored_lock_path = Path(lock_path_raw)
        lock = self.read_publication_file(stored_lock_path)
        if lock is None:
            return None

        lock_pid = lock.get("pid")
        if not isinstance(lock_pid, int) or lock_pid != pid:
            return None

        lock_project_dir = lock.get("project_dir")
        if isinstance(lock_project_dir, str):
            if _canonical_project_dir(Path(lock_project_dir)) != root:
                return None

        return {
            "project_dir": str(root),
            "pid": pid,
            "socket_path": str(lock.get("socket_path", entry.get("socket_path", ""))),
            "lock_path": str(stored_lock_path),
            "started_at": _normalize_started_at(
                lock.get("started_at", entry.get("started_at", 0.0))
            ),
        }

    def find_conflicting_daemon(self) -> dict[str, Any] | None:
        """Return overlapping live-daemon metadata for a different root, if any."""
        for entry in self._iter_validated_lock_entries():
            other_root = _canonical_project_dir(Path(str(entry["project_dir"])))
            if _normalized_project_dir(other_root) == _normalized_project_dir(
                self._project_dir
            ):
                continue
            if _roots_overlap(self._project_dir, other_root):
                return entry

        registry_dir = self.get_registry_dir()
        if not registry_dir.exists():
            return None

        own_lock_path = self.get_lock_path()
        for entry_path in registry_dir.glob("*.json"):
            entry = self._validated_registry_entry(entry_path)
            if entry is None:
                continue
            # Skip only this runtime's own registry entry for the current root.
            # Same-root entries whose authoritative lock lives under a
            # *different* runtime dir MUST be reported so two daemons cannot
            # coexist on one project checkout across runtime dirs. The lock
            # pass above owns same-runtime same-root protection; the registry
            # pass owns cross-runtime same-root protection.
            if Path(str(entry["lock_path"])) == own_lock_path:
                continue
            other_root = _canonical_project_dir(Path(str(entry["project_dir"])))
            if _roots_overlap(self._project_dir, other_root):
                return entry
        return None

    # ------------------------------------------------------------------
    # Startup locks (prevent duplicate-daemon races across and within roots)
    # ------------------------------------------------------------------

    def _acquire_pid_lock(self, lock_path: Path) -> bool:
        """Try to atomically acquire a PID lock."""
        lock_path.parent.mkdir(parents=True, exist_ok=True)

        for attempt in range(2):
            try:
                # Windows refuses to create the file while the previous
                # holder's lock is still being deleted.
                with _wait_while_in_use(lambda: open(lock_path, "x")) as f:
                    json.dump({"pid": os.getpid()}, f)
                return True
            except FileExistsError:
                try:
                    with open(lock_path) as f:
                        holder = json.load(f)
                    holder_pid = holder.get("pid", 0)
                    if isinstance(holder_pid, int) and pid_alive(holder_pid):
                        return False
                    lock_path.unlink(missing_ok=True)
                except (FileNotFoundError, json.JSONDecodeError, OSError):
                    if attempt == 0:
                        continue
                    return False

        return False

    def _release_pid_lock(self, lock_path: Path) -> None:
        """Release a PID lock if this process owns it.

        A waiting process may be reading the lock, which makes Windows refuse the
        delete. A lock left behind blocks startups until this process exits.
        """
        try:
            holder = json.loads(_wait_while_in_use(lock_path.read_text))
            if holder.get("pid") == os.getpid():
                _wait_while_in_use(lambda: lock_path.unlink(missing_ok=True))
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        except OSError as e:
            logger.warning(
                "Could not release startup lock {}; other projects may not start "
                "until this process exits: {}",
                lock_path,
                e,
            )

    def _acquire_starter_lock(self) -> bool:
        """Try to atomically acquire the starter lock.

        Uses ``open(..., 'x')`` which maps to ``O_CREAT|O_EXCL`` — atomic on
        POSIX and Windows NTFS.  If the lock file already exists, checks whether
        the stored PID is still alive; if it is dead (stale lock), removes the
        file and retries once.

        Returns:
            True if this process acquired the lock, False if another live
            process already holds it.
        """
        return self._acquire_pid_lock(self.get_starter_lock_path())

    def _release_starter_lock(self) -> None:
        """Release the starter lock if this process holds it."""
        self._release_pid_lock(self.get_starter_lock_path())

    def _acquire_global_startup_lock(self) -> bool:
        """Try to acquire the runtime-scoped global startup lock."""
        return self._acquire_pid_lock(self.get_global_startup_lock_path())

    def _release_global_startup_lock(self) -> None:
        """Release the runtime-scoped global startup lock."""
        self._release_pid_lock(self.get_global_startup_lock_path())

    def _acquire_cross_runtime_startup_lock(self) -> bool:
        """Try to acquire the user-scoped per-root cross-runtime startup lock."""
        return self._acquire_pid_lock(self.get_cross_runtime_startup_lock_path())

    def _release_cross_runtime_startup_lock(self) -> None:
        """Release the user-scoped per-root cross-runtime startup lock."""
        self._release_pid_lock(self.get_cross_runtime_startup_lock_path())

    # ------------------------------------------------------------------
    # Liveness checks
    # ------------------------------------------------------------------

    async def _socket_connectable(self, address: str) -> bool:
        """Try to open a short-lived connection to the IPC address.

        Returns True if the server accepts connections.
        """
        from . import ipc

        return await ipc.is_connectable(address)

    def is_daemon_alive(self) -> bool:
        """Synchronous liveness check: PID alive AND address reachable (file or TCP).

        Full socket connectivity is verified asynchronously in
        ``find_or_start_daemon``.
        """
        lock = self.read_lock()
        if lock is None:
            return False
        pid = lock.get("pid")
        socket_path = lock.get("socket_path", "")
        if not isinstance(pid, int) or not pid_alive(pid):
            return False
        # On Unix verify the socket file exists; on Windows trust the PID check
        if sys.platform != "win32" and not str(socket_path).startswith("tcp:"):
            return os.path.exists(socket_path)
        return True

    def _remove_stale_lock_artifacts(self, initial_address: str) -> None:
        """Remove stale daemon metadata before attempting a fresh start."""
        self.remove_lock()
        if sys.platform != "win32" and not initial_address.startswith("tcp:"):
            try:
                os.unlink(initial_address)
            except FileNotFoundError:
                pass

    async def _reuse_live_daemon(
        self,
        initial_address: str,
        timeout: float,
    ) -> str | None:
        """Return a live daemon address from the lock, or clean up stale state."""
        lock = self.read_lock()
        if lock is None:
            return None

        pid = lock.get("pid")
        actual_address = str(lock.get("socket_path", initial_address))
        if isinstance(pid, int) and pid_alive(pid):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if await self._socket_connectable(actual_address):
                    return actual_address
                if not pid_alive(pid):
                    raise RuntimeError(
                        self.format_startup_failure(
                            prefix=(
                                "ChunkHound daemon exited before it became reachable "
                                f"(pid={pid}, address: {actual_address})"
                            )
                        )
                    )
                remaining = deadline - time.monotonic()
                await asyncio.sleep(min(_STARTUP_POLL_INTERVAL, max(remaining, 0.0)))
            raise RuntimeError(
                self.format_startup_failure(
                    prefix=(
                        f"ChunkHound daemon (pid={pid}) did not become reachable "
                        f"within {timeout}s (address: {actual_address})"
                    )
                )
            )

        self._remove_stale_lock_artifacts(initial_address)
        return None

    # ------------------------------------------------------------------
    # Daemon startup
    # ------------------------------------------------------------------

    @staticmethod
    def _build_forwarded_args(args: Any) -> list[str]:
        """Rebuild daemon-compatible argv tokens from the parsed args namespace.

        Both ``mcp`` and ``_daemon`` parsers register identical config flags
        via ``add_config_arguments()``.  By introspecting the daemon parser's
        own action list we forward every flag — including those added in future
        — without maintaining a hand-written map that can fall out of sync.

        Args:
            args: Parsed ``argparse.Namespace`` from the proxy (mcp) invocation.

        Returns:
            List of flag tokens ready to append to the daemon subprocess cmd.
        """
        import argparse as _ap

        from chunkhound.api.cli.parsers.common_arguments import build_forwarded_argv
        from chunkhound.api.cli.parsers.daemon_parser import add_daemon_subparser

        _tmp = _ap.ArgumentParser(add_help=False)
        daemon_parser = add_daemon_subparser(_tmp.add_subparsers())
        # project_dir and socket_path are daemon-specific positionals already
        # placed explicitly in the command; skip them here.
        #
        # remote_config_* flags are dropped even though the daemon parser
        # accepts them: `_daemon` is in `_SUBPROCESS_SKIP`
        # (chunkhound/core/config/remote/__init__.py) and never runs the
        # remote-config fetch, so forwarding is pointless — and forwarding
        # the auth header would expose the credential via `ps` /
        # `/proc/<pid>/cmdline`. Env vars
        # (CHUNKHOUND_REMOTE_CONFIG__AUTH_HEADER) still reach the daemon
        # via env inheritance below and are unaffected.
        return build_forwarded_argv(
            daemon_parser,
            args,
            skip_dests={
                "project_dir",
                "socket_path",
                "help",
                "remote_config_url",
                "remote_config_auth_header",
            },
        )

    def _start_daemon_subprocess(
        self,
        args: Any,
        *,
        socket_path: str | None = None,
    ) -> DaemonStartupHandle:
        """Launch the daemon as a detached subprocess.

        The new process runs ``chunkhound _daemon`` with the same configuration
        flags as the current invocation.  It is started in a new session so it
        outlives the proxy process.

        Args:
            args: Original CLI ``argparse.Namespace`` from the proxy invocation.
        """
        startup_socket_path = socket_path or self._select_startup_ipc_address()

        cmd = [
            *python_module_command("chunkhound.api.cli.main"),
            "_daemon",
            "--project-dir",
            str(self._project_dir),
            "--socket-path",
            startup_socket_path,
        ]

        # Forward all config flags by introspecting the daemon parser's own
        # action definitions.  Both `mcp` and `_daemon` register the same
        # config arguments via add_config_arguments(), so iterating the daemon
        # parser ensures every current and future flag is forwarded without
        # maintaining a hand-written flag_map.
        cmd.extend(self._build_forwarded_args(args))

        env = os.environ.copy()
        env["CHUNKHOUND_DAEMON_MODE"] = "true"
        # The MCP proxy sets CHUNKHOUND_MCP_MODE=1 in its own process (see
        # async_main in chunkhound.api.cli.main) to keep startup logs off
        # stdio. The daemon writes to a log file, not to a client —
        # inheriting that flag would silence log_if_not_mcp call sites in
        # duckdb / realtime / compaction code paths, exactly where
        # diagnostics matter.
        env.pop("CHUNKHOUND_MCP_MODE", None)

        # Route daemon stdout/stderr to a log file so startup failures are
        # diagnosable (especially on Windows where the IPC transport may fail).
        log_path = self.get_daemon_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as log_file:
            process = subprocess.Popen(
                cmd,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=log_file,
                env=env,
                cwd=str(self._project_dir),
            )
        return DaemonStartupHandle(process=process, log_path=log_path)

    async def find_or_start_daemon(self, args: Any) -> str:
        """Return the IPC address of the running daemon, starting one if needed.

        If a daemon is already starting (lock file with live PID exists but
        not yet connectable), waits for it rather than starting a second
        daemon.  This prevents duplicate-daemon races when two proxies start
        simultaneously.

        Uses an atomic starter lock to prevent two proxies from simultaneously
        spawning duplicate daemons (TOCTOU race).  The proxy that acquires the
        lock is the sole daemon starter; others skip straight to polling.

        On Windows startup prefers a runtime-scoped hashed loopback port and
        probes for a same-runtime free port under the global startup lock before
        spawning. Once the daemon publishes its lock file, discovery always
        pivots to that authoritative address.

        Args:
            args: CLI ``argparse.Namespace`` — forwarded to subprocess if daemon
                  needs to be started.

        Returns:
            The IPC address that the daemon is listening on.

        Raises:
            RuntimeError: If the daemon does not become reachable within
                          ``_STARTUP_TIMEOUT`` seconds.
        """
        initial_address = self.get_ipc_address()
        existing_address = await self._reuse_live_daemon(
            initial_address,
            _STARTUP_TIMEOUT,
        )
        if existing_address is not None:
            return existing_address

        deadline = time.monotonic() + _STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            # User-scoped per-root startup barrier: closes the concurrent
            # cross-runtime startup race where two proxies under different
            # CHUNKHOUND_DAEMON_RUNTIME_DIR values both pass
            # find_conflicting_daemon() before either publishes its registry
            # entry. Within one runtime dir, the runtime-scoped global startup
            # lock below still owns serialization and is strictly nested under
            # this user-scoped lock.
            if not self._acquire_cross_runtime_startup_lock():
                conflict = self.find_conflicting_daemon()
                if conflict is not None:
                    raise self._overlap_error(conflict)

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break

                existing_address = await self._reuse_live_daemon(
                    initial_address,
                    remaining,
                )
                if existing_address is not None:
                    return existing_address

                await asyncio.sleep(min(_STARTUP_POLL_INTERVAL, remaining))
                continue

            try:
                if not self._acquire_global_startup_lock():
                    conflict = self.find_conflicting_daemon()
                    if conflict is not None:
                        raise self._overlap_error(conflict)

                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break

                    existing_address = await self._reuse_live_daemon(
                        initial_address,
                        remaining,
                    )
                    if existing_address is not None:
                        return existing_address

                    await asyncio.sleep(min(_STARTUP_POLL_INTERVAL, remaining))
                    continue

                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break

                    existing_address = await self._reuse_live_daemon(
                        initial_address,
                        remaining,
                    )
                    if existing_address is not None:
                        return existing_address

                    conflict = self.find_conflicting_daemon()
                    if conflict is not None:
                        raise self._overlap_error(conflict)

                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break

                    # No live daemon — race to become the sole daemon starter.
                    # The global startup lock is acquired before the per-root
                    # starter lock and released after it, so no live process
                    # can hold the starter lock while we already hold the
                    # global one.
                    if not self._acquire_starter_lock():
                        raise AssertionError(
                            "starter lock unavailable while global startup lock is held"
                        )

                    try:
                        startup_address = self._select_startup_ipc_address()
                        startup = self._start_daemon_subprocess(
                            args,
                            socket_path=startup_address,
                        )
                        poll_deadline = time.monotonic() + remaining
                        while time.monotonic() < poll_deadline:
                            returncode = startup.process.poll()
                            if returncode is not None:
                                await _terminate_startup_handle(startup)
                                raise RuntimeError(
                                    self.format_startup_failure(
                                        prefix=(
                                            "ChunkHound daemon exited before it became "
                                            f"reachable (address: {startup_address}, "
                                            f"{_startup_process_state(startup.process)})"
                                        ),
                                        log_path=startup.log_path,
                                        returncode=returncode,
                                    )
                                )
                            lock = self.read_lock()
                            if lock is not None:
                                actual_address = str(
                                    lock.get("socket_path", initial_address)
                                )
                                actual_pid = lock.get("pid")
                                if isinstance(
                                    actual_pid, int
                                ) and await self._socket_connectable(actual_address):
                                    # Final checkpoint: daemon may have crashed
                                    # during the startup barrier (publish happens
                                    # before barrier in daemon/server.py).
                                    returncode = startup.process.poll()
                                    if returncode is not None:
                                        await _terminate_startup_handle(startup)
                                        raise RuntimeError(
                                            self.format_startup_failure(
                                                prefix=(
                                                    "ChunkHound daemon crashed after "
                                                    "publishing lock "
                                                    f"(address: {startup_address}, "
                                                    f"{_startup_process_state(startup.process)})"
                                                ),
                                                log_path=startup.log_path,
                                                returncode=returncode,
                                            )
                                        )
                                    # Authoritative registry publication from
                                    # the proxy. Cross-runtime discovery reads
                                    # only the user-scoped registry dir, so if
                                    # the entry is missing when we release the
                                    # user-wide startup lock a later proxy
                                    # cannot see this daemon (IPC addresses and
                                    # authoritative lock files are runtime-
                                    # scoped). The daemon's own best-effort
                                    # write in server.py is retained as an
                                    # idempotent secondary path, but the proxy
                                    # is the contract owner here: any failure
                                    # of this write must fail the startup so
                                    # the cross-runtime barrier is never
                                    # released over an unpublished daemon.
                                    try:
                                        self.write_registry_entry(
                                            actual_pid, actual_address
                                        )
                                    except Exception:
                                        await _terminate_startup_handle(startup)
                                        raise
                                    return actual_address
                            sleep_for = poll_deadline - time.monotonic()
                            await asyncio.sleep(
                                min(_STARTUP_POLL_INTERVAL, max(sleep_for, 0.0))
                            )

                        process_state = _startup_process_state(startup.process)
                        await _terminate_startup_handle(startup)
                        raise RuntimeError(
                            self.format_startup_failure(
                                prefix=(
                                    f"ChunkHound daemon did not start within "
                                    f"{_STARTUP_TIMEOUT}s (address: {startup_address}, "
                                    f"{process_state})"
                                ),
                                log_path=startup.log_path,
                            )
                        )
                    finally:
                        self._release_starter_lock()
                finally:
                    self._release_global_startup_lock()
            finally:
                self._release_cross_runtime_startup_lock()

        raise RuntimeError(
            self.format_startup_failure(
                prefix=(
                    f"ChunkHound daemon did not become reachable within "
                    f"{_STARTUP_TIMEOUT}s (address: {initial_address})"
                )
            )
        )

    # ------------------------------------------------------------------
    # Health check and stop
    # ------------------------------------------------------------------

    async def ping_daemon(self, timeout: float = 2.0) -> bool:
        """Return True if the daemon's IPC event loop responds to a ping.

        Uses the daemon's built-in ``ping`` RPC (server.py) which is pure
        asyncio with no DuckDB access — a response proves the event loop is live.
        """
        lock = self.read_lock()
        if lock is None:
            return False
        from . import ipc

        return await ipc.authenticated_ping(
            str(lock.get("socket_path", self.get_ipc_address())),
            lock.get("auth_token"),
            timeout,
        )

    def stop_daemon(self, timeout: float = 10.0) -> bool:
        """Stop the daemon recorded in the lock file.

        Returns True if the daemon is no longer running after the call.
        """
        from .process import pid_alive, process_create_time, stop_pid

        lock = self.read_lock()
        if lock is None:
            return True
        pid = lock.get("pid")
        if not isinstance(pid, int) or pid <= 0:
            self.remove_lock()
            self.remove_registry_entry()
            return True
        recorded_started_at = lock.get("process_started_at")
        if not isinstance(recorded_started_at, int | float):
            if not pid_alive(pid):
                self.remove_lock()
                self.remove_registry_entry()
                return True
            logger.warning(
                "Lock file for pid={} has no process_started_at field; "
                "refusing to stop without verifiable identity.",
                pid,
            )
            return False
        current_started_at = process_create_time(pid)
        if current_started_at is None:
            if pid_alive(pid):
                return False
            self.remove_lock()
            self.remove_registry_entry()
            return True
        if abs(float(recorded_started_at) - current_started_at) > 0.001:
            self.remove_lock()
            self.remove_registry_entry()
            return True
        stopped = stop_pid(pid, timeout=timeout)
        if stopped:
            self.remove_lock()
            self.remove_registry_entry()
        return stopped
