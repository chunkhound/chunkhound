"""ChunkHound daemon server — single DuckDB owner, multi-client IPC server.

Extends MCPServerBase for service lifecycle and adds a JSON-RPC 2.0 IPC
server that serves multiple MCP proxy clients concurrently.

IPC handshake (length-prefixed frames):
  Client → {"type":"register","pid":<proxy_pid>}
  Daemon → {"type":"registered","client_id":"<uuid>"}
  [subsequent frames: raw MCP JSON-RPC 2.0 messages]
"""

from __future__ import annotations

import asyncio
import os
import secrets
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from chunkhound.core.config.config import Config
from chunkhound.mcp_server.base import MCPServerBase
from chunkhound.utils import stdio_lines

from . import ipc
from .client_manager import ClientManager
from .discovery import DaemonDiscovery
from .process import pid_alive

_DEFAULT_SHUTDOWN_DELAY = 0.0
# How often a serving daemon checks its lock file and registry entry.
# The lock is the only way a proxy finds the daemon (it carries the
# auth token); without it every new proxy starts a second daemon.
_PUBLICATION_CHECK_INTERVAL = 5.0


class ChunkHoundDaemon(MCPServerBase):
    """Daemon that owns the sole DuckDB connection and serves multiple clients.

    MCP protocol handling is delegated to MCPServerBase.serve_connection()
    (one call per client connection) over this module's length-prefixed IPC
    frames; this module itself never imports the mcp SDK directly. The IPC
    registration handshake (register/registered) stays hand-rolled since it
    is proxy-to-daemon authentication, not MCP protocol.
    """

    def __init__(
        self,
        config: Config,
        args: Any,
        socket_path: str,
        project_dir: Path,
    ) -> None:
        super().__init__(config, args=args)
        self._socket_path = socket_path
        self._project_dir = project_dir
        self._discovery = DaemonDiscovery(project_dir)
        self._shutdown_event = asyncio.Event()
        self._initialization_complete = asyncio.Event()
        self._pid_poll_task: asyncio.Task | None = None
        self._publication_task: asyncio.Task[None] | None = None
        self._publication_warnings: dict[str, str] = {}
        self._delayed_shutdown_task: asyncio.Task[None] | None = None
        self._client_manager = ClientManager(on_empty=self._on_all_clients_gone)
        # True only after we successfully bound the socket and published our lock.
        self._lock_written = False
        self._auth_token: str | None = None  # Set before accepting connections
        delay_str = os.environ.get(
            "CHUNKHOUND_DAEMON_SHUTDOWN_DELAY", str(_DEFAULT_SHUTDOWN_DELAY)
        )
        try:
            self._shutdown_delay = float(delay_str)
        except ValueError:
            self._shutdown_delay = _DEFAULT_SHUTDOWN_DELAY

    # ------------------------------------------------------------------
    # MCPServerBase abstract requirements
    # ------------------------------------------------------------------

    def _register_tools(self) -> None:
        """Build the shared SDK Server so serve_connection() has a handler.

        Every client connection is served through the inherited
        serve_connection(), so self.server must be built here exactly like
        stdio/http.
        """
        self._register_common_tool_handlers()

    def _realtime_startup_mode(self) -> str:
        """Report daemon-mode startup timing for the public status surface."""
        return "daemon"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Start the IPC server and run until all clients disconnect."""
        try:
            # Register SIGTERM / SIGINT handlers so the daemon shuts down
            # gracefully (runs _graceful_shutdown) instead of being killed hard.
            import signal as _signal

            def _on_signal() -> None:
                self.debug_log("Signal received — initiating graceful shutdown")
                self._shutdown_event.set()

            loop = asyncio.get_running_loop()
            try:
                loop.add_signal_handler(_signal.SIGTERM, _on_signal)
                loop.add_signal_handler(_signal.SIGINT, _on_signal)
            except (NotImplementedError, RuntimeError):
                # Signal handlers not supported on this platform/loop
                pass

            # Initialise services (DB, embeddings, realtime indexing)
            await self.initialize()

            # --- DAEMON PUBLISH FIRST (before sidecar startup barrier) ---
            self._start_startup_phase("daemon_publish")
            try:
                # Generate auth token BEFORE accepting connections so every client
                # sees a non-None token in _handle_client from the very first frame.
                auth_token = secrets.token_hex(32)
                self._auth_token = auth_token

                # Ensure the runtime-scoped Unix socket directory exists before bind.
                if sys.platform != "win32" and not self._socket_path.startswith("tcp:"):
                    Path(self._socket_path).parent.mkdir(parents=True, exist_ok=True)

                # Start the IPC server using the authoritative transport address.
                server, actual_address = await ipc.create_server(
                    self._socket_path, self._handle_client
                )
                self._socket_path = actual_address

                # Write lock file so proxies can discover us.
                self._discovery.write_lock(
                    os.getpid(), self._socket_path, auth_token=auth_token
                )

                # Signal initialization complete BEFORE post-write validation and
                # registry entry, so tool calls never wait for the event after
                # the daemon becomes discoverable via the lock file.
                self._initialization_complete.set()

                # Post-write validation: verify our PID is the one recorded; if
                # not, another daemon won the startup race.
                written_lock = self._discovery.read_lock()
                if written_lock is None or written_lock.get("pid") != os.getpid():
                    message = (
                        "Daemon publish failed: another daemon won the startup race"
                    )
                    self.debug_log(
                        "Lock file PID mismatch after write — another daemon won "
                        "the race; shutting down"
                    )
                    self._set_startup_failure(
                        message,
                        phase_name="daemon_publish",
                    )
                    self._resolve_startup_publish_complete()
                    self._shutdown_event.set()
                    return

                self._lock_written = True
                self._mark_startup_exposure_ready()
                try:
                    # The socket may already be connectable by the time we publish
                    # this entry. That is acceptable because the registry is only
                    # an index: overlapping startups still re-check overlap state
                    # under the global startup lock before launching a new daemon.
                    self._discovery.write_registry_entry(os.getpid(), self._socket_path)
                except Exception as e:
                    self.debug_log(f"Registry publish failed (non-fatal): {e}")
                self.debug_log(
                    "Lock file written "
                    f"(pid={os.getpid()}, address={self._socket_path})"
                )
                self._complete_startup_phase("daemon_publish")
                self._resolve_startup_publish_complete()
            except Exception as error:
                self._set_startup_failure(
                    f"Daemon publish failed: {error}",
                    phase_name="daemon_publish",
                )
                self._resolve_startup_publish_complete()
                self._shutdown_event.set()
                return

            # --- THEN deferred startup barrier (sidecar readiness) ---
            # _initialization_complete was already set right after write_lock(),
            # before any client could discover this daemon.
            await self.await_startup_barrier()
            self._complete_startup()

            # Start PID poll background task
            self._pid_poll_task = asyncio.create_task(self._client_manager.poll_pids())
            self._publication_task = asyncio.create_task(self._watch_publication())

            self.debug_log(f"Listening on {self._socket_path}")

            async with server:
                await self._shutdown_event.wait()

            self.debug_log("Shutdown event received, tearing down")

        except Exception as e:
            self.debug_log(f"Daemon run() error: {e}")
            import traceback

            traceback.print_exc(file=sys.stderr)
            raise
        finally:
            await self._graceful_shutdown()

    def _on_all_clients_gone(self) -> None:
        """Called by ClientManager when the last client disconnects."""
        if (
            self._delayed_shutdown_task is not None
            and not self._delayed_shutdown_task.done()
        ):
            self.debug_log("Last client disconnected — shutdown already scheduled")
            return

        self.debug_log("Last client disconnected — scheduling shutdown")
        task = asyncio.create_task(self._delayed_shutdown())
        self._delayed_shutdown_task = task
        task.add_done_callback(self._clear_delayed_shutdown_task)

    async def _watch_publication(self) -> None:
        """Repair missing or stale publication records while serving."""
        while True:
            await asyncio.sleep(_PUBLICATION_CHECK_INTERVAL)
            self._republish_if_missing()

    def _lock_owner(self) -> int | None:
        lock = self._discovery.read_publication_file(self._discovery.get_lock_path())
        owner = lock.get("pid") if lock else None
        if isinstance(owner, int) and (owner == os.getpid() or pid_alive(owner)):
            return owner
        return None

    def _registry_owner(self) -> int | None:
        entry = self._discovery.read_publication_file(
            self._discovery.get_registry_entry_path()
        )
        if entry is None:
            return None
        owner = entry.get("pid")
        if not isinstance(owner, int):
            return None
        if owner == os.getpid():
            if (
                entry.get("socket_path") == self._socket_path
                and entry.get("lock_path") == str(self._discovery.get_lock_path())
                and entry.get("project_dir") == str(self._project_dir.resolve())
            ):
                return owner
            return None
        # The registry is shared across runtimes. A different PID only owns
        # this entry if its own authoritative lock corroborates it.
        return owner if self._discovery.validate_registry_entry(entry) else None

    def _warn_publication(self, artifact: str, problem: str) -> None:
        if self._publication_warnings.get(artifact) != problem:
            self._publication_warnings[artifact] = problem
            print(f"WARNING: daemon {artifact} {problem}", file=sys.stderr)

    def _ensure_published(
        self,
        artifact: str,
        read_owner: Callable[[], int | None],
        publish: Callable[[], None],
    ) -> bool:
        operation = "read"
        try:
            owner = read_owner()
            if owner is not None and owner != os.getpid():
                self._warn_publication(
                    artifact,
                    f"names another live daemon (pid={owner}); not re-publishing",
                )
                return False
            if owner is None:
                operation = "write"
                publish()
        except Exception as error:
            # Temporary filenames change on retries. Never log publication data.
            detail = type(error).__name__
            if isinstance(error, OSError) and error.errno is not None:
                detail += f" errno={error.errno}"
            self._warn_publication(
                artifact, f"{operation} failed ({detail}); will retry"
            )
            return False

        if owner is None and artifact not in self._publication_warnings:
            self._warn_publication(artifact, "missing or invalid; re-published")
        self._publication_warnings.pop(artifact, None)
        return True

    def _republish_if_missing(self) -> None:
        pid = os.getpid()
        if self._ensure_published(
            "lock",
            self._lock_owner,
            lambda: self._discovery.write_lock(
                pid, self._socket_path, auth_token=self._auth_token
            ),
        ):
            self._ensure_published(
                "registry entry",
                self._registry_owner,
                lambda: self._discovery.write_registry_entry(pid, self._socket_path),
            )

    def _clear_delayed_shutdown_task(self, task: asyncio.Task[None]) -> None:
        if self._delayed_shutdown_task is task:
            self._delayed_shutdown_task = None

    async def _delayed_shutdown(self) -> None:
        """Optionally wait shutdown_delay seconds before triggering shutdown."""
        if self._shutdown_delay > 0:
            self.debug_log(f"Shutdown delay: waiting {self._shutdown_delay}s")
            await asyncio.sleep(self._shutdown_delay)
        # Re-check in case a new client connected during the delay
        if self._client_manager.count() == 0:
            self._shutdown_event.set()

    # ------------------------------------------------------------------
    # Client connection handling
    # ------------------------------------------------------------------

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Handle a single proxy client connection."""
        client_id: str | None = None
        try:
            # --- Registration handshake ---
            try:
                reg = await asyncio.wait_for(ipc.read_frame(reader), timeout=10.0)
            except asyncio.IncompleteReadError:
                return
            if not isinstance(reg, dict) or reg.get("type") != "register":
                return

            # Auth token check — reject unknown clients silently to avoid
            # leaking information about the expected token value.
            if self._auth_token is not None and (
                reg.get("auth_token") != self._auth_token
            ):
                return

            raw_pid = reg.get("pid", 0)
            try:
                pid: int = int(raw_pid)
            except (TypeError, ValueError):
                return  # Reject malformed registration frame
            client_id = str(uuid.uuid4())
            self._client_manager.register(client_id, pid, writer)
            self.debug_log(f"Client registered: id={client_id} pid={pid}")

            # Acknowledge
            ipc.write_frame(writer, {"type": "registered", "client_id": client_id})
            await writer.drain()

            # --- MCP protocol session: one serve_connection() per connection ---
            async def _read_frame() -> dict[str, Any] | None:
                while True:
                    try:
                        frame = await ipc.read_frame(reader)
                    except asyncio.IncompleteReadError:
                        return None
                    except Exception as e:
                        self.debug_log(f"IPC read error: {e!r}")
                        return None
                    if stdio_lines.is_object_frame(frame):
                        return cast(dict[str, Any], frame)
                    # Non-object JSON (e.g. a batch array): skip, keep serving.
                    self.debug_log(
                        f"Skipping non-object IPC frame: {type(frame).__name__}"
                    )

            async def _write_frame(frame: dict[str, Any]) -> None:
                ipc.write_frame(writer, frame)
                await writer.drain()

            await self.serve_connection(_read_frame, _write_frame)

        except TimeoutError:
            self.debug_log("Client registration timed out")
        except Exception as e:
            self.debug_log(f"Client handler error: {e}")
        finally:
            if client_id is not None:
                self._client_manager.remove(client_id)
                self.debug_log(f"Client disconnected: {client_id}")
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    @staticmethod
    async def _cancel_task(
        task: asyncio.Task[None] | None, *, await_done: bool = False
    ) -> None:
        if task is None or (task.done() and not await_done):
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _graceful_shutdown(self) -> None:
        """Stop background tasks, clean up services, remove published artifacts.

        Only the daemon that won publication may remove shared artifacts. Race
        losers must not delete the winner's lock, socket path, or registry entry.
        """
        # Stop the publication check first, so it can never re-publish the
        # lock after shutdown removes it below.
        await self._cancel_task(self._publication_task)

        # Close active client connections immediately so proxies get EOF and
        # exit rather than deadlocking until the daemon process fully exits.
        try:
            await self._client_manager.close_all()
        except Exception as e:
            self.debug_log(f"Client close error (non-fatal): {e}")

        await self._cancel_task(self._pid_poll_task)

        delayed_shutdown_task = self._delayed_shutdown_task
        if delayed_shutdown_task is not None:
            try:
                await self._cancel_task(delayed_shutdown_task, await_done=True)
            finally:
                self._clear_delayed_shutdown_task(delayed_shutdown_task)

        try:
            await asyncio.wait_for(self.cleanup(), timeout=10.0)
        except (TimeoutError, Exception) as e:
            self.debug_log(f"Cleanup error (non-fatal): {e}")

        if self._lock_written:
            try:
                if self._lock_owner() not in (None, os.getpid()):
                    return
            except Exception as e:
                self.debug_log(f"Cannot verify lock ownership: {e}")
                return

            try:
                self._discovery.remove_lock()
                self.debug_log("Removed IPC lock file")
            except Exception as e:
                self.debug_log(f"Lock removal failed (non-fatal): {e}")

            if sys.platform != "win32" and not self._socket_path.startswith("tcp:"):
                try:
                    os.unlink(self._socket_path)
                    self.debug_log("Removed IPC socket")
                except FileNotFoundError:
                    pass
            else:
                self.debug_log("Skipping socket cleanup — TCP transport")

            try:
                if self._registry_owner() in (None, os.getpid()):
                    self._discovery.remove_registry_entry()
            except Exception as e:
                self.debug_log(f"Registry cleanup failed (non-fatal): {e}")

        self.debug_log("Daemon shutdown complete")
