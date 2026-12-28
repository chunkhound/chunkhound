"""Contract tests for the new-version prompt, seen from an MCP client.

Every test speaks raw JSON-RPC frames to a real server over the shared
``serve_connection`` transport. Only the client, the tool body and the browser
are fakes.
"""

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from mcp.server.connection import Connection
from mcp.server.session import ServerSession
from mcp_types import (
    CLIENT_CAPABILITIES_META_KEY,
    CLIENT_INFO_META_KEY,
    PROTOCOL_VERSION_META_KEY,
    TextContent,
)

from chunkhound.daemon.server import ChunkHoundDaemon
from chunkhound.mcp_server import base as mcp_base
from chunkhound.mcp_server.base import MCPServerBase
from chunkhound.mcp_server.http_server import HttpMCPServer
from chunkhound.mcp_server.stdio import StdioMCPServer
from chunkhound.utils import update_check
from tests.helpers.update_check import (
    LATEST,
    PROMPT,
    read_latest,
    read_notice,
    write_latest,
)

LEGACY = "2025-11-25"
MODERN = "2026-07-28"
FORM = {"elicitation": {"form": {}}}
SEARCH = {"name": "search", "arguments": {"type": "regex", "query": "x"}}
EMPTY_FORM = {"type": "object", "properties": {}, "required": []}


class Client:
    """A fake MCP client that sends and receives raw frames."""

    def __init__(self, protocol: str, capabilities: dict[str, Any]) -> None:
        self.protocol = protocol
        self.capabilities = capabilities
        self.to_server: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.from_server: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._next_id = 0

    async def send(self, method: str, params: dict[str, Any] | None = None) -> int:
        self._next_id += 1
        params = dict(params or {})
        if self.protocol == MODERN:
            params["_meta"] = {
                PROTOCOL_VERSION_META_KEY: MODERN,
                CLIENT_INFO_META_KEY: {"name": "test", "version": "0"},
                CLIENT_CAPABILITIES_META_KEY: self.capabilities,
            }
        frame = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        await self.to_server.put({**frame, "params": params})
        return self._next_id

    async def receive(self) -> dict[str, Any]:
        return await asyncio.wait_for(self.from_server.get(), timeout=10)

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        """Send a request whose response must be the next frame."""
        request_id = await self.send(method, params)
        frame = await self.receive()
        assert frame.get("id") == request_id and "result" in frame, frame
        return frame["result"]

    async def call(self, answers: dict[str, Any] | None = None) -> Any:
        extra = {} if answers is None else {"inputResponses": answers}
        return await self.request("tools/call", {**SEARCH, **extra})

    async def call_and_get_prompt(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Call a tool on a legacy connection; return (result, server request)."""
        request_id = await self.send("tools/call", SEARCH)
        frames = [await self.receive(), await self.receive()]
        [result] = [f for f in frames if "method" not in f]
        [prompt] = [f for f in frames if "method" in f]
        assert result["id"] == request_id
        return result["result"], prompt

    async def answer(self, prompt: dict[str, Any], action: str) -> None:
        await self.to_server.put(
            {"jsonrpc": "2.0", "id": prompt["id"], "result": {"action": action}}
        )

    async def assert_silent(self) -> None:
        """No frame is pending: the next one answers this ping."""
        if self.protocol == LEGACY:
            await self.request("ping")
        else:
            await self.request("tools/list")


@asynccontextmanager
async def connect(
    server: MCPServerBase, protocol: str, capabilities: dict[str, Any]
) -> AsyncIterator[Client]:
    client = Client(protocol, capabilities)
    session = asyncio.create_task(
        server.serve_connection(client.to_server.get, client.from_server.put)
    )
    try:
        if protocol == LEGACY:
            await client.request(
                "initialize",
                {
                    "protocolVersion": LEGACY,
                    "capabilities": capabilities,
                    "clientInfo": {"name": "test", "version": "0"},
                },
            )
            await client.to_server.put(
                {"jsonrpc": "2.0", "method": "notifications/initialized"}
            )
        yield client
    finally:
        await client.to_server.put(None)
        with contextlib.suppress(TimeoutError, asyncio.CancelledError):
            await asyncio.wait_for(session, timeout=5)


async def eventually(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in time"
        await asyncio.sleep(0.01)


def make_server(kind: type[MCPServerBase] = StdioMCPServer) -> MCPServerBase:
    server = kind(config=MagicMock())
    server._initialization_complete.set()
    return server


@pytest.fixture
def tool_runs(monkeypatch) -> list[str]:
    """Names of the tools that ran."""
    runs: list[str] = []

    async def run_tool(*, tool_name: str, **_kwargs: Any) -> list[TextContent]:
        runs.append(tool_name)
        return [TextContent(type="text", text="tool output")]

    monkeypatch.setattr(mcp_base, "handle_tool_call", run_tool)
    return runs


@pytest.fixture
def opened(monkeypatch) -> list[str]:
    """Versions whose release page was opened."""
    versions: list[str] = []
    monkeypatch.setattr(update_check, "open_release_page", versions.append)
    return versions


@pytest.fixture
def release_due(released_install: Path, tool_runs, opened) -> Path:
    """Version 4.1.0 is known and was never announced; returns the cache."""
    write_latest(released_install, time.time())
    return released_install


def is_tool_output(result: dict[str, Any]) -> bool:
    return result.get("content") == [{"type": "text", "text": "tool output"}]


def accept() -> dict[str, Any]:
    return {"announce": {"action": "accept"}}


# --- Capability --------------------------------------------------------------


@pytest.mark.parametrize("elicitation", [{}, {"form": {}}, {"form": {}, "url": {}}])
async def test_form_clients_are_prompted(release_due, elicitation) -> None:
    capabilities = {"elicitation": elicitation}
    async with connect(make_server(), MODERN, capabilities) as client:
        assert (await client.call())["resultType"] == "input_required"

    (release_due / "last_notice.json").unlink()
    async with connect(make_server(), LEGACY, capabilities) as client:
        _, prompt = await client.call_and_get_prompt()
        assert prompt["method"] == "elicitation/create"


@pytest.mark.parametrize("protocol", [LEGACY, MODERN])
@pytest.mark.parametrize("capabilities", [{}, {"elicitation": {"url": {}}}])
async def test_other_clients_get_nothing(
    release_due, monkeypatch, protocol, capabilities
) -> None:
    async with connect(make_server(), protocol, capabilities) as client:
        with_release_due = await client.call()
        await client.assert_silent()
        monkeypatch.setenv("CI", "1")
        with_check_off = await client.call()
    assert with_release_due == with_check_off
    assert read_notice(release_due) is None


# --- Handshake-era connections -------------------------------------------------


@pytest.mark.parametrize("kind", [StdioMCPServer, ChunkHoundDaemon])
def test_local_servers_opt_in_and_http_does_not(kind) -> None:
    assert kind.local_notice_transport
    assert not HttpMCPServer.local_notice_transport


async def test_legacy_prompt_does_not_hold_the_tool_result(
    release_due, tool_runs
) -> None:
    async with connect(make_server(), LEGACY, FORM) as client:
        # The result arrives although the prompt is never answered.
        result, prompt = await client.call_and_get_prompt()
        assert is_tool_output(result)
        assert tool_runs == ["search"]
        assert prompt["params"]["message"] == PROMPT
        assert prompt["params"]["requestedSchema"] == EMPTY_FORM

        assert is_tool_output(await client.call())
        await client.assert_silent()


@pytest.mark.parametrize(
    ("action", "pages"), [("accept", [LATEST]), ("decline", []), ("cancel", [])]
)
async def test_legacy_answer(release_due, opened, action, pages, capfd) -> None:
    server = make_server()
    async with connect(server, LEGACY, FORM) as client:
        _, prompt = await client.call_and_get_prompt()
        await client.answer(prompt, action)
        await eventually(lambda: not server._notice_tasks)
        await eventually(lambda: opened == pages)
    notice = read_notice(release_due)
    assert notice is not None and notice["last_outcome"] == "success"
    assert capfd.readouterr().out == ""


async def test_legacy_prompt_error_is_a_failed_notice(release_due, opened) -> None:
    async with connect(make_server(), LEGACY, FORM) as client:
        result, prompt = await client.call_and_get_prompt()
        assert is_tool_output(result)
        await client.to_server.put(
            {
                "jsonrpc": "2.0",
                "id": prompt["id"],
                "error": {"code": -32603, "message": "no dialog"},
            }
        )
        await eventually(lambda: _outcome(release_due) == "failure")
    assert opened == []


async def test_disconnect_before_the_answer_is_a_failed_notice(release_due) -> None:
    async with connect(make_server(), LEGACY, FORM) as client:
        await client.call_and_get_prompt()
    await eventually(lambda: _outcome(release_due) == "failure")


async def test_shutdown_before_the_answer_is_a_failed_notice(release_due) -> None:
    server = make_server()
    async with connect(server, LEGACY, FORM) as client:
        await client.call_and_get_prompt()
        await server.cleanup()
        assert _outcome(release_due) == "failure"


def _outcome(cache_dir: Path) -> str | None:
    notice = read_notice(cache_dir)
    return None if notice is None else notice["last_outcome"]


async def test_legacy_http_sends_and_reserves_nothing(release_due) -> None:
    async with connect(make_server(HttpMCPServer), LEGACY, FORM) as client:
        assert is_tool_output(await client.call())
        await client.assert_silent()
    assert read_notice(release_due) is None


async def test_unusable_channel_sends_and_reserves_nothing(
    release_due, monkeypatch
) -> None:
    monkeypatch.setattr(Connection, "has_standalone_channel", False)
    async with connect(make_server(), LEGACY, FORM) as client:
        assert is_tool_output(await client.call())
        await client.assert_silent()
    assert read_notice(release_due) is None


def test_channel_check_reads_a_real_sdk_session() -> None:
    """Fails when an SDK upgrade moves the private attribute it needs."""
    without_channel = Connection.from_envelope(LEGACY, None, None)
    with_channel = Connection.from_envelope(LEGACY, None, None, outbound=MagicMock())
    usable = MCPServerBase._standalone_channel_usable
    assert not usable(ServerSession(MagicMock(), without_channel))
    assert usable(ServerSession(MagicMock(), with_channel))


# --- Modern connections --------------------------------------------------------


@pytest.mark.parametrize("kind", [StdioMCPServer, HttpMCPServer])
async def test_modern_prompt_comes_before_the_tool_runs(
    release_due, tool_runs, kind
) -> None:
    async with connect(make_server(kind), MODERN, FORM) as client:
        result = await client.call()
        assert result["resultType"] == "input_required"
        assert "requestState" not in result
        assert list(result["inputRequests"]) == ["announce"]
        prompt = result["inputRequests"]["announce"]
        assert prompt["method"] == "elicitation/create"
        assert prompt["params"]["message"] == PROMPT
        assert prompt["params"]["requestedSchema"] == EMPTY_FORM
        assert tool_runs == []

        assert is_tool_output(await client.call({"announce": {"action": "decline"}}))
        assert tool_runs == ["search"]
        assert is_tool_output(await client.call())


async def test_retry_never_prompts_again(release_due) -> None:
    async with connect(make_server(), MODERN, FORM) as client:
        await client.call()
        (release_due / "last_notice.json").unlink()
        assert is_tool_output(await client.call({"announce": {"action": "cancel"}}))
        assert read_notice(release_due) is None
        assert is_tool_output(await client.call({}))
        assert read_notice(release_due) is None


async def test_parallel_modern_calls_prompt_once(release_due) -> None:
    async with connect(make_server(), MODERN, FORM) as client:
        for _ in range(5):
            await client.send("tools/call", SEARCH)
        results = [(await client.receive())["result"] for _ in range(5)]
    prompts = [r for r in results if r["resultType"] == "input_required"]
    assert len(prompts) == 1
    assert len([r for r in results if is_tool_output(r)]) == 4


async def test_invalid_arguments_do_not_use_up_the_notice(release_due) -> None:
    async with connect(make_server(), MODERN, FORM) as client:
        result = await client.request(
            "tools/call", {"name": "search", "arguments": {"query": "x"}}
        )
        assert result["isError"] is True
    assert read_notice(release_due) is None


async def test_modern_accept_opens_the_page_once(release_due, opened, capfd) -> None:
    async with connect(make_server(), MODERN, FORM) as client:
        await client.call()
        assert is_tool_output(await client.call(accept()))
        await eventually(lambda: opened == [LATEST])
        assert is_tool_output(await client.call(accept()))
        await client.assert_silent()
    assert opened == [LATEST]
    assert capfd.readouterr().out == ""


@pytest.mark.parametrize(
    "answer",
    [
        {"announce": {"action": "decline"}},
        {"announce": {"action": "cancel"}},
        {"announce": {"roots": []}},
    ],
)
async def test_other_modern_answers_use_up_the_prompt(
    release_due, opened, answer
) -> None:
    server = make_server()
    async with connect(server, MODERN, FORM) as client:
        await client.call()
        assert is_tool_output(await client.call(answer))
        assert is_tool_output(await client.call(accept()))
    await server.cleanup()
    assert opened == []


async def test_accept_without_a_prompt_opens_nothing(release_due, opened) -> None:
    """The record says "announced", but by another process."""
    update_check.reserve()
    server = make_server()
    async with connect(server, MODERN, FORM) as client:
        assert is_tool_output(await client.call(accept()))
    await server.cleanup()
    assert opened == []


async def test_accept_over_http_opens_nothing(release_due, opened) -> None:
    server = make_server(HttpMCPServer)
    async with connect(server, MODERN, FORM) as client:
        await client.call()
        assert is_tool_output(await client.call(accept()))
    await server.cleanup()
    assert opened == []


@pytest.mark.parametrize(("age", "pages"), [(3500, [LATEST]), (3600, [])])
async def test_accept_is_valid_for_one_hour(release_due, opened, age, pages) -> None:
    server = make_server()
    async with connect(server, MODERN, FORM) as client:
        await client.call()
        assert server._notice_prompt is not None
        version, issued_at = server._notice_prompt
        server._notice_prompt = (version, issued_at - age)
        assert is_tool_output(await client.call(accept()))
        await eventually(lambda: not server._notice_tasks)
    assert opened == pages


@pytest.mark.parametrize("change", ["old notice", "newer release", "cleared cache"])
async def test_accept_must_match_the_records(release_due, opened, change) -> None:
    server = make_server()
    async with connect(server, MODERN, FORM) as client:
        await client.call()
        notice_path = release_due / "last_notice.json"
        if change == "old notice":
            record = json.loads(notice_path.read_text(encoding="utf-8"))
            record["last_attempted"] -= 3600
            notice_path.write_text(json.dumps(record), encoding="utf-8")
        elif change == "newer release":
            write_latest(release_due, time.time(), "4.2.0")
        else:
            notice_path.unlink()
        assert is_tool_output(await client.call(accept()))
    await server.cleanup()
    assert opened == []


async def test_newer_prompt_replaces_an_older_one(release_due, opened) -> None:
    async with connect(make_server(), MODERN, FORM) as client:
        await client.call()
        write_latest(release_due, time.time(), "4.2.0")
        assert (await client.call())["resultType"] == "input_required"
        await client.call(accept())
        await eventually(lambda: opened == ["4.2.0"])


# --- Never in the way of the server ----------------------------------------------


@pytest.mark.parametrize("protocol", [LEGACY, MODERN])
@pytest.mark.parametrize("broken", ["reserve", "due", "is_check_disabled"])
async def test_notice_errors_never_break_a_call(
    release_due, monkeypatch, protocol, broken
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(update_check, broken, fail)
    async with connect(make_server(), protocol, FORM) as client:
        assert is_tool_output(await client.call())


@pytest.mark.parametrize("off", ["config", "CI"])
@pytest.mark.parametrize("protocol", [LEGACY, MODERN])
async def test_disabled_check_does_nothing(
    release_due, fake_pypi, monkeypatch, protocol, off
) -> None:
    (release_due / "latest_release.json").write_text(
        json.dumps({"latest": LATEST, "checked_at": 0, "ok": True}), encoding="utf-8"
    )
    server = make_server()
    if off == "CI":
        monkeypatch.setenv("CI", "true")
    else:
        server.config.update_check.enabled = False
    async with connect(server, protocol, FORM) as client:
        assert is_tool_output(await client.call())
        await client.assert_silent()
    assert read_notice(release_due) is None
    assert fake_pypi.requests == 0


async def test_only_tool_calls_prompt(release_due) -> None:
    async with connect(make_server(), LEGACY, FORM) as client:
        await client.request("tools/list")
        await client.request("ping")
    async with connect(make_server(), MODERN, FORM) as client:
        await client.request("tools/list")
        discovery = await client.request("server/discover")
    assert "new version" not in json.dumps(discovery).lower()
    assert read_notice(release_due) is None


async def test_stale_record_is_refreshed_without_delaying_the_call(
    release_due, fake_pypi
) -> None:
    write_latest(release_due, 0, "4.0.0")
    fake_pypi.gate.clear()
    async with connect(make_server(), MODERN, FORM) as client:
        assert is_tool_output(await client.call())
        assert is_tool_output(await client.call())
        fake_pypi.gate.set()
        await eventually(lambda: read_latest(release_due)["latest"] == LATEST)
        assert (await client.call())["resultType"] == "input_required"
    assert fake_pypi.requests == 1


async def test_server_start_checks_pypi_once(fake_pypi, released_install) -> None:
    server = make_server()
    server.config.database = None
    for _ in range(2):
        # The missing database stops startup right after the check began.
        with pytest.raises(ValueError, match="Database configuration"):
            await server.initialize()
    await eventually(lambda: (released_install / "latest_release.json").exists())
    assert fake_pypi.requests == 1


async def test_daemon_prompts_through_its_socket(
    release_due, opened, daemon_harness
) -> None:
    """The daemon opts in, and the prompt and its answer cross the IPC socket."""
    reader, writer = await daemon_harness.connect_and_register()
    await daemon_harness.send_and_recv(
        reader,
        writer,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": LEGACY,
                "capabilities": FORM,
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
    )
    await daemon_harness.send(
        writer, {"jsonrpc": "2.0", "method": "notifications/initialized"}
    )
    await daemon_harness.send(
        writer, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": SEARCH}
    )
    frames = [await daemon_harness.recv(reader), await daemon_harness.recv(reader)]
    [prompt] = [frame for frame in frames if "method" in frame]
    assert prompt["params"]["message"] == PROMPT
    await daemon_harness.send(
        writer, {"jsonrpc": "2.0", "id": prompt["id"], "result": {"action": "accept"}}
    )
    await eventually(lambda: opened == [LATEST])
