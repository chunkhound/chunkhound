"""Contract tests for the mcp.realtime_indexing setting.

Realtime indexing is on unless turned off. With it off, the MCP server serves
the existing index:
  (a) a config file setting starts no realtime monitoring or initial scan, and
      daemon_status reports the server ready;
  (b) the daemon starts without waiting on, or failing with, Watchman;
  (c) with an empty index, daemon_status says how to build one on every start
      instead of reporting the empty index as ready;
  (d) CHUNKHOUND_MCP__REALTIME_INDEXING sets it, and a value it does not
      recognize is rejected rather than read as false.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from chunkhound.core.config.config import Config
from chunkhound.core.config.mcp_config import MCPConfig
from chunkhound.core.types.common import Language
from chunkhound.mcp_server.base import MCPServerBase
from chunkhound.mcp_server.status import derive_daemon_status
from chunkhound.parsers.parser_factory import create_parser_for_language
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.indexing_coordinator import IndexingCoordinator
from chunkhound.services.realtime.service import RealtimeIndexingService


class _ConcreteMCPServer(MCPServerBase):
    """Minimal concrete subclass — abstract methods are no-ops for tests."""

    def _register_tools(self) -> None:
        pass

    async def run(self) -> None:
        pass


class _DaemonMCPServer(_ConcreteMCPServer):
    def _realtime_startup_mode(self) -> str:
        return "daemon"


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHUNKHOUND_MCP__REALTIME_INDEXING", raising=False)
    monkeypatch.delenv("CHUNKHOUND_DATABASE__READ_ONLY", raising=False)


def _realtime_off_config(tmp_path: Path) -> Config:
    """Load Config from a project's .chunkhound.json, as `chunkhound mcp` does."""
    (tmp_path / ".chunkhound.json").write_text(
        json.dumps({"mcp": {"realtime_indexing": False}})
    )
    return Config(
        target_dir=tmp_path,
        database={"path": tmp_path / "chunks.db"},
        indexing={"realtime_backend": "watchman"},
    )


async def _index_one_file(config: Config, tmp_path: Path) -> None:
    """Build the index the way `chunkhound index` does, for one Python file."""
    writer = DuckDBProvider(config.database.get_db_path(), base_directory=tmp_path)
    writer.connect()
    try:
        parser = create_parser_for_language(Language.PYTHON)
        coordinator = IndexingCoordinator(
            writer, tmp_path, None, {Language.PYTHON: parser}
        )
        sample = tmp_path / "sample.py"
        sample.write_text(
            "def calculate_tax(income, rate):\n    return income * rate\n"
        )
        await coordinator.process_file(sample)
    finally:
        writer.disconnect()


async def _start(
    server_cls: type[_ConcreteMCPServer], config: Config, tmp_path: Path
) -> _ConcreteMCPServer:
    with (
        patch("chunkhound.mcp_server.base.EmbeddingManager"),
        patch("chunkhound.mcp_server.base.LLMManager"),
    ):
        server = server_cls(config=config, args=SimpleNamespace(path=str(tmp_path)))
        await server.initialize()
    assert server._deferred_start_task is not None
    await server._deferred_start_task
    return server


@pytest.mark.asyncio
async def test_disabled_realtime_indexing_serves_without_monitoring_or_scan(
    tmp_path: Path,
) -> None:
    config = _realtime_off_config(tmp_path)
    await _index_one_file(config, tmp_path)

    server = await _start(_ConcreteMCPServer, config, tmp_path)
    try:
        assert server.realtime_indexing is None
        status = derive_daemon_status(server._scan_progress)
        assert status["status"] == "ready"
        assert status["query_ready"] is True
        phases = status["scan_progress"]["realtime"]["startup"]["phases"]
        assert phases["realtime_start"]["state"] == "uninitialized"
    finally:
        await server.cleanup()


@pytest.mark.asyncio
async def test_daemon_starts_without_watchman_when_realtime_disabled(
    tmp_path: Path,
) -> None:
    config = _realtime_off_config(tmp_path)
    await _index_one_file(config, tmp_path)

    watchman_down = AsyncMock(side_effect=RuntimeError("Watchman failed to start"))
    with patch.object(RealtimeIndexingService, "start", watchman_down):
        server = await _start(_DaemonMCPServer, config, tmp_path)
        try:
            await server.await_startup_barrier()

            assert derive_daemon_status(server._scan_progress)["status"] == "ready"
        finally:
            await server.cleanup()


@pytest.mark.asyncio
async def test_disabled_realtime_indexing_with_empty_index_says_how_to_build_one(
    tmp_path: Path,
) -> None:
    config = _realtime_off_config(tmp_path)

    # The first start creates the empty database; a restart must not then
    # report it as ready.
    for _ in range(2):
        server = await _start(_ConcreteMCPServer, config, tmp_path)
        try:
            status = derive_daemon_status(server._scan_progress)
            assert status["status"] == "degraded"
            assert status["query_ready"] is False
            assert "chunkhound index" in status["scan_progress"]["scan_error"]
        finally:
            await server.cleanup()


def test_realtime_indexing_defaults_to_on(tmp_path: Path) -> None:
    assert Config(target_dir=tmp_path).mcp.realtime_indexing is True


@pytest.mark.parametrize(
    ("value", "expected"),
    [("off", False), (" No ", False), ("0", False), ("on", True), ("TRUE", True)],
)
def test_realtime_indexing_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv("CHUNKHOUND_MCP__REALTIME_INDEXING", value)

    assert Config(target_dir=tmp_path).mcp.realtime_indexing is expected


@pytest.mark.parametrize("value", ["flase", "maybe"])
def test_unrecognized_realtime_indexing_env_value_is_rejected(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("CHUNKHOUND_MCP__REALTIME_INDEXING", value)

    with pytest.raises(ValueError, match="CHUNKHOUND_MCP__REALTIME_INDEXING"):
        MCPConfig.load_from_env()
