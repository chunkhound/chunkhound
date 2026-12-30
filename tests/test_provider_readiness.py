"""Contract: a database provider opens on demand, once, and can retry a failure."""

import asyncio
import threading
from collections import Counter
from pathlib import Path

import duckdb
import pytest

from chunkhound.core.config.config import Config
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.providers.database.serial_executor import (
    DatabaseCompactionInProgressError,
)
from chunkhound.registry import ProviderRegistry, configure_registry, get_registry


def _config(root: Path) -> Config:
    return Config(
        target_dir=root,
        database={"path": root / ".chunkhound", "provider": "duckdb"},
        embeddings_disabled=True,
        skip_layers={"env", "global", "local_config", "config_file", "cli"},
    )


def _count_opens(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Count DuckDB connections opened per database path."""
    opens: Counter[str] = Counter()
    real_connect = duckdb.connect

    def counting_connect(database: str = ":memory:", *args, **kwargs):
        opens[str(database)] += 1
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(duckdb, "connect", counting_connect)
    return opens


def _search_concurrently(provider: DuckDBProvider, callers: int, mode: str) -> None:
    if mode == "asyncio":

        async def search_all() -> None:
            await asyncio.gather(
                *(provider.search_regex_async("needle") for _ in range(callers))
            )

        asyncio.run(search_all())
        return
    start = threading.Barrier(callers)
    errors: list[BaseException] = []

    def search() -> None:
        start.wait()
        try:
            provider.search_regex("needle")
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=search) for _ in range(callers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


@pytest.mark.parametrize("mode", ["threads", "asyncio"])
def test_operation_on_an_unready_provider_opens_the_database_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    opens = _count_opens(monkeypatch)
    single = DuckDBProvider(tmp_path / "single.duckdb", tmp_path)
    shared = DuckDBProvider(tmp_path / "shared.duckdb", tmp_path)
    try:
        _search_concurrently(single, 1, mode)
        _search_concurrently(shared, 8, mode)

        assert shared.is_connected
        one_open = opens[str(tmp_path / "single.duckdb")]
        assert one_open > 0
        assert opens[str(tmp_path / "shared.duckdb")] == one_open
    finally:
        single.close()
        shared.close()


def test_failed_open_at_startup_leaves_the_provider_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("chunkhound.registry._registry", ProviderRegistry())
    config = _config(tmp_path)
    # A directory where the database file belongs: DuckDB cannot open it.
    db_file = config.database.get_db_path()
    db_file.mkdir()

    with pytest.raises(duckdb.Error):
        configure_registry(config)

    provider = get_registry().get_provider("database")
    db_file.rmdir()
    try:
        provider.search_regex("needle")
        assert provider.is_connected
    finally:
        provider.close()


def test_failed_open_raises_its_own_type_to_every_caller(tmp_path: Path) -> None:
    # MCP and the indexing coordinator catch these errors by type, so a caller
    # that joined someone else's open must get the same type, not a base class.
    provider = DuckDBProvider(tmp_path / "busy.duckdb", tmp_path)
    provider._executor.set_compaction_in_progress(True)
    start = threading.Barrier(8)
    errors: list[BaseException] = []

    def open_database() -> None:
        start.wait()
        try:
            provider.ensure_ready()
        except BaseException as error:
            errors.append(error)

    try:
        threads = [threading.Thread(target=open_database) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        with pytest.raises(DatabaseCompactionInProgressError):
            provider.connect()
    finally:
        provider._executor.set_compaction_in_progress(False)
        provider.close()

    assert len(errors) == 8
    assert all(type(e) is DatabaseCompactionInProgressError for e in errors)


def test_registry_closes_a_provider_it_replaced(tmp_path: Path) -> None:
    registry = ProviderRegistry()
    registry.configure(_config(tmp_path / "first"))
    first = registry.get_provider("database")

    registry.configure(_config(tmp_path / "second"))
    second = registry.get_provider("database")
    try:
        assert second is not first
        assert not first.is_connected
        assert second.is_connected
    finally:
        second.close()


def test_registry_does_not_close_a_caller_supplied_provider(tmp_path: Path) -> None:
    registry = ProviderRegistry()
    provider = DuckDBProvider(tmp_path / "caller.duckdb", tmp_path)
    registry.configure_existing(provider, _config(tmp_path))
    provider.connect()

    registry.configure(_config(tmp_path / "other"))
    try:
        assert registry.get_provider("database") is not provider
        assert provider.is_connected
        provider.search_regex("needle")
    finally:
        registry.get_provider("database").close()
        provider.close()
