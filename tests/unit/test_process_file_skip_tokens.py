"""process_file must keep the four skip tokens the bulk path used."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.indexing_coordinator import IndexingCoordinator


@pytest.fixture
def coordinator(tmp_path: Path):
    provider = DuckDBProvider(tmp_path / "chunks.db", base_directory=tmp_path)
    provider.connect()
    config = Config(
        target_dir=tmp_path,
        database={"provider": "duckdb", "path": tmp_path / "chunks.db"},
        embeddings_disabled=True,
    )
    yield IndexingCoordinator(
        database_provider=provider, base_directory=tmp_path, config=config
    )
    provider.disconnect()


def test_unknown_extension_records_the_unknown_file_type_skip(
    coordinator: IndexingCoordinator, tmp_path: Path
) -> None:
    target = tmp_path / "mystery.unknownext"
    target.write_text("not code\n", encoding="utf-8")

    result = asyncio.run(coordinator.process_file(target, skip_embeddings=True))

    assert result["status"] == "skipped"
    assert result["reason"] == "Unknown file type"


def test_parse_timeout_is_recorded_as_the_timeout_skip_token(
    coordinator: IndexingCoordinator, tmp_path: Path, monkeypatch
) -> None:
    """pipeline_bridge says 'parse timed out after Ns'; the DB contract is 'timeout'."""
    target = tmp_path / "big.py"
    target.write_text("def f():\n    return 1\n", encoding="utf-8")

    from chunkhound import pipeline_bridge

    monkeypatch.setattr(
        pipeline_bridge,
        "_parse_one_file",
        lambda args: ("", [], "parse timed out after 5.0s", None),
    )

    result = asyncio.run(coordinator.process_file(target, skip_embeddings=True))

    assert result["status"] == "skipped"
    assert result["reason"] == "timeout"


def test_parse_error_is_reported_as_an_error(
    coordinator: IndexingCoordinator, tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "broken.py"
    target.write_text("def f(:\n", encoding="utf-8")

    from chunkhound import pipeline_bridge

    monkeypatch.setattr(
        pipeline_bridge, "_parse_one_file", lambda args: ("", [], "boom", None)
    )

    result = asyncio.run(coordinator.process_file(target, skip_embeddings=True))

    assert result["status"] == "error"
    assert result["error"] == "boom"
