"""A leftover LanceDB index must fail loudly, not silently re-index."""

from pathlib import Path

import pytest

from chunkhound.core.config.database_config import DatabaseConfig
from chunkhound.core.exceptions.core import UnsupportedDatabaseError


def test_project_with_leftover_lancedb_directory_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "lancedb.lancedb").mkdir()
    config = DatabaseConfig(path=tmp_path, provider="duckdb")
    with pytest.raises(UnsupportedDatabaseError) as excinfo:
        config.get_db_path()
    assert "Unsupported database provider 'lancedb'" in str(excinfo.value)
    assert "lancedb.lancedb" in str(excinfo.value)


def test_explicit_lancedb_path_is_rejected(tmp_path: Path) -> None:
    config = DatabaseConfig(path=tmp_path / "old.lancedb", provider="duckdb")
    with pytest.raises(UnsupportedDatabaseError) as excinfo:
        config.get_db_path()
    assert "old.lancedb" in str(excinfo.value)
    assert not (tmp_path / "old.lancedb").exists()


def test_clean_project_still_resolves(tmp_path: Path) -> None:
    config = DatabaseConfig(path=tmp_path, provider="duckdb")
    assert config.get_db_path() == tmp_path / "chunks.db"


def test_nested_layout_with_leftover_index_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "db").mkdir()
    (tmp_path / "db" / "lancedb.lancedb").mkdir()
    config = DatabaseConfig(path=tmp_path / "db", provider="duckdb")
    with pytest.raises(UnsupportedDatabaseError):
        config.get_db_path()


def test_parent_layout_with_nested_leftover_index_is_rejected(tmp_path: Path) -> None:
    """``--db <root>`` resolves to ``<root>/chunks.db``, so the leftover lives
    one level down at ``<root>/db/lancedb.lancedb`` and must still be caught."""
    root = tmp_path / ".chunkhound"
    (root / "db" / "lancedb.lancedb").mkdir(parents=True)

    config = DatabaseConfig(path=root, provider="duckdb")

    with pytest.raises(UnsupportedDatabaseError) as excinfo:
        config.get_db_path()
    assert "lancedb.lancedb" in str(excinfo.value)


def test_unrelated_lancedb_directory_is_ignored(tmp_path: Path) -> None:
    """Only the exact legacy 'lancedb.lancedb' layout is rejected."""
    (tmp_path / "vectors.lancedb").mkdir()
    config = DatabaseConfig(path=tmp_path, provider="duckdb")
    assert config.get_db_path() == tmp_path / "chunks.db"


def test_stale_lancedb_dir_beside_live_chunks_db_is_not_fatal(tmp_path: Path) -> None:
    """A leftover LanceDB dir next to a usable DuckDB index must not block it."""
    db_dir = tmp_path / ".chunkhound" / "db"
    db_dir.mkdir(parents=True)
    (db_dir / "chunks.db").write_bytes(b"")
    (db_dir / "lancedb.lancedb").mkdir()

    config = DatabaseConfig(path=db_dir, provider="duckdb")

    assert config.get_db_path() == db_dir / "chunks.db"


def test_lancedb_segment_in_nested_db_path_is_rejected(tmp_path: Path) -> None:
    """--db ./lancedb.lancedb/chunks.db is a leftover index even without a sibling."""
    lancedb_dir = tmp_path / "lancedb.lancedb"
    lancedb_dir.mkdir()
    config = DatabaseConfig(
        path=lancedb_dir / "chunks.db", provider="duckdb"
    )

    with pytest.raises(UnsupportedDatabaseError):
        config.get_db_path()


@pytest.mark.asyncio
async def test_only_index_opening_commands_run_the_leftover_guard(
    tmp_path: Path,
) -> None:
    """Commands that never open the project index must not be blocked by a
    leftover LanceDB directory (fetchurl, ``autodoc --assets-only``)."""
    from types import SimpleNamespace

    from chunkhound.api.cli.utils.config_factory import create_validated_config

    db_dir = tmp_path / ".chunkhound" / "db"
    db_dir.mkdir(parents=True)
    (db_dir / "lancedb.lancedb").mkdir()

    def _args() -> SimpleNamespace:
        return SimpleNamespace(
            path=tmp_path,
            no_embeddings=False,
            assets_only=True,
            verbose=False,
        )

    for command in ("fetchurl", "autodoc"):
        _, errors = await create_validated_config(_args(), command)
        assert not any("lancedb" in error.lower() for error in errors), (
            command,
            errors,
        )

    _, search_errors = await create_validated_config(_args(), "search")
    assert any("lancedb" in error.lower() for error in search_errors)
