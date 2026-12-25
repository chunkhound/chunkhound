from __future__ import annotations

from pathlib import Path

import pytest

from chunkhound.api.cli.utils.database import verify_database_exists
from chunkhound.core.config.config import Config
from chunkhound.core.exceptions.core import UnsupportedDatabaseError


def test_verify_database_exists_returns_transformed_duckdb_path(tmp_path: Path) -> None:
    db_dir = tmp_path / ".chunkhound" / "db"
    db_file = db_dir / "chunks.db"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    db_file.write_bytes(b"")

    cfg = Config(target_dir=tmp_path, database={"path": db_dir, "provider": "duckdb"})

    assert verify_database_exists(cfg) == db_file


def test_verify_database_exists_raises_when_missing(tmp_path: Path) -> None:
    cfg = Config(target_dir=tmp_path, database={"path": tmp_path / "missing", "provider": "duckdb"})

    with pytest.raises(FileNotFoundError):
        verify_database_exists(cfg)


def test_verify_database_exists_finds_legacy_flat_file(tmp_path: Path) -> None:
    """`--db .chunkhound` finds an older index stored as the file `.chunkhound/db`."""
    db_dir = tmp_path / ".chunkhound"
    legacy_file = db_dir / "db"
    db_dir.mkdir()
    legacy_file.write_bytes(b"")

    cfg = Config(target_dir=tmp_path, database={"path": db_dir, "provider": "duckdb"})

    assert verify_database_exists(cfg) == legacy_file


def test_verify_database_exists_prefers_chunks_db(tmp_path: Path) -> None:
    db_dir = tmp_path / ".chunkhound"
    db_dir.mkdir()
    (db_dir / "db").write_bytes(b"")
    (db_dir / "chunks.db").write_bytes(b"")

    cfg = Config(target_dir=tmp_path, database={"path": db_dir, "provider": "duckdb"})

    assert verify_database_exists(cfg) == db_dir / "chunks.db"


def test_verify_database_exists_finds_default_layout_from_parent_dir(
    tmp_path: Path,
) -> None:
    """`--db .chunkhound` finds the default index at `.chunkhound/db/chunks.db`."""
    db_dir = tmp_path / ".chunkhound"
    db_file = db_dir / "db" / "chunks.db"
    db_file.parent.mkdir(parents=True)
    db_file.write_bytes(b"")

    cfg = Config(target_dir=tmp_path, database={"path": db_dir, "provider": "duckdb"})

    assert verify_database_exists(cfg) == db_file


@pytest.mark.parametrize("with_db_dir", [False, True])
def test_get_db_path_keeps_chunks_db_for_directory_without_index(
    tmp_path: Path, with_db_dir: bool
) -> None:
    """A first index into an existing directory still targets `chunks.db`."""
    db_dir = tmp_path / ".chunkhound"
    db_dir.mkdir()
    if with_db_dir:
        (db_dir / "db").mkdir()

    cfg = Config(target_dir=tmp_path, database={"path": db_dir, "provider": "duckdb"})

    assert cfg.database.get_db_path() == db_dir / "chunks.db"


def test_verify_database_exists_rejects_leftover_lancedb_index(
    tmp_path: Path,
) -> None:
    """A leftover lancedb.lancedb directory surfaces as a clean error."""
    db_dir = tmp_path / ".chunkhound" / "db"
    db_dir.mkdir(parents=True)
    (db_dir / "lancedb.lancedb").mkdir()

    cfg = Config(target_dir=tmp_path, database={"path": db_dir, "provider": "duckdb"})

    with pytest.raises(UnsupportedDatabaseError) as excinfo:
        verify_database_exists(cfg)
    assert "lancedb.lancedb" in str(excinfo.value)
