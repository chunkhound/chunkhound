"""Schema parity: Rust-created tables must match schema_constants.py.

This is the CI guard for the DDL duplication between
``duckdb_backend.rs::setup_schema`` and
``chunkhound/providers/database/duckdb/schema_constants.py``. When a column
is added or renamed in schema_constants.py, these tests fail until
duckdb_backend.rs is updated to match.

Runs the Rust pipeline against the standard fixture directory purely to
trigger schema creation, rather than instantiating the Rust DB writer
directly (that PyO3 class has been removed; the pipeline is the only
remaining production entry point into the Rust DB backend). A run with an
empty file list against a not-yet-existing DB short-circuits before ever
opening the backend (see `IndexingPipeline::run()`'s `no_db_yet` check), so
at least one real file is required to force the open()/setup_schema() path.
"""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pytest

from tests.contracts.pipeline_harness import default_rust_config, index_with_rust

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "pipeline"


def _create_schema_via_rust(db_dir: Path) -> None:
    index_with_rust(FIXTURE_DIR, db_dir, skip_embeddings=True)


def _run_rust_with_vectors(db_dir: Path, files: list[Path], dims: int) -> None:
    from chunkhound.pipeline_bridge import parse_batch_callback
    from chunkhound_native import IndexingPipeline  # type: ignore[import-untyped]

    db_dir.mkdir(parents=True, exist_ok=True)
    pipeline = IndexingPipeline(
        default_rust_config(
            db_dir,
            skip_embeddings=False,
            embedding_provider="mock-naming",
            embedding_model="mock-naming-v1",
        )
    )
    report = pipeline.run(
        files=[(str(f), f.name) for f in files],
        parse_batch_callback=parse_batch_callback,
        embed_batch_callback=lambda texts: [[1.0] * dims for _ in texts],
        progress_callback=None,
        incremental=True,
    )
    assert not report.errors, f"Unexpected errors: {report.errors}"


def _write_vectors_with_python(db_dir: Path, dims: int) -> None:
    from chunkhound.core.models import Chunk, File
    from chunkhound.core.types.common import ChunkType, Language
    from chunkhound.providers.database.duckdb_provider import DuckDBProvider

    db_dir.mkdir(parents=True, exist_ok=True)
    provider = DuckDBProvider(db_path=db_dir / "chunks.db", base_directory=db_dir)
    provider.connect()
    try:
        file_id = provider.insert_file(
            File(path="a.py", mtime=1.0, language=Language.PYTHON, size_bytes=1)
        )
        chunk_id = provider.insert_chunk(
            Chunk(
                file_id=file_id,
                chunk_type=ChunkType.FUNCTION,
                symbol="a",
                code="def a(): pass",
                start_line=1,
                end_line=1,
                language=Language.PYTHON,
            )
        )
        provider.insert_embeddings_batch(
            [
                {
                    "chunk_id": chunk_id,
                    "provider": "mock-naming",
                    "model": "mock-naming-v1",
                    "dims": dims,
                    "embedding": [1.0] * dims,
                }
            ]
        )
    finally:
        provider.disconnect()


@dataclass
class _EmbeddingSchema:
    """What a database says about its embedding tables, with no name assumed."""

    id_defaults: dict[str, str]  # table name -> default of its id column
    indexes: dict[str, str | None]  # index name -> HNSW metric, None if not HNSW


def _read_embedding_tables(db_dir: Path) -> tuple[_EmbeddingSchema, dict[str, int]]:
    """Return the embedding schema of a database and the row count of each table."""
    conn = duckdb.connect(str(db_dir / "chunks.db"))
    try:
        conn.execute("LOAD vss")
        id_defaults = dict(
            conn.execute(
                "SELECT table_name, column_default FROM information_schema.columns "
                "WHERE column_name = 'id' AND table_name IN ("
                "SELECT table_name FROM information_schema.columns "
                "WHERE column_name = 'embedding')"
            ).fetchall()
        )
        rows = {
            t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            for t in id_defaults
        }
        indexes = dict(
            conn.execute(
                "SELECT i.index_name, h.metric FROM duckdb_indexes() i "
                "LEFT JOIN pragma_hnsw_index_info() h USING (index_name) "
                "WHERE list_contains(?, i.table_name)",
                [list(id_defaults)],
            ).fetchall()
        )
    finally:
        conn.close()
    return _EmbeddingSchema(id_defaults, indexes), rows


def _embedding_dims_found_by_python(db_dir: Path) -> dict[str, int | None]:
    from chunkhound.providers.database.duckdb.schema_constants import (
        _embedding_dims_from_table_name,
        fallback_embedding_tables,
    )

    conn = duckdb.connect(str(db_dir / "chunks.db"))
    try:
        tables = fallback_embedding_tables(conn)
    finally:
        conn.close()
    return {t: _embedding_dims_from_table_name(t) for t in tables}


class TestSchemaParity:
    @pytest.mark.asyncio
    async def test_files_and_chunks_columns_match_schema_constants(self, tmp_path):
        """Rust-created tables must have the same columns (in order) as
        schema_constants.py."""
        # pylint: disable=protected-access  (accessing private module constants intentionally)
        from chunkhound.providers.database.duckdb.schema_constants import (
            _CHUNKS_COLUMN_NAMES,
            _FILES_COLUMN_NAMES,
        )

        db_dir = tmp_path / "db"
        _create_schema_via_rust(db_dir)

        conn = duckdb.connect(str(db_dir / "chunks.db"))
        try:
            rust_files_cols = [
                r[0]
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'files' ORDER BY ordinal_position"
                ).fetchall()
            ]
            rust_chunks_cols = [
                r[0]
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'chunks' ORDER BY ordinal_position"
                ).fetchall()
            ]
        finally:
            conn.close()

        assert rust_files_cols == _FILES_COLUMN_NAMES, (
            f"files columns mismatch.\n"
            f"  Rust  : {rust_files_cols}\n"
            f"  Python: {_FILES_COLUMN_NAMES}\n"
            f"Update duckdb_backend.rs::setup_schema to match schema_constants.py."
        )
        assert rust_chunks_cols == _CHUNKS_COLUMN_NAMES, (
            f"chunks columns mismatch.\n"
            f"  Rust  : {rust_chunks_cols}\n"
            f"  Python: {_CHUNKS_COLUMN_NAMES}\n"
            f"Update duckdb_backend.rs::setup_schema to match schema_constants.py."
        )

    @pytest.mark.asyncio
    async def test_column_types_match_python_schema(self, tmp_path):
        """Rust DDL column types must match what DuckDB reports for the Python
        canonical DDL.

        Catches type/constraint drift that
        test_files_and_chunks_columns_match_schema_constants cannot detect — e.g.
        changing INTEGER to BIGINT, or TEXT to VARCHAR explicitly. Uses the Python
        DDL as the authoritative reference: both sides are created via DuckDB and
        compared through information_schema, so no hardcoded type strings are
        needed and the test stays valid across DuckDB versions.
        """
        from chunkhound.providers.database.duckdb.schema_constants import (
            _CHUNKS_TABLE_COLUMNS,
            _FILES_TABLE_COLUMNS,
        )

        def _col_types(conn: duckdb.DuckDBPyConnection, table: str) -> dict[str, str]:
            return {
                r[0]: r[1]
                for r in conn.execute(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    f"WHERE table_name = '{table}' ORDER BY ordinal_position"
                ).fetchall()
            }

        # Reference: create tables using the Python canonical DDL.
        ref_conn = duckdb.connect(str(tmp_path / "python_ref.duckdb"))
        try:
            ref_conn.execute("CREATE SEQUENCE IF NOT EXISTS files_id_seq START 1")
            ref_conn.execute("CREATE SEQUENCE IF NOT EXISTS chunks_id_seq START 1")
            ref_conn.execute(f"CREATE TABLE files ({_FILES_TABLE_COLUMNS})")
            ref_conn.execute(f"CREATE TABLE chunks ({_CHUNKS_TABLE_COLUMNS})")
            py_files_types = _col_types(ref_conn, "files")
            py_chunks_types = _col_types(ref_conn, "chunks")
        finally:
            ref_conn.close()

        # Subject: create tables using the Rust DDL via the Rust pipeline's open().
        db_dir = tmp_path / "db"
        _create_schema_via_rust(db_dir)

        rust_conn = duckdb.connect(str(db_dir / "chunks.db"))
        try:
            rust_files_types = _col_types(rust_conn, "files")
            rust_chunks_types = _col_types(rust_conn, "chunks")
        finally:
            rust_conn.close()

        assert rust_files_types == py_files_types, (
            f"files column types mismatch (Rust DDL vs Python DDL).\n"
            f"  Rust  : {rust_files_types}\n"
            f"  Python: {py_files_types}\n"
            "Update duckdb_backend.rs::setup_schema to match schema_constants.py."
        )
        assert rust_chunks_types == py_chunks_types, (
            f"chunks column types mismatch (Rust DDL vs Python DDL).\n"
            f"  Rust  : {rust_chunks_types}\n"
            f"  Python: {py_chunks_types}\n"
            "Update duckdb_backend.rs::setup_schema to match schema_constants.py."
        )

    @pytest.mark.parametrize("dims", [8, 1536])
    def test_embedding_table_naming_matches_python(self, tmp_path, dims):
        """Rust and Python must create the same embedding tables and find each other's.

        Covers the table, its indexes, the HNSW metric and the id sequence. 1536 is
        covered on its own because its chunk_id index keeps a legacy name.
        """
        from chunkhound.providers.database.duckdb.schema_constants import (
            _embedding_hnsw_index_name,
            _embedding_table_name,
        )

        table = _embedding_table_name(dims)
        rust_db = tmp_path / "rust"
        python_db = tmp_path / "python"
        files = sorted(f for f in FIXTURE_DIR.glob("*") if f.is_file())
        _run_rust_with_vectors(rust_db, files, dims)
        _write_vectors_with_python(python_db, dims)

        rust_schema, rust_rows = _read_embedding_tables(rust_db)
        python_schema, python_rows = _read_embedding_tables(python_db)
        assert list(python_rows) == [table]
        assert python_rows[table] == 1
        assert python_schema.indexes[_embedding_hnsw_index_name(dims)] == "cosine"
        assert rust_schema == python_schema, (
            f"embedding table schema mismatch.\n"
            f"  Rust  : {rust_schema}\n"
            f"  Python: {python_schema}\n"
            "Update schema.rs and hnsw.rs in src/db/duckdb_backend "
            "to match schema_constants.py."
        )
        assert rust_rows[table] > 0, "expected the fixtures to produce vectors"

        # Rust to Python: Python finds the table that Rust wrote.
        python_found = _embedding_dims_found_by_python(rust_db)
        assert python_found == {table: dims}, (
            f"Python does not recognise the table Rust wrote: {python_found}.\n"
            "Check EMBEDDING_TABLE_SIMILAR_PATTERN and "
            "_embedding_dims_from_table_name in schema_constants.py."
        )

        # Python to Rust: Rust finds the table that Python wrote. It has to, to
        # remove the vectors of a file that is gone.
        _run_rust_with_vectors(python_db, [], dims)
        schema_after, rows_after = _read_embedding_tables(python_db)
        assert rows_after == {table: 0}, (
            f"Rust removed every file but left these embedding rows: {rows_after}.\n"
            "It did not recognise the table Python wrote. Check "
            "EMBEDDING_TABLE_PREFIX and the functions that use it in "
            "src/db/duckdb_backend/schema.rs."
        )
        assert schema_after == python_schema
