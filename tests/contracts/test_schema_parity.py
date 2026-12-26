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


def _embedding_row_counts_and_indexes(
    db_dir: Path,
) -> tuple[dict[str, int], set[str]]:
    conn = duckdb.connect(str(db_dir / "chunks.db"))
    try:
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT table_name FROM information_schema.columns "
                "WHERE column_name = 'embedding' ORDER BY table_name"
            ).fetchall()
        ]
        rows = {
            t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables
        }
        indexes = {
            r[0]
            for r in conn.execute(
                "SELECT index_name FROM duckdb_indexes() "
                "WHERE list_contains(?, table_name)",
                [tables],
            ).fetchall()
        }
    finally:
        conn.close()
    return rows, indexes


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
    def test_embedding_table_naming_matches_schema_constants(self, tmp_path, dims):
        """Rust and Python must create and find embedding tables by the same name.

        1536 is covered on its own because its chunk_id index keeps a legacy name.
        """
        from chunkhound.providers.database.duckdb.schema_constants import (
            _embedding_chunk_id_index_name,
            _embedding_provider_model_index_name,
            _embedding_table_name,
            _embedding_unique_index_name,
        )

        db_dir = tmp_path / "db"
        files = sorted(f for f in FIXTURE_DIR.glob("*") if f.is_file())
        python_table = _embedding_table_name(dims)
        python_indexes = {
            _embedding_chunk_id_index_name(dims),
            _embedding_provider_model_index_name(dims),
            _embedding_unique_index_name(dims),
        }

        _run_rust_with_vectors(db_dir, files, dims)
        rust_rows, rust_indexes = _embedding_row_counts_and_indexes(db_dir)
        assert list(rust_rows) == [python_table], (
            f"embedding table name mismatch.\n"
            f"  Rust  : {list(rust_rows)}\n"
            f"  Python: {[python_table]}\n"
            "Update embedding_table_name in src/db/duckdb_backend/schema.rs "
            "to match schema_constants.py."
        )
        assert rust_rows[python_table] > 0, "expected the fixtures to produce vectors"
        python_found = _embedding_dims_found_by_python(db_dir)
        assert python_found == {python_table: dims}, (
            f"Python does not recognise the table Rust wrote: {python_found}.\n"
            "Check EMBEDDING_TABLE_SIMILAR_PATTERN and "
            "_embedding_dims_from_table_name in schema_constants.py."
        )
        assert python_indexes <= rust_indexes, (
            f"embedding index names mismatch.\n"
            f"  Rust  : {sorted(rust_indexes)}\n"
            f"  Python: {sorted(python_indexes)}\n"
            "Update ensure_embedding_table_dims in src/db/duckdb_backend/schema.rs "
            "to match schema_constants.py."
        )

        _run_rust_with_vectors(db_dir, [], dims)
        rust_rows, _ = _embedding_row_counts_and_indexes(db_dir)
        assert rust_rows == {python_table: 0}, (
            f"Rust removed every file but left these embedding rows: {rust_rows}.\n"
            "It did not recognise the table when it reopened the database. Check "
            "EMBEDDING_TABLE_SIMILAR_PATTERN and embedding_dims_from_table_name "
            "in src/db/duckdb_backend/schema.rs."
        )
