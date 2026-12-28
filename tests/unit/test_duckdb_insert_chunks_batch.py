from pathlib import Path
from typing import Any

import duckdb
import pytest

from chunkhound.core.models import Chunk, File
from chunkhound.core.types.common import ChunkType, FilePath, Language, LineNumber
from chunkhound.providers.database.duckdb_provider import DuckDBProvider


class _ReorderingConnection:
    """A DuckDB connection that stores the rows of each bulk insert in reverse."""

    def __init__(self, conn: duckdb.DuckDBPyConnection) -> None:
        self._conn = conn

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def executemany(self, query: str, rows: list[tuple]) -> Any:
        return self._conn.executemany(query, rows[::-1])


def test_returned_ids_follow_input_order_when_rows_are_stored_out_of_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    connect = duckdb.connect
    monkeypatch.setattr(
        duckdb, "connect", lambda *a, **kw: _ReorderingConnection(connect(*a, **kw))
    )
    provider = DuckDBProvider(db_path=tmp_path / "db", base_directory=tmp_path)
    provider.connect()
    try:
        file_id = provider.insert_file(
            File(
                path=FilePath("a.yaml"),
                mtime=0.0,
                size_bytes=10,
                language=Language.YAML,
            )
        )
        chunks = [
            Chunk(
                file_id=file_id,
                chunk_type=ChunkType.KEY_VALUE,
                symbol=f"k{i}",
                code=f"x: {i}",
                start_line=LineNumber(i + 1),
                end_line=LineNumber(i + 1),
                language=Language.YAML,
            )
            for i in range(5)
        ]

        ids = provider.insert_chunks_batch(chunks)

        stored = {
            row["id"]: row["code"] for row in provider.get_chunks_by_file_id(file_id)
        }
        assert [stored[chunk_id] for chunk_id in ids] == [c.code for c in chunks]
    finally:
        provider.disconnect()
