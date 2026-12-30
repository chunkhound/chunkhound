"""Stored chunk positions follow the file on disk after a live update (#412).

Each test edits an indexed file, runs the single-file update and compares every
stored row with a fresh index of the edited file.
"""

from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.indexing_coordinator import IndexingCoordinator
from tests.contracts.mock_embed import MOCK_DIMS, MockEmbeddingProvider


def _function(name: str) -> str:
    body = "".join(
        f"    {name}_{i} = compute_{name}(value, {i}) + other_{name}_table[{i}]\n"
        for i in range(30)
    )
    return f"def {name}(value):\n{body}    return {name}_0\n\n\n"


class _Index:
    """A DuckDB index of one source directory, updated one file at a time."""

    def __init__(self, db_path: Path, source_dir: Path) -> None:
        self.db = DuckDBProvider(db_path, base_directory=source_dir)
        self.db.connect()
        self.coordinator = IndexingCoordinator(
            self.db, source_dir, MockEmbeddingProvider()
        )

    async def update(self, path: Path) -> None:
        """Store, then embed what is missing: the two realtime indexing steps."""
        result = await self.coordinator.process_file(path, skip_embeddings=True)
        assert result["status"] == "success", result
        await self.coordinator.generate_missing_embeddings()

    async def update_inline(self, path: Path) -> None:
        """Store and embed in one default process_file call, as direct callers do."""
        result = await self.coordinator.process_file(path)
        assert result["status"] == "success", result
        assert result["embedding_error"] is None, result

    def rows(self) -> list[tuple]:
        """Every chunk with its position and vector, in file order."""
        rows = self.db.execute_query(
            f"""
            SELECT c.code, c.start_line, c.end_line, c.start_byte, c.end_byte,
                   e.embedding
            FROM chunks c LEFT JOIN embeddings_{MOCK_DIMS} e ON e.chunk_id = c.id
            ORDER BY c.start_line, c.end_line, c.code
            """,
            [],
        )
        return [
            (
                row["code"],
                row["start_line"],
                row["end_line"],
                row["start_byte"],
                row["end_byte"],
                tuple(row["embedding"] or ()),
            )
            for row in rows
        ]

    def orphan_embeddings(self) -> int:
        return self.db.execute_query(
            f"""
            SELECT COUNT(*) AS orphans FROM embeddings_{MOCK_DIMS}
            WHERE chunk_id NOT IN (SELECT id FROM chunks)
            """,
            [],
        )[0]["orphans"]


async def _update_and_compare(
    tmp_path: Path,
    before: str,
    after: str,
    name: str = "mod.py",
    update: Callable[[_Index, Path], Awaitable[None]] = _Index.update,
) -> list[tuple]:
    """Index ``before``, update to ``after`` and return the verified rows."""
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    path = source_dir / name
    live = _Index(tmp_path / "live.duckdb", source_dir)
    fresh = _Index(tmp_path / "fresh.duckdb", source_dir)
    try:
        path.write_text(before)
        await update(live, path)
        path.write_text(after)
        await update(live, path)
        await update(fresh, path)

        rows = live.rows()
        assert [row[:5] for row in rows] == [row[:5] for row in fresh.rows()]
        assert all(row[5] for row in rows), "every chunk needs a vector"
        assert rows == fresh.rows(), "a chunk got the vector of another chunk"
        assert live.orphan_embeddings() == 0
        return rows
    finally:
        live.db.disconnect()
        fresh.db.disconnect()


@pytest.mark.asyncio
async def test_lines_added_above_unchanged_code_move_its_rows(tmp_path: Path):
    before = "".join(_function(name) for name in ("alpha", "beta", "gamma"))
    after = "# added\n" * 10 + before

    rows = await _update_and_compare(tmp_path, before, after)

    disk_line = after.splitlines().index("def beta(value):") + 1
    assert disk_line in [row[1] for row in rows if "def beta(" in row[0]]


@pytest.mark.asyncio
async def test_identical_chunks_each_keep_their_own_position(tmp_path: Path):
    # The Haskell parser keeps repeated identical chunks; most others drop them.
    note = "-- repeated note\n\n"
    functions = [f"item{i} :: Int\nitem{i} = {i}\n\n" for i in range(3)]
    head = "module Items where\n\n" + functions[0] + note
    tail = functions[1] + note + functions[2] + note

    after = head + "extra :: Int\nextra = 9\n\n" + note + tail
    rows = await _update_and_compare(tmp_path, head + tail, after, "Items.hs")

    disk_lines = [
        number
        for number, line in enumerate(after.splitlines(), start=1)
        if line == note.strip()
    ]
    assert len(disk_lines) == 4
    assert [row[1] for row in rows if row[0].strip() == note.strip()] == disk_lines


@pytest.mark.asyncio
async def test_length_change_above_unchanged_code_moves_its_byte_range(tmp_path: Path):
    unchanged = _function("alpha") + _function("beta")

    await _update_and_compare(
        tmp_path, "LIMIT = 1\n\n\n" + unchanged, "LIMIT = 1000000\n\n\n" + unchanged
    )


@pytest.mark.asyncio
async def test_direct_update_embeds_every_chunk_when_only_some_moved(tmp_path: Path):
    lines = [
        f"export function sum{i}(x: number) {{ return x + {i}; }}\n" for i in range(10)
    ]
    after = "".join([*lines[:5], "\n", *lines[5:]])

    rows = await _update_and_compare(
        tmp_path, "".join(lines), after, "helpers.ts", _Index.update_inline
    )

    assert len(rows) == 10
