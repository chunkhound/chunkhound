"""Reading a search page by page returns every result exactly once.

Results that rank the same are common: copied code has the same embedding, and
the parts of one long line start on the same line. Each page is its own query,
so the order between them must not change from one page to the next.
"""

import asyncio
from pathlib import Path

import pytest

from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.indexing_coordinator import IndexingCoordinator

_QUERY = [1.0, 1.0, 1.0, 1.0]


@pytest.fixture
def indexed(tmp_path: Path):
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    provider = DuckDBProvider(db_path=tmp_path / "db.duckdb", base_directory=root)
    provider.connect()
    coordinator = IndexingCoordinator(provider, root)

    # Every long line is split into many chunks that all start on that line.
    line = " ".join(f"word{i}" for i in range(3_000))
    chunks = []
    for name in ("a.txt", "b.txt"):
        path = root / "docs" / name
        path.write_text(f"{line}\n\n{line}")
        file = asyncio.run(coordinator.process_file(path, skip_embeddings=True))
        chunks += provider.get_chunks_by_file_id(file["file_id"], as_model=False)
    assert len({(c["file_id"], c["start_line"]) for c in chunks}) == 4
    assert len(chunks) > 40

    # Three different scores, each shared by a third of the chunks.
    provider.insert_embeddings_batch(
        [
            {
                "chunk_id": chunk["id"],
                "provider": "test",
                "model": "mini",
                "embedding": [1.0, float(i % 3), 0.5, 0.25],
                "dims": 4,
            }
            for i, chunk in enumerate(chunks)
        ]
    )
    try:
        yield provider, sorted(chunk["id"] for chunk in chunks)
    finally:
        provider.disconnect()


def _read_all_pages(search) -> list[int]:
    ids: list[int] = []
    offset: int | None = 0
    while offset is not None:
        results, pagination = search(page_size=7, offset=offset)
        ids += [result["chunk_id"] for result in results]
        offset = pagination["next_offset"]
    return ids


@pytest.mark.parametrize("path_filter", [None, "docs"])
def test_semantic_pages_return_equal_scores_once(indexed, path_filter) -> None:
    provider, chunk_ids = indexed

    def search(**page):
        return provider.search_semantic(
            _QUERY, provider="test", model="mini", path_filter=path_filter, **page
        )

    assert sorted(_read_all_pages(search)) == chunk_ids


def test_regex_pages_return_chunks_of_one_line_once(indexed) -> None:
    provider, chunk_ids = indexed

    def search(**page):
        return provider.search_regex("word", **page)

    assert sorted(_read_all_pages(search)) == chunk_ids
