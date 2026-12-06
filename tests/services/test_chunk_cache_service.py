"""diff_chunks must treat a chunk whose line range moved as changed."""

from chunkhound.core.models.chunk import Chunk
from chunkhound.core.types import ChunkType, Language
from chunkhound.services.chunk_cache_service import ChunkCacheService


def _chunk(start: int, end: int, code: str = "def f():\n    pass") -> Chunk:
    return Chunk(
        symbol="f",
        start_line=start,
        end_line=end,
        code=code,
        chunk_type=ChunkType.FUNCTION,
        file_id=1,
        language=Language.PYTHON,
    )


def test_shifted_chunk_is_replaced_not_kept():
    diff = ChunkCacheService().diff_chunks([_chunk(5, 6)], [_chunk(2, 3)])
    assert [(c.start_line, c.end_line) for c in diff.added] == [(5, 6)]
    assert [(c.start_line, c.end_line) for c in diff.deleted] == [(2, 3)]
    assert diff.unchanged == []


def test_same_content_and_range_stays_unchanged():
    diff = ChunkCacheService().diff_chunks([_chunk(2, 3)], [_chunk(2, 3)])
    assert len(diff.unchanged) == 1 and not diff.added and not diff.deleted
