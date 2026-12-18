"""Chunk caching service for content-based chunk comparison and caching."""

from collections import Counter
from dataclasses import dataclass

from chunkhound.core.models.chunk import Chunk
from chunkhound.utils.normalization import normalize_content


@dataclass
class ChunkDiff:
    """Represents differences between new and existing chunks for smart updates."""

    unchanged: list[Chunk]  # Same content at the same position
    modified: list[Chunk]  # Chunks with different content
    added: list[Chunk]  # New chunks not in existing set
    deleted: list[Chunk]  # Existing chunks not in new set


class ChunkCacheService:
    """Service for comparing chunks based on direct content comparison to minimize embedding regeneration."""

    def __init__(self) -> None:
        """Initialize chunk cache service."""
        pass

    def _normalize_code_for_comparison(self, code: str) -> str:
        """Normalize code content for comparison while preserving semantic meaning.

        This helps prevent unnecessary chunk regeneration due to insignificant
        whitespace differences like line endings.
        """
        return normalize_content(code)

    @staticmethod
    def _same_positions(old: list[Chunk], new: list[Chunk]) -> bool:
        """Whether two groups of chunks cover exactly the same ranges.

        Bytes are compared too, since an edit to an earlier line shifts them
        without moving lines. LanceDB does not store byte offsets (they come
        back as None), so there only the lines are compared.
        """
        use_bytes = all(
            c.start_byte is not None and c.end_byte is not None for c in old
        )

        def position(c: Chunk) -> tuple[int | None, ...]:
            lines = (c.start_line, c.end_line)
            return (*lines, c.start_byte, c.end_byte) if use_bytes else lines

        return Counter(map(position, old)) == Counter(map(position, new))

    def diff_chunks(
        self, new_chunks: list[Chunk], existing_chunks: list[Chunk]
    ) -> ChunkDiff:
        """Compare chunks by normalized content and position to identify changes.

        All chunks sharing one content are unchanged only if their positions all
        match; otherwise every stored copy is deleted and every new one added,
        as the Rust pipeline replaces a changed file's chunks. Copies are never
        split up because LanceDB gives identical content the same chunk id, so
        deleting one copy would delete the others.

        Args:
            new_chunks: Newly parsed chunks from file
            existing_chunks: Existing chunks from database

        Returns:
            ChunkDiff object categorizing chunk changes
        """
        existing_by_content: dict[str, list[Chunk]] = {}
        for chunk in existing_chunks:
            key = self._normalize_code_for_comparison(chunk.code)
            existing_by_content.setdefault(key, []).append(chunk)

        new_by_content: dict[str, list[Chunk]] = {}
        for chunk in new_chunks:
            key = self._normalize_code_for_comparison(chunk.code)
            new_by_content.setdefault(key, []).append(chunk)

        # modified stays empty: a change is a delete plus an add
        diff = ChunkDiff(unchanged=[], modified=[], added=[], deleted=[])
        for content in existing_by_content.keys() | new_by_content.keys():
            old = existing_by_content.get(content, [])
            new = new_by_content.get(content, [])
            if self._same_positions(old, new):
                diff.unchanged.extend(old)
            else:
                diff.deleted.extend(old)
                diff.added.extend(new)

        return diff
