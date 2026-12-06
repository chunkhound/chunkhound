"""Chunk caching service for content-based chunk comparison and caching."""

from dataclasses import dataclass, field

from chunkhound.core.models.chunk import Chunk
from chunkhound.utils.normalization import normalize_content


@dataclass
class ChunkDiff:
    """Represents differences between new and existing chunks for smart updates."""

    unchanged: list[Chunk]  # Same content at the same line range
    modified: list[Chunk]  # Chunks with different content
    added: list[Chunk]  # New chunks not in existing set
    deleted: list[Chunk]  # Existing chunks not in new set
    # Same content at a different line range: (stored chunk, new chunk). Only the
    # position changes, so the stored row and its embedding can be kept.
    moved: list[tuple[Chunk, Chunk]] = field(default_factory=list)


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

    def diff_chunks(
        self, new_chunks: list[Chunk], existing_chunks: list[Chunk]
    ) -> ChunkDiff:
        """Compare chunks by normalized content to identify changes.

        Chunks with the same content are paired up. A pair with the same line
        range is unchanged; a pair whose range differs is reported as moved, so
        the caller can update the stored position without re-embedding. Copies
        left over on either side are deleted or added.

        Args:
            new_chunks: Newly parsed chunks from file
            existing_chunks: Currently stored chunks from database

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

        diff = ChunkDiff(unchanged=[], modified=[], added=[], deleted=[])
        for content in existing_by_content.keys() | new_by_content.keys():
            old = existing_by_content.get(content, [])
            new = new_by_content.get(content, [])

            # Same content and same range: nothing to write.
            new_ranges = [(c.start_line, c.end_line) for c in new]
            still_old = []
            for chunk in old:
                rng = (chunk.start_line, chunk.end_line)
                if rng in new_ranges:
                    del new[new_ranges.index(rng)]
                    new_ranges.remove(rng)
                    diff.unchanged.append(chunk)
                else:
                    still_old.append(chunk)

            # Same content, different range: pair up in file order.
            still_old.sort(key=lambda c: c.start_line)
            new.sort(key=lambda c: c.start_line)
            pairs = min(len(still_old), len(new))
            diff.moved.extend(zip(still_old[:pairs], new[:pairs]))
            diff.deleted.extend(still_old[pairs:])
            diff.added.extend(new[pairs:])

        return diff
