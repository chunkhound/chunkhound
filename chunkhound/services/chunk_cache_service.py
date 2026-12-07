"""Chunk caching service for content-based chunk comparison and caching."""

from dataclasses import dataclass, field

from chunkhound.core.models.chunk import Chunk
from chunkhound.utils.normalization import normalize_content


@dataclass
class ChunkDiff:
    """Represents differences between new and existing chunks for smart updates."""

    unchanged: list[Chunk]  # Same content at the same position
    modified: list[Chunk]  # Chunks with different content
    added: list[Chunk]  # New chunks not in existing set
    deleted: list[Chunk]  # Existing chunks not in new set
    # Same content at a different position (lines, or bytes when stored):
    # (stored chunk, new chunk). The stored row and its embedding can be kept.
    moved: list[tuple[Chunk, Chunk]] = field(default_factory=list)


class ChunkCacheService:
    """Service for comparing chunks based on direct content comparison to minimize embedding regeneration."""

    def __init__(self) -> None:
        """Initialize chunk cache service."""
        pass

    @staticmethod
    def _same_bytes(stored: Chunk, new: Chunk) -> bool:
        """Whether two chunks on the same lines also have the same byte range.

        An edit that changes the length of an earlier line shifts the byte
        offsets without moving the lines. Providers that do not store byte
        offsets (LanceDB) return None, and then only the lines are compared.
        """
        if stored.start_byte is None or stored.end_byte is None:
            return True
        return (stored.start_byte, stored.end_byte) == (new.start_byte, new.end_byte)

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

        Chunks with the same content are paired up. A pair at the same position
        (line range, plus byte range when the stored chunk has one) is
        unchanged; a pair whose position differs is reported as moved, so the
        caller can update the stored position without re-embedding. Copies left
        over on either side are deleted or added.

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
            new_by_lines: dict[tuple[int, int], list[Chunk]] = {}
            for chunk in new_by_content.get(content, []):
                new_by_lines.setdefault((chunk.start_line, chunk.end_line), []).append(
                    chunk
                )

            # Same content at the same position: nothing to write.
            still_old: list[Chunk] = []
            for chunk in existing_by_content.get(content, []):
                candidates = new_by_lines.get((chunk.start_line, chunk.end_line), [])
                match = next(
                    (i for i, c in enumerate(candidates) if self._same_bytes(chunk, c)),
                    None,
                )
                if match is None:
                    still_old.append(chunk)
                else:
                    del candidates[match]
                    diff.unchanged.append(chunk)
            still_new = [c for chunks in new_by_lines.values() for c in chunks]

            # Same content at a new position. Repeated copies of one content are
            # paired in file order; pairing the "wrong" copies is harmless, since
            # they share the content and therefore the embedding.
            still_old.sort(key=lambda c: c.start_line)
            still_new.sort(key=lambda c: c.start_line)
            pairs = min(len(still_old), len(still_new))
            diff.moved.extend(zip(still_old[:pairs], still_new[:pairs]))
            diff.deleted.extend(still_old[pairs:])
            diff.added.extend(still_new[pairs:])

        return diff
