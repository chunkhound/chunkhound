"""Chunk caching service for chunk comparison by content and position."""

from dataclasses import dataclass

from chunkhound.core.models.chunk import Chunk
from chunkhound.utils.normalization import normalize_content


@dataclass
class ChunkDiff:
    """Represents differences between new and existing chunks for smart updates."""

    unchanged: list[Chunk]  # Chunks with matching content and position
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

    def _match_key(self, chunk: Chunk) -> tuple[str, int, int, int | None, int | None]:
        """Identify a chunk by its normalized content and its position."""
        return (
            self._normalize_code_for_comparison(chunk.code),
            chunk.start_line,
            chunk.end_line,
            chunk.start_byte,
            chunk.end_byte,
        )

    def diff_chunks(
        self, new_chunks: list[Chunk], existing_chunks: list[Chunk]
    ) -> ChunkDiff:
        """Compare chunks by normalized content and position to identify changes.

        A chunk whose text is the same but whose position shifted is deleted and
        added again, as the Rust pipeline does. Each stored chunk matches at most
        one new chunk, so repeated identical chunks are neither lost nor doubled.

        Args:
            new_chunks: Newly parsed chunks from file
            existing_chunks: Currently stored chunks from database

        Returns:
            ChunkDiff object categorizing chunk changes. ``added`` keeps the
            order of ``new_chunks``, which process_file relies on when it pairs
            inserted ids with parsed chunks for embedding.
        """
        unmatched: dict[tuple[str, int, int, int | None, int | None], list[Chunk]] = {}
        for chunk in existing_chunks:
            unmatched.setdefault(self._match_key(chunk), []).append(chunk)

        unchanged_chunks = []
        added_chunks = []
        for chunk in new_chunks:
            matches = unmatched.get(self._match_key(chunk))
            if matches:
                unchanged_chunks.append(matches.pop())
            else:
                added_chunks.append(chunk)

        return ChunkDiff(
            unchanged=unchanged_chunks,
            modified=[],  # Still using add/delete approach for simplicity
            added=added_chunks,
            deleted=[chunk for chunks in unmatched.values() for chunk in chunks],
        )
