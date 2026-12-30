"""Universal parser that unifies all language mappings with cAST algorithm.

This module provides the UniversalParser class that brings together:
1. TreeSitterEngine - Universal tree-sitter parsing engine
2. ConceptExtractor - Universal semantic concept extraction
3. cAST Algorithm - Research-backed optimal semantic chunking
4. Language Mappings - All 21 supported language mappings

The parser applies the cAST (Code AST) algorithm which uses a split-then-merge
recursive approach to create chunks that:
- Preserve syntactic integrity by aligning with AST boundaries
- Maximize information density through greedy merging
- Maintain language invariance across all supported languages
- Ensure plug-and-play compatibility with existing systems
"""

from bisect import bisect_right
from dataclasses import replace
from pathlib import Path
from typing import Any

from loguru import logger
from tree_sitter import Tree

from chunkhound.core.models.chunk import Chunk
from chunkhound.core.types.common import (
    ByteOffset,
    ChunkType,
    FileId,
    FilePath,
    Language,
    LineNumber,
)
from chunkhound.core.utils import estimate_tokens_chunking
from chunkhound.interfaces.language_parser import ParseResult
from chunkhound.utils.chunk_deduplication import (
    deduplicate_chunks,
    get_chunk_specificity,
)
from chunkhound.utils.normalization import normalize_content

from .chunk_splitter import CASTConfig, ChunkMetrics, ChunkSplitter
from .concept_extractor import ConceptExtractor
from .mapping_adapter import MappingAdapter
from .mappings.base import BaseMapping
from .universal_engine import (
    TOP_LEVEL_STATEMENT,
    TreeSitterEngine,
    UniversalChunk,
    UniversalConcept,
)

# Concept pairs that can be safely merged across concept boundaries.
# Used in both _can_merge_chunks and _greedy_merge_pass.
_ConceptPair = tuple[UniversalConcept, UniversalConcept]
_COMPATIBLE_CONCEPT_PAIRS: frozenset[_ConceptPair] = frozenset(
    {
        (UniversalConcept.COMMENT, UniversalConcept.DEFINITION),
        (UniversalConcept.DEFINITION, UniversalConcept.COMMENT),
        (UniversalConcept.BLOCK, UniversalConcept.COMMENT),
        (UniversalConcept.COMMENT, UniversalConcept.BLOCK),
        (UniversalConcept.DEFINITION, UniversalConcept.STRUCTURE),
        (UniversalConcept.STRUCTURE, UniversalConcept.DEFINITION),
    }
)


def _is_top_level_statement(chunk: UniversalChunk) -> bool:
    return chunk.concept == UniversalConcept.BLOCK and bool(
        chunk.metadata.get(TOP_LEVEL_STATEMENT)
    )


def _carve_nested_definitions(
    chunks: list[UniversalChunk], source: str
) -> list[UniversalChunk]:
    """Cut the definitions nested in a top-level statement out of its block.

    A top-level statement such as ``describe(...)`` or an IIFE holds functions
    and classes that the DEFINITION queries already chunk on their own, so
    keeping the whole statement would index that code twice. The statement
    keeps the lines no nested definition covers, one block per contiguous run;
    a run that is only closing brackets is dropped. Chunks carry no columns, so
    a definition that starts or ends partway through a line leaves that line
    in the statement, and the statement's own text on it is not lost.
    """
    if not any(_is_top_level_statement(chunk) for chunk in chunks):
        return chunks

    definitions = [c for c in chunks if c.concept == UniversalConcept.DEFINITION]
    lines = source.splitlines()

    def fills_line(line_no: int, text: str) -> bool:
        return 0 < line_no <= len(lines) and lines[line_no - 1].strip() == text.strip()

    result: list[UniversalChunk] = []
    for chunk in chunks:
        if not _is_top_level_statement(chunk):
            result.append(chunk)
            continue

        covered: set[int] = set()
        for definition in definitions:
            if not (
                chunk.start_line <= definition.start_line
                and definition.end_line <= chunk.end_line
            ):
                continue
            def_lines = definition.content.split("\n")
            first = definition.start_line
            if not fills_line(first, def_lines[0]):
                first += 1
            last = definition.end_line
            if not fills_line(last, def_lines[-1]):
                last -= 1
            covered.update(range(first, last + 1))

        if not covered:
            result.append(chunk)
            continue

        run_start: int | None = None
        for line_no in range(chunk.start_line, chunk.end_line + 2):
            inside = line_no <= chunk.end_line and line_no not in covered
            if inside and run_start is None:
                run_start = line_no
            elif not inside and run_start is not None:
                text = normalize_content("\n".join(lines[run_start - 1 : line_no - 1]))
                if any(ch.isalnum() for ch in text):
                    result.append(
                        replace(
                            chunk,
                            content=text,
                            start_line=run_start,
                            end_line=line_no - 1,
                        )
                    )
                run_start = None

    return result


class _SourceText:
    """Source of one file, with lookups from lines to character and byte offsets."""

    def __init__(self, text: str) -> None:
        self.text = text
        # Computed once: walking the lines again per chunk made large files
        # quadratic (#561).
        self._char_starts = [0]
        self._byte_starts = [0]
        for line in text.split("\n"):
            self._char_starts.append(self._char_starts[-1] + len(line) + 1)
            self._byte_starts.append(
                self._byte_starts[-1] + len(line.encode("utf-8")) + 1
            )

    def lines_span(self, start_line: int, end_line: int) -> tuple[int, int]:
        """Character offsets of whole lines, without the last line break."""
        last = len(self._char_starts) - 2
        first = min(max(start_line - 1, 0), last)
        return (
            self._char_starts[first],
            self._char_starts[min(max(end_line, first + 1), last + 1)] - 1,
        )

    def locate(self, chunk: UniversalChunk) -> tuple[int, int] | None:
        """Character offsets of a chunk's text, or None if a mapping rewrote it."""
        text = chunk.content.strip()
        start = self.text.find(text, *self.lines_span(chunk.start_line, chunk.end_line))
        return None if start < 0 else (start, start + len(text))

    def byte_offset(self, offset: int) -> int:
        """Byte offset of a character offset in the UTF-8 file."""
        line = bisect_right(self._char_starts, offset) - 1
        before = self.text[self._char_starts[line] : offset]
        return self._byte_starts[line] + len(before.encode("utf-8"))


def _join_chunks(
    first: UniversalChunk, second: UniversalChunk, source: _SourceText
) -> tuple[str, int, int]:
    """Text, start line and end line of two chunks read as one.

    The text is the source from the start of one chunk to the end of the other.
    Joining the two texts instead repeated the lines their ranges share and
    dropped the lines between them. Text that is not in the source (a mapping
    rewrote it) is still joined.
    """
    start_line = min(first.start_line, second.start_line)
    end_line = max(first.end_line, second.end_line)
    spans = source.locate(first), source.locate(second)
    if spans[0] and spans[1]:
        start, end = min(spans[0][0], spans[1][0]), max(spans[0][1], spans[1][1])
        return source.text[start:end], start_line, end_line
    if second.content.strip() in first.content:
        return first.content, start_line, end_line
    return first.content + "\n" + second.content, start_line, end_line


class UniversalParser:
    """Universal parser that works with all supported languages using cAST algorithm.

    This parser combines:
    - TreeSitterEngine for universal AST parsing
    - ConceptExtractor for semantic extraction using language mappings
    - cAST algorithm for optimal chunk boundaries
    - Compatibility layer for existing Chunk/ParseResult interfaces
    """

    def __init__(
        self,
        engine: TreeSitterEngine | None,
        mapping: BaseMapping,
        cast_config: CASTConfig | None = None,
        detect_embedded_sql: bool = True,
    ):
        """Initialize universal parser.

        Args:
            engine: TreeSitterEngine for this language
            mapping: BaseMapping for this language (adapted if needed)
            cast_config: Configuration for cAST algorithm
            detect_embedded_sql: Whether to detect SQL in string literals
        """
        self.engine = engine
        self.base_mapping = mapping

        # Convert BaseMapping to LanguageMapping if needed
        if isinstance(mapping, BaseMapping) and not hasattr(
            mapping, "get_query_for_concept"
        ):
            # Use adapter to bridge BaseMapping to LanguageMapping protocol
            adapted_mapping = MappingAdapter(mapping)
        else:
            # Assume it already implements LanguageMapping protocol
            adapted_mapping = mapping  # type: ignore

        self.mapping = adapted_mapping
        self.extractor = ConceptExtractor(engine, adapted_mapping) if engine else None
        self.cast_config = cast_config or CASTConfig()
        self.detect_embedded_sql = detect_embedded_sql

        # Initialize embedded SQL detector if enabled
        self.sql_detector = None
        if (
            detect_embedded_sql
            and self.base_mapping
            and self.base_mapping.language is not Language.SQL
            and self.engine is not None
        ):
            from .embedded_sql_detector import EmbeddedSqlDetector

            self.sql_detector = EmbeddedSqlDetector(self.base_mapping.language)

        # Initialize chunk splitter for enforcing size limits
        self.chunk_splitter = ChunkSplitter(self.cast_config)

        # Statistics
        self._total_files_parsed = 0
        self._total_chunks_created = 0

    @property
    def language_name(self) -> str:
        """Get the language name."""
        if self.engine:
            return self.engine.language_name
        elif self.base_mapping:
            return self.base_mapping.language.value
        else:
            return "unknown"

    def parse_file(self, file_path: Path, file_id: FileId) -> list[Chunk]:
        """Parse a file and extract semantic chunks using cAST algorithm.

        Args:
            file_path: Path to the file to parse
            file_id: Database file ID for chunk association

        Returns:
            List of Chunk objects with optimal boundaries

        Raises:
            FileNotFoundError: If file doesn't exist
            UnicodeDecodeError: If file contains invalid encoding
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        # Special handling for PDF files - delegate to PDFMapping
        if file_path.suffix.lower() == ".pdf":
            content_bytes = file_path.read_bytes()
            if hasattr(self.base_mapping, "parse_pdf_content"):
                return self.base_mapping.parse_pdf_content(
                    content_bytes, file_path, file_id
                )
            # PDF files require a mapping with parse_pdf_content method
            raise RuntimeError(
                f"PDF parsing requires parse_pdf_content method, "
                f"got {type(self.base_mapping)}"
            )

        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            # Try with fallback encodings
            for encoding in ["latin-1", "cp1252", "iso-8859-1"]:
                try:
                    content = file_path.read_text(encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise UnicodeDecodeError(
                    "utf-8", b"", 0, 1, f"Could not decode file {file_path}"
                ) from e

        # Normalize content for consistent parsing and chunk comparison
        # Skip for binary/protocol files where CRLF is semantic
        if file_path.suffix.lower() not in [
            ".pdf",
            ".png",
            ".jpg",
            ".gif",
            ".zip",
            ".eml",
            ".http",
        ]:
            # Leading blank lines count as lines of the file
            content = normalize_content(content, strip_leading=False)

        return self.parse_content(content, file_path, file_id)

    def parse_content(
        self,
        content: str,
        file_path: Path | None = None,
        file_id: FileId | None = None,
    ) -> list[Chunk]:
        """Parse content string and extract semantic chunks using cAST algorithm.

        Args:
            content: Source code content to parse
            file_path: Optional file path for metadata
            file_id: Optional file ID for chunk association

        Returns:
            List of Chunk objects with optimal boundaries
        """
        if not content.strip():
            return []

        # Special handling for non-tree-sitter parsers (no tree-sitter parsing)
        if self.engine is None:
            # Check if this is PDF content by looking at language mapping
            if (
                hasattr(self.base_mapping, "language")
                and self.base_mapping.language == Language.PDF
            ):
                # Convert string content back to bytes for PDF processing
                content_bytes = (
                    content.encode("utf-8") if isinstance(content, str) else content
                )
                if hasattr(self.base_mapping, "parse_pdf_content"):
                    return self.base_mapping.parse_pdf_content(
                        content_bytes, file_path, file_id
                    )
                # PDF files require a mapping with parse_pdf_content method
                raise RuntimeError(
                    f"PDF parsing requires parse_pdf_content method, "
                    f"got {type(self.base_mapping)}"
                )

            # Special handling for Lark-based parsers (e.g., TwinCAT)
            # These provide extract_universal_chunks() to produce UniversalChunk objects
            # which then flow through the normal cAST pipeline
            if hasattr(self.base_mapping, "extract_universal_chunks"):
                universal_chunks = self.base_mapping.extract_universal_chunks(
                    content, file_path
                )
                # Pass None for ast_tree since Lark parsers don't use tree-sitter
                chunks = self._apply_cast_and_convert(
                    universal_chunks, None, content, file_path, file_id
                )
                # Update statistics
                self._total_files_parsed += 1
                self._total_chunks_created += len(chunks)
                return chunks

            return self._parse_text_content(content, file_path, file_id)

        # Allow the language mapping to sanitise content before tree-sitter
        # parsing (e.g. SCSS replaces #{...} interpolations with same-length
        # placeholders so the grammar can parse the file without errors).
        # content_bytes always comes from the *original* source so that
        # extracted chunk text is faithful to what the user wrote.
        ast_source = self.base_mapping.preprocess_for_ast(content)
        content_bytes = content.encode("utf-8")
        ast_bytes_len = len(ast_source.encode("utf-8"))
        if ast_bytes_len != len(content_bytes):
            logger.warning(
                "preprocess_for_ast changed byte length ({} → {}) for {}; "
                "falling back to original source to avoid misaligned chunks",
                len(content_bytes),
                ast_bytes_len,
                file_path,
            )
            ast_source = content
        ast_tree = self.engine.parse_to_ast(ast_source)

        # Extract universal concepts using ConceptExtractor
        if self.extractor is None:
            raise RuntimeError("extractor must not be None when engine is set")
        universal_chunks = self.extractor.extract_all_concepts(
            ast_tree.root_node, content_bytes
        )

        chunks = self._apply_cast_and_convert(
            universal_chunks, ast_tree, content, file_path, file_id
        )

        # Detect embedded SQL if enabled
        if self.sql_detector and ast_tree:
            embedded_sql_chunks = self._detect_embedded_sql(
                ast_tree, content, file_path, file_id
            )
            chunks.extend(embedded_sql_chunks)

        # Update statistics
        self._total_files_parsed += 1
        self._total_chunks_created += len(chunks)
        return chunks

    def parse_with_result(self, file_path: Path, file_id: FileId) -> ParseResult:
        """Parse a file and return detailed result information.

        Args:
            file_path: Path to the file to parse
            file_id: Database file ID for chunk association

        Returns:
            ParseResult with chunks, metadata, and diagnostics
        """
        import time

        start_time = time.time()

        try:
            chunks = self.parse_file(file_path, file_id)
            parse_time = time.time() - start_time

            # Convert chunks to dict format for ParseResult
            chunk_dicts = [chunk.to_dict() for chunk in chunks]

            return ParseResult(
                chunks=chunk_dicts,
                language=Language.from_string(self.language_name),
                total_chunks=len(chunks),
                parse_time=parse_time,
                errors=[],
                warnings=[],
                metadata={
                    "parser_type": "universal_cast",
                    "cast_config": {
                        "max_chunk_size": self.cast_config.max_chunk_size,
                        "min_chunk_size": self.cast_config.min_chunk_size,
                        "merge_threshold": self.cast_config.merge_threshold,
                    },
                    "language_mapping": self.mapping.__class__.__name__,
                    "file_size": file_path.stat().st_size if file_path.exists() else 0,
                },
            )

        except Exception as e:
            parse_time = time.time() - start_time
            return ParseResult(
                chunks=[],
                language=Language.from_string(self.language_name),
                total_chunks=0,
                parse_time=parse_time,
                errors=[str(e)],
                warnings=[],
                metadata={"parser_type": "universal_cast", "error": str(e)},
            )

    def _apply_cast_and_convert(
        self,
        universal_chunks: list[UniversalChunk],
        ast_tree: Tree | None,
        content: str,
        file_path: Path | None,
        file_id: FileId | None,
    ) -> list[Chunk]:
        """Normalize, apply cAST algorithm, and convert to Chunk format."""
        # Filter out whitespace-only chunks as safety measure
        normalized = []
        for chunk in universal_chunks:
            normalized_content = normalize_content(chunk.content)
            if normalized_content:
                normalized.append(replace(chunk, content=normalized_content))

        # Apply cAST algorithm for optimal chunking
        optimized = self._apply_cast_algorithm(normalized, ast_tree, content)

        # Convert to standard Chunk format
        return self._convert_to_chunks(optimized, content, file_path, file_id)

    def _apply_cast_algorithm(
        self,
        universal_chunks: list[UniversalChunk],
        ast_tree: Tree | None,
        content: str,
    ) -> list[UniversalChunk]:
        """Apply cAST (Code AST) algorithm for optimal semantic chunking.

        The cAST algorithm uses a split-then-merge recursive approach:
        1. Parse source code into AST (already done)
        2. Apply recursive chunking with top-down traversal
        3. Fit large AST nodes into single chunks when possible
        4. Split nodes that exceed chunk size limit recursively
        5. Greedily merge adjacent sibling nodes to maximize information density
        6. Measure chunk size by non-whitespace characters

        Args:
            universal_chunks: Initial chunks extracted from concepts
            ast_tree: Full AST tree of the source code (None for Lark parsers)
            content: Original source content

        Returns:
            List of optimized chunks following cAST principles
        """
        if not universal_chunks:
            return []

        # NEW: Deduplicate chunks with identical content before processing
        # This prevents issues where the same source code is extracted multiple
        # times as different concepts (e.g., function as DEFINITION, COMMENT, STRUCTURE)
        universal_chunks = _carve_nested_definitions(universal_chunks, content)
        universal_chunks = deduplicate_chunks(universal_chunks, self.language_name)

        # Group chunks by concept type for structured processing
        chunks_by_concept: dict[UniversalConcept, list[UniversalChunk]] = {}
        for chunk in universal_chunks:
            if chunk.concept not in chunks_by_concept:
                chunks_by_concept[chunk.concept] = []
            chunks_by_concept[chunk.concept].append(chunk)

        optimized_chunks = []
        source = _SourceText(content)

        # Process each concept type with appropriate chunking strategy
        for concept, concept_chunks in chunks_by_concept.items():
            if concept == UniversalConcept.DEFINITION:
                # Definitions (functions, classes) should remain intact when possible
                optimized_chunks.extend(self._chunk_definitions(concept_chunks))
            elif concept == UniversalConcept.BLOCK:
                # Blocks can be merged more aggressively, except top-level
                # statements: grouping them by concept alone would merge two
                # statements across the definitions between them. They are
                # kept whole here and only the greedy pass below, which sees
                # every concept in line order, merges directly adjacent ones.
                statements = [c for c in concept_chunks if _is_top_level_statement(c)]
                others = [c for c in concept_chunks if not _is_top_level_statement(c)]
                optimized_chunks.extend(self._chunk_definitions(statements))
                optimized_chunks.extend(self._chunk_blocks(others, source))
            elif concept == UniversalConcept.COMMENT:
                # Comments can be merged with nearby code
                optimized_chunks.extend(self._chunk_comments(concept_chunks, source))
            else:
                # Other concepts use default chunking
                optimized_chunks.extend(self._chunk_blocks(concept_chunks, source))

        # Final pass: merge adjacent chunks that are below threshold
        if self.cast_config.greedy_merge:
            optimized_chunks = self._greedy_merge_pass(optimized_chunks, source)

        return optimized_chunks

    def _chunk_definitions(self, chunks: list[UniversalChunk]) -> list[UniversalChunk]:
        """Apply cAST chunking to definition chunks (functions, classes, etc.).

        Definitions remain intact as complete semantic units.
        Only split if they exceed the maximum chunk size significantly.
        """
        result = []

        for chunk in chunks:
            # Always validate and split if needed (delegate to ChunkSplitter)
            split_chunks = self.chunk_splitter.validate_and_split(chunk)
            result.extend(split_chunks)

        return result

    def _chunk_blocks(
        self, chunks: list[UniversalChunk], source: _SourceText
    ) -> list[UniversalChunk]:
        """Apply cAST chunking to block chunks.

        Blocks are more flexible and can be merged aggressively with siblings.
        """
        if not chunks:
            return []

        # Sort chunks by line position
        sorted_chunks = sorted(chunks, key=lambda c: c.start_line)
        result = []
        current_group = [sorted_chunks[0]]

        for chunk in sorted_chunks[1:]:
            # Check if we can merge with current group
            if self._can_merge_chunks(current_group, chunk):
                current_group.append(chunk)
            else:
                # Finalize current group and start new one
                merged = self._merge_chunk_group(current_group, source)
                result.extend(merged)
                current_group = [chunk]

        # Don't forget the last group
        if current_group:
            merged = self._merge_chunk_group(current_group, source)
            result.extend(merged)

        # Final validation: ensure all chunks meet size constraints
        validated_result = []
        for chunk in result:
            validated_result.extend(self.chunk_splitter.validate_and_split(chunk))

        return validated_result

    def _chunk_comments(
        self, chunks: list[UniversalChunk], source: _SourceText
    ) -> list[UniversalChunk]:
        """Apply cAST chunking to comment chunks.

        Comments are merged conservatively - only consecutive comments (gap <= 1)
        are merged together. This prevents merging comments that have code between
        them, preserving standalone comments while allowing multi-line comment blocks.
        """
        if not chunks:
            return []

        # Sort comments by line position
        sorted_chunks = sorted(chunks, key=lambda c: c.start_line)
        result = []
        current_group = [sorted_chunks[0]]

        for chunk in sorted_chunks[1:]:
            # Only merge if comments are consecutive or adjacent (gap <= 1)
            last_chunk = current_group[-1]
            line_gap = chunk.start_line - last_chunk.end_line

            if line_gap <= 1:
                # Comments are consecutive - can merge
                current_group.append(chunk)
            else:
                # Gap is too large - finalize current group and start new one
                merged = self._merge_chunk_group(current_group, source)
                result.extend(merged)
                current_group = [chunk]

        # Don't forget the last group
        if current_group:
            merged = self._merge_chunk_group(current_group, source)
            result.extend(merged)

        # Final validation: ensure all chunks meet size constraints
        validated_result = []
        for chunk in result:
            validated_result.extend(self.chunk_splitter.validate_and_split(chunk))

        return validated_result

    def _can_merge_chunks(
        self,
        current_group: list[UniversalChunk],
        candidate: UniversalChunk,
    ) -> bool:
        """Check if a chunk can be merged with the current group.

        This implements the merge logic of the cAST algorithm.
        """
        if not current_group:
            return True

        # Calculate combined size
        total_content = (
            "\n".join(chunk.content for chunk in current_group)
            + "\n"
            + candidate.content
        )
        metrics = ChunkMetrics.from_content(total_content)

        # Check BOTH character and token constraints
        estimated_tokens = estimate_tokens_chunking(total_content)
        safe_token_limit = self.cast_config.safe_token_limit

        if (
            metrics.non_whitespace_chars
            > self.cast_config.max_chunk_size * self.cast_config.merge_threshold
            or estimated_tokens > safe_token_limit * self.cast_config.merge_threshold
        ):
            return False

        # Check line proximity (chunks should be close to each other)
        last_chunk = current_group[-1]
        line_gap = candidate.start_line - last_chunk.end_line

        if line_gap > 5:  # Allow small gaps for related code
            return False

        # Check concept compatibility
        if last_chunk.concept != candidate.concept:
            # Only merge compatible concepts
            if (last_chunk.concept, candidate.concept) not in _COMPATIBLE_CONCEPT_PAIRS:
                return False

        return True

    def _merge_chunk_group(
        self, group: list[UniversalChunk], source: _SourceText
    ) -> list[UniversalChunk]:
        """Merge a group of chunks into optimized chunks.

        This implements the "merge" part of the split-then-merge algorithm.
        """
        if len(group) <= 1:
            return group

        # Sort by line position
        sorted_group = sorted(group, key=lambda c: c.start_line)

        combined = sorted_group[0]
        for chunk in sorted_group[1:]:
            text, start_line, end_line = _join_chunks(combined, chunk, source)
            combined = replace(
                combined, content=text, start_line=start_line, end_line=end_line
            )
        combined_content = combined.content

        metrics = ChunkMetrics.from_content(combined_content)
        estimated_tokens = estimate_tokens_chunking(combined_content)

        # If combined chunk is too large, return original chunks
        if (
            metrics.non_whitespace_chars > self.cast_config.max_chunk_size
            or estimated_tokens > self.cast_config.safe_token_limit
        ):
            return group

        # Create merged chunk
        first_chunk = sorted_group[0]

        # Combine names
        unique_names = list(dict.fromkeys(chunk.name for chunk in sorted_group))
        merged_name = (
            "_".join(unique_names) if len(unique_names) > 1 else unique_names[0]
        )

        # Combine metadata
        merged_metadata = first_chunk.metadata.copy()
        merged_metadata["merged_from"] = [chunk.name for chunk in sorted_group]
        merged_metadata["chunk_count"] = len(sorted_group)

        merged_chunk = UniversalChunk(
            concept=first_chunk.concept,  # Use primary concept
            name=merged_name,
            content=combined_content,
            start_line=combined.start_line,
            end_line=combined.end_line,
            metadata=merged_metadata,
            language_node_type=first_chunk.language_node_type,
        )

        return [merged_chunk]

    def _greedy_merge_pass(
        self, chunks: list[UniversalChunk], source: _SourceText
    ) -> list[UniversalChunk]:
        """Final greedy merge pass to maximize information density.

        This is the final optimization step of the cAST algorithm.
        """
        if len(chunks) <= 1:
            return chunks

        # Sort chunks by line position
        sorted_chunks = sorted(chunks, key=lambda c: c.start_line)
        result = []
        current_chunk = sorted_chunks[0]

        for next_chunk in sorted_chunks[1:]:
            # Check concept compatibility before merging
            # Only merge chunks with compatible concept types to preserve
            # semantic boundaries
            if current_chunk.concept != next_chunk.concept:
                # If concepts are not compatible, don't merge
                pair = (current_chunk.concept, next_chunk.concept)
                if pair not in _COMPATIBLE_CONCEPT_PAIRS:
                    result.append(current_chunk)
                    current_chunk = next_chunk
                    continue

            # Don't merge if next_chunk is nested inside current_chunk
            # True nesting means the entire range of next_chunk is within current_chunk
            # (e.g., methods inside classes, inner classes, functions in namespaces)
            # Adjacent chunks (where end_line == start_line) should still be mergeable
            is_nested = (
                next_chunk.start_line > current_chunk.start_line  # Strict inequality
                and next_chunk.end_line <= current_chunk.end_line
            )
            if is_nested:
                result.append(current_chunk)
                current_chunk = next_chunk
                continue

            # Don't merge if either chunk explicitly prevents merging.
            # This respects language-specific metadata that marks chunks as
            # semantically independent (e.g., HCL attributes and blocks).
            prevent_key = "prevent_merge_across_concepts"
            current_prevents_merge = current_chunk.metadata.get(prevent_key, False)
            next_prevents_merge = next_chunk.metadata.get(prevent_key, False)
            if current_prevents_merge or next_prevents_merge:
                result.append(current_chunk)
                current_chunk = next_chunk
                continue

            combined_content, start_line, end_line = _join_chunks(
                current_chunk, next_chunk, source
            )

            # Lines in both chunks count twice, so that two chunks that only fit
            # because they overlap keep their own names.
            sized_content = combined_content
            if next_chunk.content.strip() not in current_chunk.content:
                sized_content = max(
                    combined_content,
                    current_chunk.content + "\n" + next_chunk.content,
                    key=len,
                )
            metrics = ChunkMetrics.from_content(sized_content)
            estimated_tokens = estimate_tokens_chunking(sized_content)

            # Check for semantic incompatibility within same concept type.
            # E.g., Makefile variables and rules are both DEFINITION but differ.
            semantic_mismatch = False
            if (
                current_chunk.concept
                == next_chunk.concept
                == UniversalConcept.DEFINITION
            ):
                # Check if both chunks have 'kind' metadata
                current_kind = current_chunk.metadata.get("kind")
                next_kind = next_chunk.metadata.get("kind")

                # Don't merge if kinds are different (e.g., variable vs rule)
                if current_kind and next_kind and current_kind != next_kind:
                    semantic_mismatch = True

                # Don't merge rules with each other - each is a discrete semantic unit
                # (but variables can merge with each other).
                if current_kind == "rule" and next_kind == "rule":
                    semantic_mismatch = True

                # {{ a }} {{ b }} on one line of a Vue template: a merged chunk keeps
                # the metadata of the first, so the second would not be found.
                if (
                    next_chunk.start_line == current_chunk.start_line
                    and "interpolation_expression" in current_chunk.metadata
                    and "interpolation_expression" in next_chunk.metadata
                ):
                    semantic_mismatch = True

            # Determine maximum allowed gap based on chunk types.
            # For cross-concept merges involving COMMENT, require strict adjacency
            # (gap <= 1) to preserve standalone comments while allowing docstrings.
            max_gap = 5  # Default: allow reasonable gaps for related code
            if current_chunk.concept != next_chunk.concept:
                # Cross-concept merge - check if either is COMMENT
                if (
                    current_chunk.concept == UniversalConcept.COMMENT
                    or next_chunk.concept == UniversalConcept.COMMENT
                ):
                    max_gap = 1  # Strict: only merge immediately adjacent comments/code

            # Simple merge condition: fits in size limit and close proximity
            can_merge = (
                not semantic_mismatch
                and metrics.non_whitespace_chars <= self.cast_config.max_chunk_size
                and estimated_tokens <= self.cast_config.safe_token_limit
                and next_chunk.start_line - current_chunk.end_line <= max_gap
            )

            if can_merge:
                # When merging chunks with different concepts, prefer the more
                # specific one (e.g., DEFINITION over COMMENT) for name and concept.
                if current_chunk.concept != next_chunk.concept:
                    # Determine which chunk is more specific
                    current_spec = get_chunk_specificity(current_chunk)
                    next_spec = get_chunk_specificity(next_chunk)

                    if next_spec > current_spec:
                        # Next chunk is more specific - use its name and concept
                        merged_concept = next_chunk.concept
                        merged_name = next_chunk.name
                        merged_metadata = next_chunk.metadata.copy()
                        merged_language_node_type = next_chunk.language_node_type
                    else:
                        # Current chunk is more specific - keep its attributes
                        merged_concept = current_chunk.concept
                        merged_name = current_chunk.name
                        merged_metadata = current_chunk.metadata.copy()
                        merged_language_node_type = current_chunk.language_node_type
                else:
                    # Same concept - keep current chunk's attributes
                    merged_concept = current_chunk.concept
                    merged_name = current_chunk.name
                    merged_metadata = current_chunk.metadata.copy()
                    merged_language_node_type = current_chunk.language_node_type

                # Simple merge without complex metadata
                current_chunk = UniversalChunk(
                    concept=merged_concept,
                    name=merged_name,
                    content=combined_content,
                    start_line=start_line,
                    end_line=end_line,
                    metadata=merged_metadata,
                    language_node_type=merged_language_node_type,
                )
            else:
                # Cannot merge, finalize current chunk
                result.append(current_chunk)
                current_chunk = next_chunk

        # Don't forget the last chunk
        result.append(current_chunk)

        return result

    def _detect_embedded_sql(
        self,
        ast_tree: Tree,
        content: str,
        file_path: Path | None,
        file_id: FileId | None,
    ) -> list[Chunk]:
        """Detect and extract embedded SQL from string literals.

        Args:
            ast_tree: Parsed AST tree
            content: Source code as string
            file_path: Optional file path
            file_id: Optional file ID

        Returns:
            List of chunks representing embedded SQL
        """
        sql_matches = self.sql_detector.detect_in_tree(ast_tree.root_node)

        if not sql_matches:
            return []

        # Convert matches to UniversalChunk objects
        universal_chunks = self.sql_detector.create_embedded_sql_chunks(sql_matches)

        # Apply dedup and size validation (but not merging, since each
        # embedded SQL string is a distinct semantic unit)
        universal_chunks = deduplicate_chunks(universal_chunks, self.language_name)
        validated_chunks = []
        for chunk in universal_chunks:
            validated_chunks.extend(self.chunk_splitter.validate_and_split(chunk))

        # Convert to standard Chunk format
        chunks = self._convert_to_chunks(validated_chunks, content, file_path, file_id)

        return chunks

    def _convert_to_chunks(
        self,
        universal_chunks: list[UniversalChunk],
        content: str,
        file_path: Path | None,
        file_id: FileId | None,
    ) -> list[Chunk]:
        """Convert UniversalChunk objects to standard Chunk format for compatibility.

        Args:
            universal_chunks: List of universal chunks to convert
            content: Original source content
            file_path: Optional file path
            file_id: Optional file ID

        Returns:
            List of standard Chunk objects
        """
        chunks = []

        source = _SourceText(content) if content else None

        for i, uc in enumerate(universal_chunks):
            # Map UniversalConcept to ChunkType
            chunk_type = self._map_concept_to_chunk_type(uc.concept, uc.metadata)

            # Calculate byte offsets if possible
            start_byte = None
            end_byte = None
            if source:
                # Text a mapping rewrote is not in the source: use its whole lines.
                span = source.locate(uc) or source.lines_span(
                    uc.start_line, uc.end_line
                )
                start_byte = ByteOffset(source.byte_offset(span[0]))
                end_byte = ByteOffset(source.byte_offset(span[1]))

            chunk = Chunk(
                symbol=uc.name,
                start_line=LineNumber(uc.start_line),
                end_line=LineNumber(uc.end_line),
                code=uc.content,
                chunk_type=chunk_type,
                file_id=file_id or FileId(0),  # Default to 0 if not provided
                language=Language.from_string(self.language_name),
                file_path=FilePath(str(file_path)) if file_path else None,
                start_byte=start_byte,
                end_byte=end_byte,
                metadata=uc.metadata,
            )

            chunks.append(chunk)

        return chunks

    def _map_concept_to_chunk_type(
        self, concept: UniversalConcept, metadata: dict[str, Any]
    ) -> ChunkType:
        """Map UniversalConcept to ChunkType for compatibility.

        Args:
            concept: Universal concept from extraction
            metadata: Additional metadata to help with mapping

        Returns:
            Appropriate ChunkType for the concept
        """
        # FIRST: Check for explicit chunk_type_hint in metadata (highest priority)
        # This allows language mappings to override default behavior
        chunk_type_hint = metadata.get("chunk_type_hint", "").lower()
        if chunk_type_hint:
            # Map string hints to ChunkType enum values
            hint_map = {
                "table": ChunkType.TABLE,
                "key_value": ChunkType.KEY_VALUE,
                "array": ChunkType.ARRAY,
                "object": ChunkType.OBJECT,
                "function": ChunkType.FUNCTION,
                "class": ChunkType.CLASS,
                "method": ChunkType.METHOD,
                "property": ChunkType.PROPERTY,
                "block": ChunkType.BLOCK,
                "comment": ChunkType.COMMENT,
                "namespace": ChunkType.NAMESPACE,
                "embedded_sql": ChunkType.EMBEDDED_SQL,
                "import": ChunkType.IMPORT,
            }
            if chunk_type_hint in hint_map:
                return hint_map[chunk_type_hint]

        # SECOND: Fallback to concept-based mapping with metadata inspection
        if concept == UniversalConcept.DEFINITION:
            # Check metadata for more specific type information
            # Prefer "kind" field (semantic type) over "node_type" (AST node type)
            kind = metadata.get("kind", "").lower()
            node_type = metadata.get("node_type", "").lower()

            # SQL DDL kinds first — prevent substring checks below from false-matching
            # (e.g. "function" in "drop_function" would hit the function branch)
            if kind in {"table", "alter_table", "view", "drop_table", "drop_view"}:
                return ChunkType.TABLE
            elif kind in {"trigger", "index", "drop_index", "drop_function"}:
                return ChunkType.BLOCK
            elif kind == "function" or "function" in node_type:
                return ChunkType.FUNCTION
            elif kind == "class" or "class" in node_type:
                return ChunkType.CLASS
            elif kind == "method" or "method" in node_type:
                return ChunkType.METHOD
            elif kind in {"constructor", "initializer"} or "constructor" in node_type:
                return ChunkType.CONSTRUCTOR
            elif kind in {"struct", "union"} or "struct" in node_type:
                # Structs map to CLASS in languages like Zig, Rust, Go
                return ChunkType.CLASS
            elif kind == "enum" or "enum" in node_type:
                return ChunkType.ENUM
            elif kind in {"interface", "protocol"} or "interface" in node_type:
                return ChunkType.INTERFACE
            elif kind == "trait" or "trait" in node_type:
                return ChunkType.TRAIT
            # IEC 61131-3 / TwinCAT PLC types
            elif kind == "program":
                return ChunkType.PROGRAM
            elif kind == "function_block":
                return ChunkType.FUNCTION_BLOCK
            elif kind == "action":
                return ChunkType.ACTION
            elif kind == "namespace" or "namespace" in node_type:
                return ChunkType.NAMESPACE
            elif kind == "property" or "property" in node_type:
                return ChunkType.PROPERTY
            elif kind == "field" or "field" in node_type:
                return ChunkType.FIELD
            elif (
                kind
                in {
                    "variable",
                    "loop_variable",
                    "constant",
                    "const",
                    "static",
                    "define",
                }
                or "variable" in node_type
            ):
                return ChunkType.VARIABLE
            elif kind in {"type_alias", "typedef"} or "type_alias" in node_type:
                return ChunkType.TYPE_ALIAS
            elif kind == "type" or node_type == "type":
                # Intentionally exact-match node_type here: substring matching on
                # "type" would be too broad (e.g., it would hit "type_alias").
                return ChunkType.TYPE
            elif kind == "macro" or "macro" in node_type:
                return ChunkType.MACRO
            elif kind == "mapping_pair":
                return ChunkType.KEY_VALUE
            elif kind == "sequence_item":
                return ChunkType.ARRAY
            else:
                return ChunkType.FUNCTION  # Default for definitions

        elif concept == UniversalConcept.BLOCK:
            return ChunkType.BLOCK

        elif concept == UniversalConcept.COMMENT:
            return ChunkType.COMMENT

        elif concept == UniversalConcept.IMPORT:
            return ChunkType.IMPORT

        elif concept == UniversalConcept.STRUCTURE:
            return ChunkType.NAMESPACE

        else:
            return ChunkType.UNKNOWN

    def _parse_text_content(
        self, content: str, file_path: Path | None, file_id: FileId | None
    ) -> list[Chunk]:
        """Parse plain text content without tree-sitter.

        For text files, we simply chunk by paragraphs or fixed-size blocks.

        Args:
            content: Text content to parse
            file_path: Optional file path
            file_id: Optional file ID

        Returns:
            List of text chunks
        """
        chunks: list[Chunk] = []
        lines = content.split("\n")
        source = _SourceText(content)

        def add_paragraph(
            paragraph_lines: list[str], start_line: int, end_line: int
        ) -> None:
            paragraph_content = "\n".join(paragraph_lines)

            # Only create chunk if it meets minimum size
            metrics = ChunkMetrics.from_content(paragraph_content)
            if metrics.non_whitespace_chars < self.cast_config.min_chunk_size:
                return

            paragraph_chunks = self.chunk_splitter.validate_and_convert_text(
                content=paragraph_content,
                name=f"paragraph_{start_line}",
                start_line=start_line,
                end_line=end_line,
                file_path=file_path,
                file_id=file_id,
                language=Language.TEXT,
            )

            # The paragraph is an exact slice of the source starting at its
            # first line, and split parts keep their order within it, so
            # each part can be located sequentially from the previous one.
            paragraph_start = source.lines_span(start_line, end_line)[0]
            cursor = 0
            for chunk in paragraph_chunks:
                local_start = paragraph_content.find(chunk.code, cursor)
                if local_start < 0:
                    # Splitter rewrote the text: use its whole lines, as
                    # _convert_to_chunks does for other languages.
                    span = source.lines_span(chunk.start_line, chunk.end_line)
                else:
                    span = (
                        paragraph_start + local_start,
                        paragraph_start + local_start + len(chunk.code),
                    )
                    cursor = local_start + len(chunk.code)
                chunks.append(
                    replace(
                        chunk,
                        start_byte=ByteOffset(source.byte_offset(span[0])),
                        end_byte=ByteOffset(source.byte_offset(span[1])),
                    )
                )

        # Simple paragraph-based chunking for text
        current_paragraph: list[str] = []
        current_start_line = 1
        line_num = 1

        for line in lines:
            if line.strip():  # Non-empty line
                if not current_paragraph:
                    current_start_line = line_num
                current_paragraph.append(line)
            else:  # Empty line - end current paragraph
                if current_paragraph:
                    add_paragraph(current_paragraph, current_start_line, line_num - 1)
                    current_paragraph = []

            line_num += 1

        # Don't forget the last paragraph
        if current_paragraph:
            add_paragraph(current_paragraph, current_start_line, line_num - 1)

        # Update statistics
        self._total_files_parsed += 1
        self._total_chunks_created += len(chunks)

        return chunks

    def get_statistics(self) -> dict[str, Any]:
        """Get parsing statistics.

        Returns:
            Dictionary with parsing statistics
        """
        return {
            "language": self.language_name,
            "total_files_parsed": self._total_files_parsed,
            "total_chunks_created": self._total_chunks_created,
            "cast_config": {
                "max_chunk_size": self.cast_config.max_chunk_size,
                "min_chunk_size": self.cast_config.min_chunk_size,
                "merge_threshold": self.cast_config.merge_threshold,
                "greedy_merge": self.cast_config.greedy_merge,
            },
        }

    def reset_statistics(self) -> None:
        """Reset parsing statistics."""
        self._total_files_parsed = 0
        self._total_chunks_created = 0
