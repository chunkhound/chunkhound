"""Specialized parser for Svelte Single File Components.

Svelte SFCs require special handling because they contain multiple language
sections (template, script, style) that need to be parsed separately.
"""

import re
from dataclasses import replace
from pathlib import Path

from chunkhound.core.models.chunk import Chunk
from chunkhound.core.types.common import (
    FileId,
    Language,
    LineNumber,
)
from chunkhound.parsers.chunk_splitter import (
    CASTConfig,
    ChunkSplitter,
    chunk_to_universal,
    compute_end_line,
    universal_to_chunk,
)
from chunkhound.parsers.mappings.svelte import SvelteMapping
from chunkhound.parsers.parser_factory import create_parser_for_language
from chunkhound.parsers.universal_engine import UniversalChunk, UniversalConcept
from chunkhound.parsers.universal_parser import _resolve_byte_range, _SourceText


class SvelteParser:
    """Parser for Svelte Single File Components.

    Architecture: Custom Orchestration (Non-Standard)
    ================================================

    SvelteParser uses custom orchestration instead of UniversalParser because:

    1. Multi-Language Sections:
       - <script>: JavaScript/TypeScript (uses TypeScript tree-sitter grammar)
       - <template>: Svelte template syntax (extracted as text chunks)
       - <style>: CSS/SCSS (extracted as text chunks)

    2. Section Extraction Required:
       - Must split file BEFORE parsing (regex-based)
       - Script sections need TypeScript parser
       - Template and style are searchable text blocks

    3. Line Number Adjustments:
       - Chunks must show position in original file, not section position
       - Script at line 2 in file, line 1 in section → report line 2
       - Byte offsets are looked up in the whole file for the same reason

    Standard UniversalParser Pattern (Other Languages):
    ---------------------------------------------------
    ParserFactory → UniversalParser(TreeSitterEngine, Mapping) → Chunks

    Svelte Pattern:
    --------------
    ParserFactory → SvelteParser → [
        UniversalParser(TypeScript) for script,
        Text chunks for template/style
    ] → Chunks

    Why Not UniversalParser:
    - Assumes single language per file
    - Cannot split multi-section files
    - Svelte template syntax not fully parsed initially (text-based approach)

    Note: Similar to VueParser but simpler (no cross-references in phase 1)
    """

    def __init__(
        self,
        cast_config: CASTConfig | None = None,
        detect_embedded_sql: bool = True,
    ):
        """Initialize Svelte parser.

        Args:
            cast_config: Configuration for cAST chunking algorithm
            detect_embedded_sql: Whether to detect SQL in string literals (script sections only)
        """  # noqa: E501
        self.svelte_mapping = SvelteMapping()
        self.cast_config = cast_config or CASTConfig()
        self.chunk_splitter = ChunkSplitter(self.cast_config)

        # Create TypeScript parser for script sections
        self.ts_parser = create_parser_for_language(
            Language.TYPESCRIPT, cast_config, detect_embedded_sql
        )

    def parse_file(self, file_path: Path, file_id: FileId) -> list[Chunk]:
        """Parse a Svelte SFC file.

        Args:
            file_path: Path to .svelte file
            file_id: Database file ID

        Returns:
            List of chunks from all sections
        """
        content = file_path.read_text(encoding="utf-8")
        return self.parse_content(content, file_path, file_id)

    def parse_content(
        self,
        content: str,
        file_path: Path | None = None,
        file_id: FileId | None = None,
    ) -> list[Chunk]:
        """Parse Svelte SFC content.

        Args:
            content: Full Svelte SFC source
            file_path: Optional file path for metadata
            file_id: Optional file ID for chunks

        Returns:
            List of chunks from all sections
        """
        chunks: list[Chunk] = []
        source = _SourceText(content)

        # Extract sections using regex
        sections = self.svelte_mapping.extract_sections(content)

        # Parse script sections with TypeScript parser
        for attrs, script_content, start_line in sections["script"]:
            # Parse script content as TypeScript/JavaScript
            parsed_chunks = self.ts_parser.parse_content(
                script_content, file_path, file_id
            )

            # Create new chunks with adjusted line numbers and Svelte-specific metadata
            for chunk in parsed_chunks:
                # Create updated metadata
                updated_metadata = (
                    chunk.metadata.copy() if chunk.metadata is not None else {}
                )
                updated_metadata["svelte_section"] = "script"
                updated_metadata["is_svelte_sfc"] = True

                # Add script language if detected
                if attrs:
                    lang_match = re.search(
                        r'lang\s*=\s*["\']?(\w+)["\']?', attrs, re.IGNORECASE
                    )
                    if lang_match:
                        updated_metadata["svelte_script_lang"] = lang_match.group(
                            1
                        ).lower()

                # Create new chunk with adjusted line numbers and metadata
                # Chunks are frozen dataclasses, so we need to create a new one
                adjusted_chunk = replace(
                    chunk,
                    start_line=LineNumber(chunk.start_line + start_line - 1),
                    end_line=LineNumber(chunk.end_line + start_line - 1),
                    language=Language.SVELTE,  # Override to SVELTE from TYPESCRIPT
                    metadata=updated_metadata,
                )

                chunks.append(self._with_file_offsets(adjusted_chunk, source))

        # Create chunks for template sections (as text blocks)
        for _, template_content, start_line in sections["template"]:
            text = template_content.strip()
            if text:
                # Start on the first line of text: the splitter counts lines from it
                start_line += template_content[: template_content.index(text)].count(
                    "\n"
                )
                end_line = compute_end_line(text, start_line)

                # Create UniversalChunk for splitting
                uchunk = UniversalChunk(
                    concept=UniversalConcept.BLOCK,
                    name="svelte_template",
                    content=text,
                    start_line=start_line,
                    end_line=end_line,
                    metadata={"svelte_section": "template", "is_svelte_sfc": True},
                    language_node_type="svelte_template",
                )

                # Split if needed and convert to Chunk
                for uc in self.chunk_splitter.validate_and_split(uchunk):
                    template_chunk = universal_to_chunk(
                        uc, file_path, file_id, Language.SVELTE
                    )
                    chunks.append(self._with_file_offsets(template_chunk, source))

        # Create chunks for style sections (as text blocks)
        for _, style_content, start_line in sections["style"]:
            text = style_content.strip()
            if text:
                # Start on the first line of text: the splitter counts lines from it
                start_line += style_content[: style_content.index(text)].count("\n")
                end_line = compute_end_line(text, start_line)

                # Create UniversalChunk for splitting
                uchunk = UniversalChunk(
                    concept=UniversalConcept.BLOCK,
                    name="svelte_style",
                    content=text,
                    start_line=start_line,
                    end_line=end_line,
                    metadata={"svelte_section": "style", "is_svelte_sfc": True},
                    language_node_type="svelte_style",
                )

                # Split if needed and convert to Chunk
                for uc in self.chunk_splitter.validate_and_split(uchunk):
                    style_chunk = universal_to_chunk(
                        uc, file_path, file_id, Language.SVELTE
                    )
                    chunks.append(self._with_file_offsets(style_chunk, source))

        return chunks

    @staticmethod
    def _with_file_offsets(chunk: Chunk, source: _SourceText) -> Chunk:
        """Point a chunk's byte offsets at its text in the whole component file."""
        start_byte, end_byte = _resolve_byte_range(source, chunk_to_universal(chunk))
        return replace(chunk, start_byte=start_byte, end_byte=end_byte)
