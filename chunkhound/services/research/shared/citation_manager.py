"""Citation management for deep research synthesis.

This module handles all citation-related operations for the deep research service,
including reference mapping, citation remapping, validation, and source footer generation.

Citation System Architecture:
- File Reference Map: Maps file paths to sequential reference numbers [1], [2], [3]...
- Cluster Citations: Local [N] citations within individual cluster summaries
- Global Citations: Remapped [N] citations in the final combined synthesis
- Source Footer: Tree-structured display of analyzed files with chunk line ranges

Citation Flow:
1. Filter chunks to only include files present in synthesis
2. Build file reference map (alphabetically sorted, 1-indexed)
3. Generate reference table for LLM prompt (tells LLM which [N] to use)
4. Remap cluster-local citations to global numbers (for map-reduce synthesis)
5. Validate all citations reference valid files
6. Build sources footer with file tree and chunk ranges

Usage:
    manager = CitationManager()

    # Build reference map for synthesis
    ref_map = manager.build_file_reference_map(chunks, files)

    # Generate reference table for LLM
    table = manager.format_reference_table(ref_map)

    # Remap cluster citations to global numbers
    remapped = manager.remap_cluster_citations(cluster_text, cluster_map, global_map)

    # Validate citations
    invalid = manager.validate_citation_references(text, ref_map)

    # Build sources footer
    footer = manager.build_sources_footer(chunks, files, ref_map)
"""

import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from loguru import logger
from markdown_it import MarkdownIt
from markdown_it.token import Token

from chunkhound.services.research.shared.models import (
    _CITATION_PATTERN,
    _CITATION_SEQUENCE_PATTERN,
)

# Markdown structure comes from markdown-it, not regexes: fences in list items and
# block quotes, code spans with their exact backtick runs, and indented code are
# all CommonMark rules that a hand-rolled pattern kept getting wrong
_MARKDOWN = MarkdownIt("commonmark")
_CLOSING_FENCE_PATTERN = re.compile(r"[ \t>]*(?P<fence>[`~]{3,})[ \t\r]*$")

# Comment syntax by fence language: (line markers, has /* */). With a known
# language a marker starts a comment wherever it stands outside a string, so
# "x = 10 // y" is no comment in Python and "f();/*[1]*/" is one in C.
# A language missing here (F# "(* *)", VB "'", MATLAB "%") is scanned like an
# unlabelled fence: its comments keep a citation's number. Not added: these need
# block comments other than /* */ and ' or % clash with string quoting.
_HASH = (("#",), False)
_SLASH = (("//",), True)
_DASH = (("--",), False)
_LANGUAGE_COMMENTS: dict[str, tuple[tuple[str, ...], bool]] = {
    **dict.fromkeys(
        "python py python3 sh bash shell zsh ruby rb yaml yml toml perl r make "
        "makefile dockerfile elixir nim".split(),
        _HASH,
    ),
    **dict.fromkeys(
        "c h cpp c++ cc cxx hpp cs csharp c# java js javascript jsx ts typescript "
        "tsx go golang rust rs swift kotlin kt scala dart groovy objc zig "
        "solidity".split(),
        _SLASH,
    ),
    **dict.fromkeys("sql lua haskell hs elm ada vhdl".split(), _DASH),
    "php": (("#", "//"), True),
    "css": ((), True),
}
# Fence languages that label a picture or output, not code: they keep the
# heuristics of an unlabelled fence
_NON_CODE_LANGUAGES = frozenset(
    "text txt plain plaintext ascii diagram mermaid output console log".split()
)
_LANGUAGE_PATTERN = re.compile(r"[{.]*([\w+#-]+)")
# Template literals and raw strings span lines and hold text, not indexes
_BACKTICK_STRING_LANGUAGES = frozenset(
    "js javascript jsx ts typescript tsx go golang".split()
)
# C++14 digit separators: in 1'000 the apostrophe is no character quote
_DIGIT_SEPARATOR_LANGUAGES = frozenset("c h cpp c++ cc cxx hpp".split())
_NUMBER_TAIL_PATTERN = re.compile(r"(?<!\w)\d[\w']*$")
# The line breaks CommonMark knows: CRLF, a bare CR and LF
_LINE_BREAK_PATTERN = re.compile(r"\r\n?|\n")

# In code, [N] is an index or a type when it touches what is around it:
# parts[1], grid[1][0], [2]int. Box-drawing glyphs delimit diagram labels, and a
# comment marker may touch the citation: #[1]
_CODE_RUN = r"(?:\[\d+\])+(?!\[|\w|\.\w)"
_CODE_CITATION_PATTERN = re.compile(r"(?<![^\s\u2500-\u257f])" + _CODE_RUN)
_COMMENT_CITATION_PATTERN = re.compile(r"(?<![^\s#/*\-\u2500-\u257f])" + _CODE_RUN)
# Without a known language a marker starts a comment only at a word boundary:
# not in "a//b" or "i--"
_COMMENT_MARKER_PATTERN = re.compile(r"(?:#|//|--|/\*)(?=\s|$|\[\d)")
_COMMENT_LINE_PATTERN = re.compile(r"[ \t]*\*(?:\s|$)")
# x = [1], return [1], () => [1], 2 * [2][0]. "-", ">" and "|" stay out: they
# are diagram arrows and borders (--> [1], | [3] |) whose labels are citations;
# "!" and "@" stay out too: "Done! [1]" is text
_CODE_LIST_PREFIX_PATTERN = re.compile(
    r"(?:=>|[=(\[{,:+?*/%&^~]|\b(?:return|yield|in|and|or|else))\s+$"
)
# Labelled code also has arithmetic operands: 2 * [2][0], 10 // [2][0]
_CODE_OPERAND_PREFIX_PATTERN = re.compile(
    r"(?:=>|[-=(\[{,:+?*/%&|^<>@~!]|\b(?:return|yield|in|and|or|else|not|is))\s+$"
)
# grid [1][0], int scores [2], var a [2] int: in labelled code a bracket run
# after an identifier or a subscript is an index or an array declarator
_SUBSCRIPT_TAIL_PATTERN = re.compile(r"(?:[\])]|\w)[ \t]+$")


def _fence_language(info: str) -> str:
    """Language named by a fence's info string ("" when none or a diagram tag)."""
    match = _LANGUAGE_PATTERN.match(info.strip())
    language = match.group(1).lower() if match else ""
    return "" if language in _NON_CODE_LANGUAGES else language


def _replace_in_code(
    code: str, replace: Callable[[str], str], language: str = ""
) -> str:
    """Rewrite the [N] runs in code that are citations, not indexes or lists.

    A run is a citation in a comment, and standing alone elsewhere, unless it is
    a list literal: after an operator or keyword, or inside a bracket left open
    on an earlier line. The scan tracks strings so that "#" in one is no comment.
    With a fence language the comment syntax is that language's; without one the
    scan guesses from whitespace, because diagrams and pseudo-code have no syntax.
    """
    labelled = bool(language)
    markers, has_block = _LANGUAGE_COMMENTS.get(language, ((), False))
    known = language in _LANGUAGE_COMMENTS
    prefix_pattern = (
        _CODE_OPERAND_PREFIX_PATTERN if labelled else _CODE_LIST_PREFIX_PATTERN
    )
    quotes = "\"'`" if language in _BACKTICK_STRING_LANGUAGES else "\"'"
    # A "{" that ends a line opens a set or dict literal in labelled code; in an
    # unlabelled diagram braces are labels, not structure
    openers, closers = ("([{", ")]}") if labelled else ("([", ")]")
    carry = ("(", "[", ",", "{") if labelled else ("(", "[", ",")
    digit_separators = language in _DIGIT_SEPARATOR_LANGUAGES
    out: list[str] = []
    line_start = 0
    # Last character of the line that is neither space nor comment: a trailing
    # "# [3]" must not hide the "[" that opens the list
    last = ""
    depth = 0  # open ( and [ at the start of the current line
    line_depth = 0
    string = ""  # the quote that closes the current string
    in_block = False  # /* ... */
    i = 0
    n = len(code)

    # " * text" continues a /* */ comment in an unlabelled fence; with a known
    # language in_block tracks the comment, and a leading "*" is a multiplication
    star_lines = not known
    in_comment = star_lines and bool(_COMMENT_LINE_PATTERN.match(code))
    while i < n:
        c = code[i]
        # A bare CR ends a line too (CRLF is ended by its LF)
        if c == "\n" or (c == "\r" and code[i + 1 : i + 2] != "\n"):
            out.append(c)
            # Only a line ending in an opener or comma continues its bracket; the
            # blank lines of labelled code do not end a list, as in Python
            i += 1
            line_start = i
            had_comment = in_comment or in_block
            in_comment = star_lines and bool(_COMMENT_LINE_PATTERN.match(code, i))
            # Single-line strings end with the line
            if len(string) == 1 and string != "`":
                string = ""
            # A comment-only line has no code character: it keeps the open bracket
            if (last not in carry) if last else not (labelled or had_comment):
                depth = 0
            last = ""
            line_depth = depth
            continue
        if c == "[" and not (labelled and string):
            commented = in_comment or in_block
            pattern = _COMMENT_CITATION_PATTERN if commented else _CODE_CITATION_PATTERN
            match = pattern.match(code, i)
            if match:
                run = match.group()
                before = code[line_start:i]
                is_list = not commented and (
                    line_depth > 0
                    or prefix_pattern.search(before)
                    or (labelled and _SUBSCRIPT_TAIL_PATTERN.search(before))
                )
                out.append(run if is_list else replace(run))
                i = match.end()
                if not commented:
                    last = "]"
                continue
        if in_block:
            if code.startswith("*/", i):
                in_block = False
                out.append("*/")
                i += 2
                continue
        elif in_comment:
            pass
        elif string:
            if c == "\\" and i + 1 < n:
                out.append(code[i : i + 2])
                i += 2
                continue
            if code.startswith(string, i):
                out.append(string)
                i += len(string)
                string = ""
                last = c
                continue
        elif c in quotes and not (
            c == "'"
            and digit_separators
            and code[i + 1 : i + 2].isalnum()
            and _NUMBER_TAIL_PATTERN.search(code, line_start, i)
        ):
            # A triple quote with no closer is cut text (a truncated docstring):
            # it opens no string, or the comments after it would be hidden
            triple = c * 3
            unclosed = code.find(triple, i + 3) < 0
            string = triple if code.startswith(triple, i) and not unclosed else c
            out.append(string)
            i += len(string)
            last = c
            continue
        else:
            if known:
                marker = next((m for m in markers if code.startswith(m, i)), "")
                if not marker and has_block and code.startswith("/*", i):
                    marker = "/*"
            else:
                found = _COMMENT_MARKER_PATTERN.match(code, i)
                at_boundary = i == line_start or code[i - 1] in " \t"
                marker = found.group() if found and at_boundary else ""
            if marker:
                if marker == "/*":
                    in_block = True
                else:
                    in_comment = True
            elif c in openers:
                depth += 1
            elif c in closers:
                depth = max(depth - 1, 0)
        out.append(c)
        if not (in_comment or in_block) and not c.isspace():
            last = c
        i += 1
    return "".join(out)


def _span_key(content: str) -> str:
    """Whitespace-insensitive form of a code span, so that the parser's content
    (line breaks turned into spaces, container prefixes gone) equals the source's."""
    return re.sub(r"[\s>]+", " ", content).strip()


def _code_spans(tokens: list[Token]) -> list[str]:
    """Contents of the code spans in an inline token's children, in source order."""
    spans: list[str] = []
    for token in tokens:
        if token.type == "code_inline":
            spans.append(_span_key(token.content))
        if token.children:
            spans.extend(_code_spans(token.children))
    return spans


def _replace_in_prose(
    text: str, replace: Callable[[str], str], spans: list[str]
) -> str:
    """Rewrite citation runs in a paragraph, leaving its code spans to the scanner.

    A backtick run opens a span only when what it encloses is the next span the
    parser found: backticks in a link destination or an HTML attribute pair up
    textually but are no code span.
    """

    def replace_run(match: re.Match[str]) -> str:
        return replace(match.group())

    parts: list[str] = []
    position = 0
    i = 0
    n = len(text)
    found = 0
    while i < n:
        if text[i] == "\\":
            i += 2
            continue
        if text[i] != "`":
            i += 1
            continue
        end = i
        while end < n and text[end] == "`":
            end += 1
        ticks = end - i
        # The span closes at the next run of exactly as many backticks
        close = end
        while close < n:
            if text[close] != "`":
                close += 1
                continue
            run_end = close
            while run_end < n and text[run_end] == "`":
                run_end += 1
            if run_end - close == ticks:
                break
            close = run_end
        if (
            close >= n
            or found >= len(spans)
            or _span_key(text[end:close]) != spans[found]
        ):
            i = end  # not a span: the backticks are literal
            continue
        found += 1
        parts.append(_CITATION_SEQUENCE_PATTERN.sub(replace_run, text[position:end]))
        parts.append(_replace_in_code(text[end:close], replace))
        position = close
        i = close + ticks
    parts.append(_CITATION_SEQUENCE_PATTERN.sub(replace_run, text[position:]))
    return "".join(parts)


def replace_citations(text: str, replace: Callable[[str], str]) -> str:
    """Rewrite each run of adjacent citations, such as "[3][1]", in markdown text.

    The synthesis prompt shows citations in code comments, so code is not skipped
    as a whole. Only indexes and list literals in it are left alone.
    """

    def replace_run(match: re.Match[str]) -> str:
        return replace(match.group())

    # (first line, end line, language, prose) for each block whose text is code or
    # holds code spans; every line outside them is plain prose
    lines: list[str] = []
    starts = [0]
    for line_break in _LINE_BREAK_PATTERN.finditer(text):
        lines.append(text[starts[-1] : line_break.start()])
        starts.append(line_break.end())
    lines.append(text[starts[-1] :])
    starts.append(len(text))
    blocks: list[tuple[int, int, str | None, list[str]]] = []
    for token in _MARKDOWN.parse(text):
        if token.map is None:
            continue
        first, end = token.map
        if token.type == "fence":
            # The body ends before the closing fence; an unclosed fence (ended by
            # its container or the text) has none
            closing = (
                _CLOSING_FENCE_PATTERN.match(lines[end - 1])
                if end - 1 > first
                else None
            )
            if (
                closing
                and closing["fence"][0] == token.markup[0]
                and len(closing["fence"]) >= len(token.markup)
            ):
                end -= 1
            blocks.append((first + 1, end, _fence_language(token.info), []))
        elif token.type == "code_block":
            blocks.append((first, end, "", []))
        elif token.type == "inline":
            blocks.append((first, end, None, _code_spans(token.children or [])))
    blocks.sort(key=lambda block: block[:2])
    size = len(text)

    parts: list[str] = []
    position = 0
    for first, end, language, spans in blocks:
        start, stop = min(starts[first], size), min(starts[end], size)
        parts.append(_CITATION_SEQUENCE_PATTERN.sub(replace_run, text[position:start]))
        segment = text[start:stop]
        if language is None:
            parts.append(_replace_in_prose(segment, replace, spans))
        else:
            parts.append(_replace_in_code(segment, replace, language))
        position = stop
    parts.append(_CITATION_SEQUENCE_PATTERN.sub(replace_run, text[position:]))
    return "".join(parts)


class CitationManager:
    """Manages citation reference mapping and validation for research synthesis."""

    def filter_chunks_to_files(
        self,
        chunks: list[dict[str, Any]],
        files: dict[str, str],
    ) -> list[dict[str, Any]]:
        """Filter chunks to only include those from specified files.

        Ensures consistency between reference map, citations, and footer by
        only including chunks from files that were actually synthesized.

        Args:
            chunks: List of all chunks from BFS traversal
            files: Dictionary of files used in synthesis

        Returns:
            Filtered list of chunks matching files dict

        Examples:
            >>> chunks = [
            ...     {"file_path": "src/main.py", "content": "..."},
            ...     {"file_path": "tests/test.py", "content": "..."},
            ...     {"file_path": "docs/readme.md", "content": "..."},
            ... ]
            >>> files = {"src/main.py": "...", "tests/test.py": "..."}
            >>> filtered = manager.filter_chunks_to_files(chunks, files)
            >>> len(filtered)
            2
        """
        return [c for c in chunks if c.get("file_path") in files]

    def build_file_reference_map(
        self, chunks: list[dict[str, Any]], files: dict[str, str]
    ) -> dict[str, int]:
        """Build mapping of file paths to reference numbers.

        Assigns sequential numbers to unique files in alphabetical order
        for deterministic, consistent numbering across synthesis steps.

        IMPORTANT: chunks must be pre-filtered to only include files present
        in the files dict. This ensures consistent numbering without gaps.

        Args:
            chunks: List of chunks (must be pre-filtered to match files dict)
            files: Dictionary of files used in synthesis

        Returns:
            Dictionary mapping file_path -> reference number (1-indexed)

        Examples:
            >>> files = {"src/main.py": "...", "tests/test.py": "..."}
            >>> chunks = []  # Empty or pre-filtered to match files
            >>> ref_map = manager.build_file_reference_map(chunks, files)
            >>> ref_map
            {"src/main.py": 1, "tests/test.py": 2}
        """
        # Extract unique file paths from files dict
        # NOTE: chunks must be pre-filtered to only include files in the files dict
        # to ensure consistency between reference map, citations, and footer display
        file_paths = set(files.keys())

        # Sort alphabetically for deterministic numbering
        sorted_files = sorted(file_paths)

        # Assign sequential numbers (1-indexed)
        return {file_path: idx + 1 for idx, file_path in enumerate(sorted_files)}

    @staticmethod
    def _source_annotation(
        file_path: str, chunks: list[dict[str, Any]]
    ) -> str:
        """Describe historical revisions represented by one citation path."""
        matching = [chunk for chunk in chunks if chunk.get("file_path") == file_path]
        revisions = sorted(
            {
                str(chunk["source_revision"])
                for chunk in matching
                if chunk.get("source_revision")
            }
        )
        if not revisions:
            return ""
        has_current = any(
            chunk.get("source_provenance") != "transient" for chunk in matching
        )
        source_type = "current + historical" if has_current else "historical"
        return f" — {source_type}: {', '.join(revisions)}"

    def format_reference_table(
        self,
        file_reference_map: dict[str, int],
        chunks: list[dict[str, Any]] | None = None,
    ) -> str:
        """Format file reference mapping as markdown table for LLM prompt.

        Args:
            file_reference_map: Dictionary mapping file_path -> reference number

        Returns:
            Formatted markdown table showing reference numbers

        Examples:
            >>> ref_map = {"src/main.py": 1, "tests/test.py": 2}
            >>> table = manager.format_reference_table(ref_map)
            >>> print(table)
            ## Source References

            Use these reference numbers for citations:

            [1] src/main.py
            [2] tests/test.py
        """
        if not file_reference_map:
            return ""

        # Sort by reference number
        sorted_refs = sorted(file_reference_map.items(), key=lambda x: x[1])

        # Build table
        lines = [
            "## Source References",
            "",
            "Use these reference numbers for citations:",
            "",
        ]

        for file_path, ref_num in sorted_refs:
            annotation = self._source_annotation(file_path, chunks or [])
            lines.append(f"[{ref_num}] {file_path}{annotation}")

        return "\n".join(lines)

    def remap_cluster_citations(
        self,
        cluster_summary: str,
        cluster_file_map: dict[str, int],
        global_file_map: dict[str, int],
    ) -> str:
        """Remap cluster-local [N] citations to global reference numbers.

        Programmatically rewrites all [N] citations in the cluster summary to use
        global reference numbers instead of cluster-local numbers. This ensures
        consistent citations when combining multiple cluster summaries.

        Algorithm:
        1. Build reverse lookup: cluster_ref_num -> file_path
        2. For each file, get its global reference number
        3. Replace each [cluster_N] citation with [global_N], leaving indexes in code

        Args:
            cluster_summary: Text with cluster-local [N] citations
            cluster_file_map: Mapping from file_path -> cluster-local reference number
            global_file_map: Mapping from file_path -> global reference number

        Returns:
            Summary text with remapped citations using global numbers

        Examples:
            >>> # Cluster 1 has: src/main.py=[1], tests/test.py=[2]
            >>> # Global has: src/main.py=[5], tests/test.py=[8]
            >>> cluster_summary = "Algorithm [1] calls helper [2]"
            >>> remapped = manager.remap_cluster_citations(
            ...     cluster_summary,
            ...     {"src/main.py": 1, "tests/test.py": 2},
            ...     {"src/main.py": 5, "tests/test.py": 8}
            ... )
            >>> remapped
            "Algorithm [5] calls helper [8]"
        """
        # Build reverse lookup: cluster number -> file path
        cluster_num_to_file = {num: path for path, num in cluster_file_map.items()}

        # Build remapping table: cluster number -> global number
        remapping: dict[str, str] = {}
        for cluster_num, file_path in cluster_num_to_file.items():
            if file_path in global_file_map:
                global_num = global_file_map[file_path]
                remapping[f"[{cluster_num}]"] = f"[{global_num}]"
            else:
                logger.warning(
                    f"File {file_path} in cluster map but not in global map - "
                    f"citation [{cluster_num}] will not be remapped"
                )

        def remap(citations: str) -> str:
            return _CITATION_PATTERN.sub(
                lambda match: remapping.get(match.group(), match.group()), citations
            )

        remapped_summary = replace_citations(cluster_summary, remap)

        logger.debug(
            f"Remapped {len(remapping)} citation references in cluster summary"
        )

        return remapped_summary

    def validate_citation_references(
        self, text: str, file_reference_map: dict[str, int]
    ) -> list[int]:
        """Validate that all [N] citations exist in the file reference map.

        Checks that every citation [N] in the text corresponds to a valid
        file reference number. Invalid citations indicate bugs in remapping
        or LLM-generated citations.

        Args:
            text: Text containing [N] citations
            file_reference_map: Valid reference numbers (file_path -> number)

        Returns:
            List of invalid reference numbers (citations that don't exist in map)

        Examples:
            >>> text = "Algorithm [1] uses [2] but also [999]"
            >>> ref_map = {"src/main.py": 1, "tests/test.py": 2}
            >>> invalid = manager.validate_citation_references(text, ref_map)
            >>> invalid
            [999]
        """
        # Extract all valid reference numbers from the map
        valid_refs = set(file_reference_map.values())

        # Find all [N] citations in text
        citations = _CITATION_PATTERN.findall(text)

        # Extract numbers from citations
        invalid_refs = []
        for citation in citations:
            # Extract number from [N]
            num = int(citation[1:-1])  # Remove [ and ]
            if num not in valid_refs:
                invalid_refs.append(num)

        return sorted(set(invalid_refs))  # Return unique sorted list

    def build_sources_footer(
        self,
        chunks: list[dict[str, Any]],
        files: dict[str, str],
        file_reference_map: dict[str, int] | None = None,
    ) -> str:
        """Build footer section with source file and chunk information.

        Creates a compact nested tree of analyzed files with chunk line ranges,
        optimized for token efficiency (using tabs) and readability.

        Args:
            chunks: List of chunks used in synthesis
            files: Dictionary of files used in synthesis (file_path -> content)
            file_reference_map: Optional mapping of file_path -> reference number

        Returns:
            Formatted markdown footer with source information

        Examples:
            >>> chunks = [
            ...     {"file_path": "src/main.py", "start_line": 10, "end_line": 25},
            ...     {"file_path": "src/main.py", "start_line": 50, "end_line": 75},
            ...     {"file_path": "tests/test.py", "start_line": 5, "end_line": 15}
            ... ]
            >>> files = {"src/main.py": "...", "tests/test.py": "..."}
            >>> footer = manager.build_sources_footer(chunks, files)
            >>> print(footer)
            ---

            ## Sources

            **Files**: 2 | **Chunks**: 3

            ├── src/
            │	└── main.py (2 chunks: L10-25, L50-75)
            └── tests/
                └── test.py (1 chunks: L5-15)
        """
        if not files and not chunks:
            return ""

        # Group chunks by file
        chunks_by_file: dict[str, list[dict[str, Any]]] = {}
        for chunk in chunks:
            file_path = chunk.get("file_path", "unknown")
            if file_path not in chunks_by_file:
                chunks_by_file[file_path] = []
            chunks_by_file[file_path].append(chunk)

        # Build footer header
        footer_lines = [
            "---",
            "",
            "## Sources",
            "",
            f"**Files**: {len(files)} | **Chunks**: {len(chunks)}",
            "",
        ]

        # Build tree structure
        class TreeNode:
            def __init__(self, name: str):
                self.name = name
                self.children: dict[str, TreeNode] = {}
                self.is_file = False
                self.full_path = ""

        root = TreeNode("")
        url_files: list[str] = []

        for file_path in sorted(files.keys()):
            parsed = urlparse(file_path)
            if parsed.scheme in {"http", "https"} and parsed.netloc:
                url_files.append(file_path)
                continue
            parts = file_path.split("/")
            current = root
            path_so_far = []

            for part in parts:
                path_so_far.append(part)
                if part not in current.children:
                    node = TreeNode(part)
                    node.full_path = "/".join(path_so_far)
                    current.children[part] = node
                current = current.children[part]

            current.is_file = True

        # Render tree recursively
        def render_node(node: TreeNode, prefix: str = "", is_last: bool = True) -> None:
            if node.name:  # Skip root
                connector = "└── " if is_last else "├── "
                display_name = node.name

                # Add reference number for files (if map provided)
                if (
                    node.is_file
                    and file_reference_map
                    and node.full_path in file_reference_map
                ):
                    ref_num = file_reference_map[node.full_path]
                    display_name = f"[{ref_num}] {display_name}"

                # Add / suffix for directories
                if not node.is_file and node.children:
                    display_name += "/"

                line = f"{prefix}{connector}{display_name}"

                # Add chunk info for files
                if node.is_file:
                    line += self._source_annotation(
                        node.full_path, chunks_by_file.get(node.full_path, [])
                    )
                    if node.full_path in chunks_by_file:
                        file_chunks = chunks_by_file[node.full_path]
                        chunk_count = len(file_chunks)

                        # Get line ranges
                        ranges = []
                        for chunk in sorted(
                            file_chunks, key=lambda c: c.get("start_line", 0)
                        ):
                            start = chunk.get("start_line", "?")
                            end = chunk.get("end_line", "?")
                            ranges.append(f"L{start}-{end}")

                        # Compact format: show first 3 ranges + count if more
                        if len(ranges) <= 3:
                            range_str = ", ".join(ranges)
                        else:
                            range_str = (
                                f"{', '.join(ranges[:3])}, +{len(ranges) - 3} more"
                            )

                        line += f" ({chunk_count} chunks: {range_str})"
                    else:
                        # Full file analyzed without specific chunks
                        line += " (full file)"

                footer_lines.append(line)

            # Render children
            children_list = list(node.children.values())
            for idx, child in enumerate(children_list):
                is_last_child = idx == len(children_list) - 1

                if node.name:  # Not root
                    new_prefix = prefix + ("\t" if is_last else "│\t")
                else:
                    new_prefix = ""

                render_node(child, new_prefix, is_last_child)

        render_node(root)

        # Web sources are URLs rather than repository paths. Keeping them out
        # of the filesystem tree preserves the complete, clickable citation
        # instead of splitting the URL into misleading directory components.
        for index, file_path in enumerate(url_files):
            connector = "└── " if index == len(url_files) - 1 else "├── "
            display_name = f"<{file_path}>"
            if file_reference_map and file_path in file_reference_map:
                display_name = f"[{file_reference_map[file_path]}] {display_name}"
            line = f"{connector}{display_name}"
            if file_path in chunks_by_file:
                file_chunks = chunks_by_file[file_path]
                ranges = [
                    f"L{chunk.get('start_line', '?')}-{chunk.get('end_line', '?')}"
                    for chunk in sorted(
                        file_chunks, key=lambda chunk: chunk.get("start_line", 0)
                    )
                ]
                range_str = ", ".join(ranges[:3])
                if len(ranges) > 3:
                    range_str += f", +{len(ranges) - 3} more"
                line += f" ({len(file_chunks)} chunks: {range_str})"
            else:
                line += " (full file)"
            footer_lines.append(line)

        return "\n".join(footer_lines)
