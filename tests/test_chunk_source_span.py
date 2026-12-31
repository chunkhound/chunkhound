"""A chunk's text, line range and byte offsets describe the same source (#715)."""

from pathlib import Path

import pytest

from chunkhound.core.models.chunk import Chunk
from chunkhound.core.types.common import FileId, Language
from chunkhound.parsers.chunk_splitter import CASTConfig, ChunkSplitter
from chunkhound.parsers.parser_factory import create_parser_for_language
from chunkhound.parsers.universal_engine import UniversalChunk, UniversalConcept
from chunkhound.utils.normalization import normalize_content

REPO = Path(__file__).parent.parent


def _parse(path: Path, language: Language) -> list[Chunk]:
    return create_parser_for_language(language).parse_file(path, FileId(1))


def _assert_spans_match(path: Path, chunks: list[Chunk]) -> None:
    # Files are parsed with LF line endings, so offsets count bytes of that text
    raw = path.read_text(encoding="utf-8").encode("utf-8")
    lines = raw.decode("utf-8").split("\n")
    assert chunks
    for chunk in chunks:
        where = f"{path.name}:{chunk.start_line}-{chunk.end_line}"
        span = chunk.end_line - chunk.start_line + 1
        assert len(chunk.code.split("\n")) <= span, where
        stored = raw[chunk.start_byte : chunk.end_byte].decode("utf-8")
        assert stored == normalize_content(chunk.code), where
        assert stored in "\n".join(lines[chunk.start_line - 1 : chunk.end_line]), where


@pytest.mark.parametrize(
    "path", sorted((REPO / "chunkhound" / "parsers").glob("*.py")), ids=lambda p: p.name
)
def test_python_chunks_are_their_source_lines(path: Path) -> None:
    _assert_spans_match(path, _parse(path, Language.PYTHON))


def test_overlapping_and_distant_chunks_merge_without_repeats(tmp_path: Path) -> None:
    path = tmp_path / "exit.py"
    path.write_text(
        '''def render(exc, formatter):
    """Render the exit – and its errors."""
    for message in exc.warnings:
        formatter.warning(message)
    # A decision hook has already told the operator,
    # and a re-check has nothing new to say.
    report = (
        exc.report
    )
    if report is None:
        report = "none"
    return report
''',
        encoding="utf-8",
    )
    chunks = _parse(path, Language.PYTHON)
    _assert_spans_match(path, chunks)
    assert all(chunk.code.count("nothing new to say") <= 1 for chunk in chunks)


def test_split_parts_keep_their_own_lines(tmp_path: Path) -> None:
    long_line = f'    const label = "{"x" * 300}";'
    body = "\n".join(f"    use(value{n}, {n});" for n in range(150))
    path = tmp_path / "long.ts"
    source = f"export function run() {{\n{long_line}\n{body}\n}}\n"
    path.write_text(source, encoding="utf-8")
    chunks = _parse(path, Language.TYPESCRIPT)
    assert len(chunks) > 1
    _assert_spans_match(path, chunks)


def test_split_parts_when_the_range_ends_in_blank_lines() -> None:
    source = [f"- Item {n}" for n in range(60)]
    source += [f"- Item {n}: {'word' * 100}" for n in range(60, 70)]
    # The node of a Markdown list includes the blank lines after it
    chunk = UniversalChunk(
        concept=UniversalConcept.BLOCK,
        name="list",
        content="\n".join(source),
        start_line=1,
        end_line=len(source) + 3,
        metadata={},
        language_node_type="list",
    )
    parts = ChunkSplitter(CASTConfig()).validate_and_split(chunk)
    assert len(parts) > 1
    for part in parts:
        lines = source[part.start_line - 1 : part.end_line]
        assert part.content.strip() in "\n".join(lines)


def test_leading_blank_lines_count(tmp_path: Path) -> None:
    path = tmp_path / "blank.py"
    path.write_text("\n\n\ndef first():\n    return 1\n", encoding="utf-8")
    chunks = _parse(path, Language.PYTHON)
    _assert_spans_match(path, chunks)
    assert min(chunk.start_line for chunk in chunks) == 4


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_text_chunks_record_byte_offsets_across_line_endings_and_non_ascii(
    tmp_path: Path, newline: str
) -> None:
    # Each paragraph exceeds default min_chunk_size (50 non-whitespace chars).
    p1 = (
        "First paragraph with caf\u00e9 \u2615 and \u65e5\u672c\u8a9e "
        "characters across multiple words."
    )
    p2 = (
        "Second paragraph line one with enough characters to index properly."
        + newline
        + "Second paragraph line two with \u00fcmlaut and more text here."
    )
    path = tmp_path / "notes.txt"
    path.write_bytes((newline + p1 + newline + newline + p2 + newline).encode("utf-8"))

    chunks = _parse(path, Language.TEXT)
    assert len(chunks) == 2
    assert all(c.start_byte is not None and c.end_byte is not None for c in chunks)
    _assert_spans_match(path, chunks)


def test_split_text_paragraph_preserves_byte_offsets(tmp_path: Path) -> None:
    lines = [
        f"Paragraph line {i}: caf\u00e9 \u2615 {'word ' * 12}end." for i in range(40)
    ]
    path = tmp_path / "long.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    chunks = _parse(path, Language.TEXT)
    assert len(chunks) > 1
    assert all(c.start_byte is not None and c.end_byte is not None for c in chunks)
    _assert_spans_match(path, chunks)


YAML_FILES = sorted(
    [
        *(REPO / ".github").rglob("*.yml"),
        *(REPO / "tests" / "fixtures" / "yaml").glob("*.yaml"),
    ]
)


@pytest.mark.parametrize(
    "path", YAML_FILES, ids=lambda p: str(p.relative_to(REPO)).replace("\\", "/")
)
def test_yaml_chunks_are_their_source_lines(path: Path) -> None:
    # Every YAML chunk had NULL offsets (#837)
    chunks = _parse(path, Language.YAML)
    # Text with template placeholders (GitHub's ${{ }} included) is not in the file
    rewritten = [c for c in chunks if "__CH_TPL_" in c.code]
    assert all(c.start_byte is None and c.end_byte is None for c in rewritten)
    _assert_spans_match(path, [c for c in chunks if c not in rewritten])


def test_yaml_offsets_count_bytes_of_non_ascii_text(tmp_path: Path) -> None:
    path = tmp_path / "i18n.yaml"
    path.write_text(
        "greeting:\n  de: Grüße\n  ja: こんにちは\nfarewell: adiós\n",
        encoding="utf-8",
    )
    chunks = _parse(path, Language.YAML)
    _assert_spans_match(path, chunks)
    farewell = next(c for c in chunks if c.symbol == "farewell")
    text = path.read_text(encoding="utf-8")
    # Bytes, not characters: the lines above hold multi-byte characters
    assert farewell.start_byte == len(text[: text.index("farewell")].encode())
    assert farewell.start_byte != text.index("farewell")


def test_yaml_offsets_with_crlf_line_endings(tmp_path: Path) -> None:
    path = tmp_path / "crlf.yaml"
    path.write_bytes(
        b"server:\r\n  host: example.org\r\n  port: 8080\r\nname: crlf\r\n"
    )
    _assert_spans_match(path, _parse(path, Language.YAML))


def test_yaml_offsets_of_a_rewritten_helm_template(tmp_path: Path) -> None:
    path = tmp_path / "deployment.yaml"
    path.write_text(
        "{{- if .Values.enabled }}\n"
        "metadata:\n"
        '  labels: {{- include "demo.labels" . | nindent 4 }}\n'
        "  annotations:\n"
        "    note: static\n"
        "{{- end }}\n",
        encoding="utf-8",
    )
    raw = path.read_text(encoding="utf-8").encode("utf-8")
    chunks = _parse(path, Language.YAML)
    located = [c for c in chunks if c.start_byte is not None]
    assert located
    for chunk in chunks:
        code = normalize_content(chunk.code)
        if chunk.start_byte is None:
            # Only text the sanitizer rewrote may go without offsets
            assert code.encode("utf-8") not in raw, chunk.symbol
        else:
            stored = raw[chunk.start_byte : chunk.end_byte].decode("utf-8")
            assert stored == code, chunk.symbol
    # Line ranges are the file's lines, not the sanitized text's
    _assert_spans_match(path, located)


PDF_FILES = sorted((REPO / "tests" / "fixtures").glob("*.pdf"))


@pytest.mark.parametrize("path", PDF_FILES, ids=lambda p: p.name)
def test_pdf_chunks_leave_byte_offsets_null(path: Path) -> None:
    # PDF text is extracted and cleaned from a binary format, so byte offsets
    # into the raw PDF file are not meaningful (#839); consumers use chunk.code.
    chunks = _parse(path, Language.PDF)
    if path.name == "test_empty.pdf":
        assert chunks == []
        return
    assert chunks
    for chunk in chunks:
        assert chunk.start_byte is None and chunk.end_byte is None, chunk.symbol
        assert chunk.byte_count is None, chunk.symbol
        assert chunk.code, chunk.symbol


def test_pdf_parse_error_chunk_leaves_byte_offsets_null(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"not a valid pdf")
    chunks = _parse(path, Language.PDF)
    assert len(chunks) == 1
    assert chunks[0].symbol == "pdf_parse_error"
    assert chunks[0].start_byte is None and chunks[0].end_byte is None
    assert chunks[0].byte_count is None
    assert chunks[0].code
