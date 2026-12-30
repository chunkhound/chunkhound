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


@pytest.mark.parametrize("line_ending", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_text_paragraph_chunks_have_byte_offsets(
    tmp_path: Path, line_ending: str
) -> None:
    first = (
        "Café owners in Zürich serve naïve visitors from São Paulo\n"
        "and keep a façade of calm while the piñata hangs overhead."
    )
    second = (
        "Résumés from Łódź and København mention jalapeño recipes,\n"
        "crème brûlée, and the occasional piña colada by the sea."
    )
    content = f"{first}\n\n{second}\n"
    path = tmp_path / "notes.txt"
    path.write_bytes(content.replace("\n", line_ending).encode("utf-8"))

    chunks = _parse(path, Language.TEXT)

    assert [chunk.code for chunk in chunks] == [first, second]
    # Files are parsed with LF line endings, so offsets count bytes of
    # that text even when the file on disk uses CRLF.
    raw = content.encode("utf-8")
    for chunk in chunks:
        assert chunk.start_byte is not None
        assert chunk.end_byte is not None
        assert raw[chunk.start_byte : chunk.end_byte].decode("utf-8") == chunk.code
    assert chunks[0].start_byte == 0
    assert chunks[1].start_byte == len(f"{first}\n\n".encode("utf-8"))


def test_split_text_paragraph_parts_have_byte_offsets(tmp_path: Path) -> None:
    lines = [
        f"Line {n} of a very long paragraph about café culture in Zürich."
        for n in range(40)
    ]
    content = "\n".join(lines) + "\n"
    path = tmp_path / "long.txt"
    path.write_text(content, encoding="utf-8")

    chunks = _parse(path, Language.TEXT)

    assert len(chunks) > 1
    raw = content.encode("utf-8")
    for chunk in chunks:
        assert chunk.start_byte is not None
        assert chunk.end_byte is not None
        assert raw[chunk.start_byte : chunk.end_byte].decode("utf-8") == chunk.code
