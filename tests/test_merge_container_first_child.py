"""The greedy merge keeps a container apart from a child on its first line.

A small file is one STRUCTURE chunk that holds all of its definitions. When the
first definition started on the file's first line, the greedy merge did not
see it as nested and merged it into the file chunk: the file chunk took the
definition's name and kind, and every later definition was then nested in it
and indexed a second time, as in ``A`` (lines 1-3) and ``B`` (lines 2-3).
"""

from pathlib import Path
from typing import cast

import pytest

from chunkhound.core.models.chunk import Chunk
from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import create_parser_for_language
from chunkhound.parsers.universal_engine import UniversalChunk, UniversalConcept
from chunkhound.parsers.universal_parser import (
    UniversalParser,
    _is_strictly_nested,
    _SourceText,
)
from chunkhound.utils.chunk_deduplication import deduplicate_chunks

THREE_VARIABLES = [
    (Language.PYTHON, "a.py", "A = 1\nB = 2\nC = 3\n", "B = 2"),
    (Language.LUA, "a.lua", "local A = 1\nlocal B = 2\nlocal C = 3\n", "local B = 2"),
    (Language.BASH, "a.sh", "A=1\nB=2\nC=3\n", "B=2"),
]


def _parser(language: Language) -> UniversalParser:
    return cast(UniversalParser, create_parser_for_language(language))


def _parse(language: Language, name: str, content: str) -> list[Chunk]:
    """Chunk content as a file called name, the way indexing chunks a file."""
    return _parser(language).parse_content(content, Path(name), FileId(1))


def _universal(
    concept: UniversalConcept, name: str, content: str, start: int, end: int
) -> UniversalChunk:
    """A chunk as the concept extractor gives it to the cAST passes."""
    return UniversalChunk(
        concept=concept,
        name=name,
        content=content,
        start_line=start,
        end_line=end,
        metadata={},
        language_node_type="",
    )


@pytest.mark.parametrize(
    ("language", "name", "content"), [case[:3] for case in THREE_VARIABLES]
)
def test_file_chunk_keeps_its_own_name_and_kind(
    language: Language, name: str, content: str
) -> None:
    chunks = _parse(language, name, content)

    namespaces = [c for c in chunks if c.chunk_type == ChunkType.NAMESPACE]
    assert len(namespaces) == 1
    assert namespaces[0].start_line == 1
    assert namespaces[0].symbol != "A"


@pytest.mark.parametrize(("language", "name", "content", "second"), THREE_VARIABLES)
def test_definitions_after_the_first_are_indexed_once(
    language: Language, name: str, content: str, second: str
) -> None:
    chunks = _parse(language, name, content)

    definitions = [c for c in chunks if c.chunk_type != ChunkType.NAMESPACE]
    assert [c.symbol for c in definitions if second in c.code] == ["A"]
    assert [(c.start_line, c.end_line) for c in definitions] == [(1, 3)]


def test_file_chunk_and_definitions_match_a_file_that_starts_with_an_import() -> None:
    # With an import first, the definitions never touched the file chunk; a
    # first line that is a definition now gives the same definition chunks.
    plain = _parse(Language.PYTHON, "a.py", "A = 1\nB = 2\nC = 3\n")
    imported = _parse(Language.PYTHON, "b.py", "import os\nA = 1\nB = 2\nC = 3\n")

    def shape(chunks: list[Chunk], offset: int) -> list[tuple[object, ...]]:
        return [
            (c.chunk_type, c.symbol, c.start_line - offset, c.end_line - offset)
            for c in chunks
            if c.chunk_type not in (ChunkType.NAMESPACE, ChunkType.IMPORT)
        ]

    assert shape(plain, 0) == shape(imported, 1)


@pytest.mark.parametrize(
    ("language", "name", "content", "container"),
    [
        (
            Language.PYTHON,
            "p.py",
            "class P:\n    def a(self):\n        return 1\n\n"
            "    def b(self):\n        return 2\n",
            "P",
        ),
        (
            Language.PYTHON,
            "d.py",
            "@cache\ndef f(x):\n    return x\n\n@cache\ndef g(x):\n    return x\n",
            "file_structure",
        ),
        (
            Language.TYPESCRIPT,
            "b.ts",
            "export class Box {\n  w = 1;\n  area(): number {\n"
            "    return this.w;\n  }\n}\n",
            "Box",
        ),
        (
            Language.ELIXIR,
            "c.ex",
            "defmodule Shop.Cart do\n  def add(cart, item), do: [item | cart]\n\n"
            "  def total(cart) do\n    Enum.sum(cart)\n  end\nend\n",
            "Shop.Cart",
        ),
    ],
)
def test_containers_whose_children_start_later_are_unchanged(
    language: Language, name: str, content: str, container: str
) -> None:
    # Classes, modules and decorated functions start their children on a later
    # line; they were not affected by the bug and must not be by the fix.
    chunks = _parse(language, name, content)

    first_line = [c.symbol for c in chunks if c.start_line == 1]
    assert first_line == [container]
    assert [c.symbol for c in chunks].count(container) == 1


def test_strict_nesting_includes_the_first_line_but_not_the_same_lines() -> None:
    file = _universal(UniversalConcept.STRUCTURE, "file", "A = 1\nB = 2", 1, 2)
    first = _universal(UniversalConcept.DEFINITION, "A", "A = 1", 1, 1)
    same_line = _universal(UniversalConcept.DEFINITION, "B", "B = 2", 1, 1)

    assert _is_strictly_nested(file, first)
    assert not _is_strictly_nested(first, file)
    # Two statements on one line cover the same lines and can still merge.
    assert not _is_strictly_nested(first, same_line)


def test_greedy_merge_does_not_merge_the_file_chunk_with_its_first_line() -> None:
    content = "A = 1\nB = 2\nC = 3"
    file = _universal(UniversalConcept.STRUCTURE, "file_structure", content, 1, 3)
    a = _universal(UniversalConcept.DEFINITION, "A", "A = 1", 1, 1)
    b = _universal(UniversalConcept.DEFINITION, "B", "B = 2", 2, 2)
    c = _universal(UniversalConcept.DEFINITION, "C", "C = 3", 3, 3)
    parser = _parser(Language.PYTHON)

    merged = parser._greedy_merge_pass([file, a, b, c], _SourceText(content))

    assert [(m.concept, m.name, m.start_line, m.end_line) for m in merged] == [
        (UniversalConcept.STRUCTURE, "file_structure", 1, 3),
        (UniversalConcept.DEFINITION, "A", 1, 3),
    ]


@pytest.mark.parametrize("file_position", [0, 1, 2])
def test_deduplication_puts_the_file_chunk_before_its_definitions(
    file_position: int,
) -> None:
    # The greedy merge sorts by start line only, so with a file chunk and a
    # definition on the same first line it sees the one that comes first. That
    # is always the file chunk: deduplication puts STRUCTURE chunks ahead of
    # definitions whatever order it gets them in, and both sorts are stable.
    file = _universal(
        UniversalConcept.STRUCTURE, "file_structure", "A = 1\nB = 2", 1, 2
    )
    chunks = [
        _universal(UniversalConcept.DEFINITION, "A", "A = 1", 1, 1),
        _universal(UniversalConcept.DEFINITION, "B", "B = 2", 2, 2),
    ]
    chunks.insert(file_position, file)

    deduplicated = deduplicate_chunks(chunks, Language.PYTHON)  # type: ignore[arg-type]

    assert [chunk.name for chunk in deduplicated] == ["file_structure", "A", "B"]  # type: ignore[union-attr]
