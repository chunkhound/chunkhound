"""The greedy merge keeps a container apart from a child on its first line.

A small file is one STRUCTURE chunk that holds all of its definitions. When the
first definition started on the file's first line, the greedy merge did not
see it as nested and merged it into the file chunk: the file chunk took the
definition's name and kind, and every later definition was then nested in it
and indexed a second time, as in ``A`` (lines 1-3) and ``B`` (lines 2-3).
"""

from pathlib import Path

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory

THREE_VARIABLES = [
    (Language.PYTHON, "a.py", "A = 1\nB = 2\nC = 3\n", "B = 2"),
    (Language.LUA, "a.lua", "local A = 1\nlocal B = 2\nlocal C = 3\n", "local B = 2"),
    (Language.BASH, "a.sh", "A=1\nB=2\nC=3\n", "B=2"),
]


def _parse(language, name, content):
    parser = get_parser_factory().create_parser(language)
    return parser.parse_content(content, Path(name), FileId(1))


@pytest.mark.parametrize(("language", "name", "content", "second"), THREE_VARIABLES)
def test_file_chunk_keeps_its_own_name_and_kind(language, name, content, second):
    chunks = _parse(language, name, content)

    namespaces = [c for c in chunks if c.chunk_type == ChunkType.NAMESPACE]
    assert len(namespaces) == 1
    assert namespaces[0].start_line == 1
    assert namespaces[0].symbol != "A"


@pytest.mark.parametrize(("language", "name", "content", "second"), THREE_VARIABLES)
def test_definitions_after_the_first_are_indexed_once(language, name, content, second):
    chunks = _parse(language, name, content)

    definitions = [c for c in chunks if c.chunk_type != ChunkType.NAMESPACE]
    assert [c.symbol for c in definitions if second in c.code] == ["A"]
    assert [(c.start_line, c.end_line) for c in definitions] == [(1, 3)]


def test_file_chunk_and_definitions_match_a_file_that_starts_with_an_import():
    # With an import first, the definitions never touched the file chunk; a
    # first line that is a definition now gives the same definition chunks.
    plain = _parse(Language.PYTHON, "a.py", "A = 1\nB = 2\nC = 3\n")
    imported = _parse(Language.PYTHON, "b.py", "import os\nA = 1\nB = 2\nC = 3\n")

    def shape(chunks, offset):
        return [
            (c.chunk_type, c.symbol, c.start_line - offset, c.end_line - offset)
            for c in chunks
            if c.chunk_type not in (ChunkType.NAMESPACE, ChunkType.IMPORT)
        ]

    assert shape(plain, 0) == shape(imported, 1)


def test_class_and_its_methods_are_unchanged():
    content = (
        "class P:\n"
        "    def a(self):\n"
        "        return 1\n"
        "\n"
        "    def b(self):\n"
        "        return 2\n"
    )

    chunks = _parse(Language.PYTHON, "p.py", content)

    assert [(c.symbol, c.start_line, c.end_line) for c in chunks] == [
        ("P", 1, 6),
        ("a", 2, 6),
    ]
