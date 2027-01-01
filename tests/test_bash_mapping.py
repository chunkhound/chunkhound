"""Tests for the names and types of Bash chunks."""

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import ParserFactory


def _parse(code: str):
    parser = ParserFactory().create_parser(Language.BASH)
    chunks = parser.parse_content(code, "test.sh", FileId(1))
    return [c for c in chunks if c.chunk_type != ChunkType.NAMESPACE]


@pytest.mark.parametrize(
    ("code", "symbol"),
    [
        ('readonly VERSION="1.2.3"\n', "VERSION"),
        ("declare -r LIMIT=5\n", "LIMIT"),
        ("declare -A PORTS=([web]=80)\n", "PORTS"),
        ("typeset -i count=3\n", "count"),
        ("export API_URL\n", "API_URL"),
    ],
)
def test_declaration_is_a_named_variable(code, symbol):
    chunks = _parse(code)
    assert {(c.symbol, c.chunk_type) for c in chunks} == {(symbol, ChunkType.VARIABLE)}


def test_declaration_with_several_names_is_one_chunk_named_after_the_first():
    chunks = _parse("export A=1 B=2\n")
    assert [(c.symbol, c.chunk_type, c.code) for c in chunks] == [
        ("A", ChunkType.VARIABLE, "export A=1 B=2")
    ]


@pytest.mark.parametrize("code", ["declare -f\n", "declare -p\n", "export -n\n"])
def test_declaration_without_a_name_uses_the_fallback(code):
    chunks = _parse(code)
    assert [(c.symbol, c.chunk_type) for c in chunks] == [
        ("unnamed_definition", ChunkType.VARIABLE)
    ]


def test_local_variable_does_not_swallow_the_next_function():
    code = """deploy() {
  local target=$1
  echo "deploying $target"
}

cleanup() {
  rm -rf /tmp/build
}
"""
    chunks = _parse(code)
    functions = {c.symbol: c for c in chunks if c.chunk_type == ChunkType.FUNCTION}
    assert set(functions) == {"deploy", "cleanup"}
    assert (functions["cleanup"].start_line, functions["cleanup"].end_line) == (6, 8)
    assert [c.symbol for c in chunks if c.chunk_type == ChunkType.VARIABLE] == [
        "target"
    ]


@pytest.mark.parametrize("code", [': "${HOME:=/root}"\n', ":\n", "w\n"])
def test_one_character_command_is_not_an_import(code):
    assert _parse(code) == []


@pytest.mark.parametrize(
    ("code", "symbol"),
    [
        ("source ./lib/common.sh\n", "source_common.sh"),
        (". ./lib/env.sh\n", "source_env.sh"),
    ],
)
def test_source_and_dot_are_imports(code, symbol):
    chunks = _parse(code)
    assert [(c.symbol, c.chunk_type) for c in chunks] == [(symbol, ChunkType.IMPORT)]


def test_import_chunk_leaves_out_a_neighbouring_one_character_command():
    chunks = _parse(': "${HOME:=/root}"\nsource ./lib/common.sh\n')
    assert [(c.symbol, c.chunk_type, c.code) for c in chunks] == [
        ("source_common.sh", ChunkType.IMPORT, "source ./lib/common.sh")
    ]
