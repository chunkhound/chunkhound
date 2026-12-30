"""Contract tests for C and C++ function chunks."""

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory

_C_LIKE = [Language.C, Language.CPP, Language.METAL]
_CPP_LIKE = [Language.CPP, Language.METAL]


@pytest.mark.parametrize(
    ("language", "signature", "name", "return_type"),
    [
        *[(lang, "int f(int a)", "f", "int") for lang in _C_LIKE],
        *[(lang, "Node *make_node(int a)", "make_node", "Node*") for lang in _C_LIKE],
        *[(lang, "static char **split(int a)", "split", "char**") for lang in _C_LIKE],
        *[(lang, "const Node &get(int a)", "get", "Node&") for lang in _CPP_LIKE],
        *[(lang, "Node &&take(int a)", "take", "Node&&") for lang in _CPP_LIKE],
    ],
)
def test_function_is_indexed_by_name_whatever_it_returns(
    language: Language, signature: str, name: str, return_type: str
) -> None:
    """A pointer or reference return type must not hide the function."""
    code = f"{signature}\n{{\n    return lookup(a);\n}}\n"
    parser = get_parser_factory().create_parser(language)

    chunks = parser.parse_content(code, "sample", FileId(1))

    functions = [c for c in chunks if c.chunk_type == ChunkType.FUNCTION]
    assert [c.symbol for c in functions] == [name]
    assert functions[0].code == code.strip()
    assert functions[0].metadata["return_type"] == return_type
    assert not [c for c in chunks if c.chunk_type == ChunkType.BLOCK]
