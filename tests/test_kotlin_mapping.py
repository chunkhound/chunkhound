"""Tests for Kotlin language mapping and parsing."""

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory

# Long enough that a declaration is not merged with its neighbours
BODY = "\n".join(f"        step{i}(alpha, beta, gamma, delta)" for i in range(25))


def parse_kotlin(content: str) -> set[tuple[str, ChunkType]]:
    """Parse Kotlin content and return the symbol and type of each chunk."""
    parser = get_parser_factory().create_parser(Language.KOTLIN)
    chunks = parser.parse_content(content, "Test.kt", FileId(1))
    return {(chunk.symbol, chunk.chunk_type) for chunk in chunks}


@pytest.mark.parametrize(
    "header, symbol, chunk_type",
    [
        ("class User(val id: Int)", "User", ChunkType.CLASS),
        ("data class Point(val x: Int)", "Point", ChunkType.CLASS),
        ("object Registry", "Registry", ChunkType.CLASS),
        ("interface Shape", "Shape", ChunkType.INTERFACE),
        ("sealed interface State", "State", ChunkType.INTERFACE),
    ],
)
def test_type_declarations(header, symbol, chunk_type):
    symbols = parse_kotlin(f"{header} {{\n    fun run() {{\n{BODY}\n    }}\n}}\n")
    assert (symbol, chunk_type) in symbols
    assert ("run", ChunkType.FUNCTION) in symbols


def test_enum_class():
    symbols = parse_kotlin(
        'enum class Color(val hex: String) {\n    RED("#f00");\n'
        f"    fun paint() {{\n{BODY}\n    }}\n}}\n"
    )
    assert ("Color", ChunkType.ENUM) in symbols


def test_type_alias():
    symbols = parse_kotlin("typealias Handler = (Int) -> Unit\n")
    assert ("Handler", ChunkType.TYPE_ALIAS) in symbols


def test_secondary_constructor_and_initializer():
    symbols = parse_kotlin(
        "class User(val id: Int) {\n"
        f"    init {{\n{BODY}\n    }}\n"
        f"    constructor(a: Int, b: Int) : this(a) {{\n{BODY}\n    }}\n"
        "}\n"
    )
    assert ("init", ChunkType.CONSTRUCTOR) in symbols
    assert ("User", ChunkType.CONSTRUCTOR) in symbols


@pytest.mark.parametrize("name, symbol", [("", "Companion"), ("Factory ", "Factory")])
def test_companion_object(name, symbol):
    symbols = parse_kotlin(
        f"class User(val id: Int) {{\n    companion object {name}{{\n"
        f"        fun make() {{\n{BODY}\n        }}\n    }}\n}}\n"
    )
    assert (symbol, ChunkType.CLASS) in symbols
    assert ("make", ChunkType.FUNCTION) in symbols
