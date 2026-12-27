"""Contracts for the chunks a Rust file is indexed as."""

import pytest

from chunkhound.core.models import Chunk
from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory
from chunkhound.services.research.shared.import_context import ImportContextService


def _parse(code: str) -> list[Chunk]:
    parser = get_parser_factory().create_parser(Language.RUST)
    return parser.parse_content(code, "lib.rs", FileId(1))


def _asserts(count: int) -> str:
    """Return a function body large enough to get a chunk of its own."""
    return "\n".join(
        f'        assert_eq!(compute_total({i}), {i} * 2, "total of number {i}");'
        for i in range(count)
    )


def test_inline_module_is_a_namespace_and_not_an_import() -> None:
    """`mod tests { ... }` holds code. It brings nothing in from another file."""
    chunks = _parse(
        "use std::fmt;\n\n"
        "pub fn compute_total(n: u32) -> u32 {\n    n * 2\n}\n\n"
        "#[cfg(test)]\nmod tests {\n    use super::*;\n\n"
        f"    #[test]\n    fn doubles_every_number() {{\n{_asserts(20)}\n    }}\n}}\n"
    )

    imports = [c for c in chunks if c.chunk_type == ChunkType.IMPORT]
    assert not [c.symbol for c in imports if "assert_eq!" in c.code]
    module = [c for c in chunks if c.symbol.split("_part")[0] == "tests"]
    assert {c.chunk_type for c in module} == {ChunkType.NAMESPACE}
    assert any(c.symbol.startswith("doubles_every_number") for c in chunks)


def test_research_gets_the_imports_without_the_test_module() -> None:
    """Deep research puts a file's imports in the LLM's context."""
    service = ImportContextService(get_parser_factory())

    imports = service.get_file_imports(
        "src/lib.rs",
        "mod parser;\nuse std::fmt;\n\n"
        "mod tests {\n    use super::*;\n\n    fn helper() {}\n}\n",
    )

    assert sorted(imports) == ["mod parser;", "use std::fmt;", "use super::*;"]


def test_module_declaration_is_an_import() -> None:
    """`mod parser;` names another file, so it can be followed like a `use`."""
    chunks = _parse("mod parser;\n")

    assert [(c.symbol, c.chunk_type) for c in chunks if c.code == "mod parser;"] == [
        ("mod_parser", ChunkType.IMPORT)
    ]


@pytest.mark.parametrize(
    ("code", "symbol", "chunk_type"),
    [
        ('static GREETING: &str = "hello";', "GREETING", ChunkType.VARIABLE),
        ("static mut COUNTER: u32 = 0;", "COUNTER", ChunkType.VARIABLE),
        ("pub union IntOrFloat { i: u32, f: f32 }", "IntOrFloat", ChunkType.CLASS),
    ],
)
def test_item_is_indexed_as_what_it_is(
    code: str, symbol: str, chunk_type: ChunkType
) -> None:
    """A static is a variable and a union is a type, neither is a function."""
    assert (symbol, chunk_type) in [(c.symbol, c.chunk_type) for c in _parse(code)]
