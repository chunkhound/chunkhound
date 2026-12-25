"""Tests for Go language mapping and parsing."""

import pytest

from chunkhound.core.types.common import Language
from chunkhound.parsers.parser_factory import ParserFactory, get_parser_factory
from chunkhound.parsers.universal_engine import UniversalConcept
from chunkhound.services.research.shared.import_resolver import ImportResolverService


@pytest.fixture
def go_definitions():
    """Return the DEFINITION concepts of a Go source, keyed by name."""

    def _definitions(content: str):
        parser = ParserFactory().create_parser(Language.GO)
        ast = parser.engine.parse_to_ast(content)
        concepts = parser.extractor.extract_concept(
            ast.root_node, content.encode(), UniversalConcept.DEFINITION
        )
        return {concept.name: concept for concept in concepts}

    return _definitions


@pytest.mark.parametrize(
    ("signature", "parameters", "return_type"),
    [
        ("Close()", [], None),
        ("Area() float64", [], "float64"),
        ("Get(key string) (string, error)", ["string"], "(string, error)"),
        ("Add(a, b int)", ["int", "int"], None),
        ("Printf(format string, args ...any)", ["string", "...any"], None),
        ("Each(fn func(int) bool) *Store", ["func(int) bool"], "*Store"),
    ],
)
@pytest.mark.parametrize("receiver", ["", "(s *Store) "])
def test_function_and_method_signatures(
    go_definitions, receiver, signature, parameters, return_type
):
    """A method reports its own parameters and result, not its receiver and name."""
    definitions = go_definitions(f"package store\n\nfunc {receiver}{signature} {{}}\n")

    name = signature.split("(")[0]
    definition = definitions[f"Store.{name}" if receiver else name]
    assert definition.metadata["parameters"] == parameters
    assert definition.metadata.get("return_type") == return_type
    assert definition.metadata.get("receiver_type") == ("*Store" if receiver else None)


def test_type_kind_belongs_to_the_named_type(go_definitions):
    """Types that share a type block don't take the kind of their neighbours."""
    definitions = go_definitions(
        """package store

type (
	ID    int
	Alias = string
	Item  struct {
		ID ID
	}
	Reader interface {
		Read() Item
	}
	Table map[ID]struct{ Item Item }
)
"""
    )

    assert {
        name: definition.metadata.get("type_kind")
        for name, definition in definitions.items()
    } == {
        "ID": None,
        "Alias": None,
        "Item": "struct_type",
        "Reader": "interface_type",
        "Table": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "imports",
    [
        'import "fmt"\nimport "app/store"\nimport q "app/queue"',
        'import (\n\t"fmt"\n\n\t"app/store"\n\tq "app/queue"\n)',
        "import (\n\t_ `app/store`\n\t. `app/queue`\n)",
    ],
    ids=["single", "block", "raw-strings"],
)
async def test_imports_resolve_to_project_files(tmp_path, imports):
    """Every import is resolved, whether or not it is written in a block."""
    for package in ("store", "queue"):
        (tmp_path / "app" / package).mkdir(parents=True)
        (tmp_path / "app" / package / f"{package}.go").write_text(
            f"package {package}\n"
        )

    resolver = ImportResolverService(get_parser_factory())
    resolved = await resolver.resolve_imports(
        "main.go", f"package main\n\n{imports}\n\nfunc main() {{}}\n", tmp_path
    )

    assert resolved == [
        tmp_path / "app" / "store" / "store.go",
        tmp_path / "app" / "queue" / "queue.go",
    ]
