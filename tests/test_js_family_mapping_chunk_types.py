import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import ParserFactory


@pytest.mark.skipif(
    not ParserFactory().is_language_available(Language.JAVASCRIPT),
    reason="JavaScript parser not available",
)
def test_js_scalar_declaration_maps_to_variable():
    factory = ParserFactory()
    parser = factory.create_parser(Language.JAVASCRIPT)

    content = "const x = 1;\n"
    chunks = parser.parse_content(content, "test.js", FileId(1))
    assert chunks

    x = next((c for c in chunks if c.symbol == "x"), None)
    assert x is not None
    assert x.metadata.get("kind") == "variable"
    assert x.chunk_type == ChunkType.VARIABLE


@pytest.mark.skipif(
    not ParserFactory().is_language_available(Language.JAVASCRIPT),
    reason="JavaScript parser not available",
)
def test_js_variable_declarator_maps_to_variable_via_node_type():
    factory = ParserFactory()
    parser = factory.create_parser(Language.JAVASCRIPT)

    # This matches the explicit top-level arrow/function declarator query patterns,
    # where `@definition` captures the `variable_declarator` node (not a
    # `lexical_declaration` / `variable_declaration` wrapper).
    content = "const f = () => 1;\n"
    chunks = parser.parse_content(content, "test.js", FileId(1))
    assert chunks

    f = next((c for c in chunks if c.symbol == "f"), None)
    assert f is not None
    assert f.metadata.get("node_type") == "variable_declarator"
    assert f.metadata.get("kind") is None
    assert f.chunk_type == ChunkType.VARIABLE


@pytest.mark.skipif(
    not ParserFactory().is_language_available(Language.JAVASCRIPT),
    reason="JavaScript parser not available",
)
def test_js_object_initializer_still_maps_to_object():
    factory = ParserFactory()
    parser = factory.create_parser(Language.JAVASCRIPT)

    content = "const cfg = { a: 1 };\n"
    chunks = parser.parse_content(content, "test.js", FileId(1))
    assert chunks

    cfg = next((c for c in chunks if c.symbol == "cfg"), None)
    assert cfg is not None
    assert cfg.metadata.get("chunk_type_hint") == "object"
    assert cfg.chunk_type == ChunkType.OBJECT


@pytest.mark.skipif(
    not ParserFactory().is_language_available(Language.JAVASCRIPT),
    reason="JavaScript parser not available",
)
def test_js_class_declaration_maps_to_class():
    factory = ParserFactory()
    parser = factory.create_parser(Language.JAVASCRIPT)

    content = "class Foo {}\n"
    chunks = parser.parse_content(content, "test.js", FileId(1))
    assert chunks

    foo = next((c for c in chunks if c.symbol == "Foo"), None)
    assert foo is not None
    assert foo.metadata.get("node_type") == "class_declaration"
    assert foo.chunk_type == ChunkType.CLASS


@pytest.mark.parametrize(
    "language",
    [Language.JAVASCRIPT, Language.JSX, Language.TYPESCRIPT, Language.TSX],
)
@pytest.mark.parametrize("keyword", ["function*", "async function*"])
def test_generator_function_is_a_named_function(language, keyword):
    code = f"{keyword} watchOrders() {{\n  yield take(ORDER);\n}}"
    chunks = ParserFactory().create_parser(language).parse_content(code, "f", FileId(1))
    assert [(c.symbol, c.chunk_type, c.code) for c in chunks] == [
        ("watchOrders", ChunkType.FUNCTION, code)
    ]


def test_generator_in_vue_script_is_a_named_function():
    code = "<script setup>\nfunction* pages() {\n  yield 1;\n}\n</script>\n"
    parser = ParserFactory().create_parser(Language.VUE)
    chunks = parser.parse_content(code, "List.vue", FileId(1))
    assert ("pages", ChunkType.FUNCTION) in {(c.symbol, c.chunk_type) for c in chunks}
