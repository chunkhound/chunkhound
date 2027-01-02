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


@pytest.mark.parametrize("language", [Language.TYPESCRIPT, Language.TSX])
@pytest.mark.parametrize(
    ("code", "symbol", "chunk_type"),
    [
        ("interface User {\n  id: number;\n}", "User", ChunkType.INTERFACE),
        ('type Role = "admin" | "viewer";', "Role", ChunkType.TYPE_ALIAS),
        (
            "abstract class Store {\n  abstract load(): void;\n}",
            "Store",
            ChunkType.CLASS,
        ),
    ],
)
def test_ts_type_declaration_without_export_is_indexed(
    language, code, symbol, chunk_type
):
    parser = ParserFactory().create_parser(language)

    chunks = parser.parse_content(code, "f", FileId(1))
    assert [(c.symbol, c.chunk_type, c.code) for c in chunks] == [
        (symbol, chunk_type, code)
    ]

    # An exported declaration still gives one chunk, not a second one inside it.
    exported = parser.parse_content(f"export {code}", "f", FileId(1))
    assert [c.code for c in exported] == [f"export {code}"]


@pytest.mark.parametrize("language", [Language.TYPESCRIPT, Language.TSX])
@pytest.mark.parametrize(
    ("code", "symbols"),
    [
        (
            'declare module "pay" {\n  interface Order {\n    id: 1;\n  }\n}',
            ["pay", "Order"],
        ),
        ("declare global {\n  interface Window {\n    app: 1;\n  }\n}", ["Window"]),
        ("namespace Pay {\n  type Id = string;\n}", ["Pay", "Id"]),
        ("declare type Id = string;", ["Id"]),
        ("function f() {\n  type Local = 1;\n  return 1;\n}", ["f"]),
    ],
)
def test_ts_nested_type_declarations(language, code, symbols):
    parser = ParserFactory().create_parser(language)
    chunks = parser.parse_content(code, "types.d.ts", FileId(1))
    assert [c.symbol for c in chunks] == symbols


def test_ts_types_do_not_take_over_the_name_of_the_code_below():
    code = """interface Props {
  label: string;
}
type Size = "s" | "m";
function Button(props: Props) {
  return props.label;
}
"""
    chunks = (
        ParserFactory()
        .create_parser(Language.TSX)
        .parse_content(code, "Button.tsx", FileId(1))
    )
    assert [c.symbol for c in chunks] == ["Props", "Size", "Button"]


def test_ts_abstract_class_merges_with_its_neighbours_like_a_class():
    parser = ParserFactory().create_parser(Language.TYPESCRIPT)

    def parse(head):
        code = f"{head} Store {{}}\nfunction open() {{\n  return 1;\n}}\n"
        chunks = parser.parse_content(code, "store.ts", FileId(1))
        return [
            (c.symbol, c.chunk_type, c.code.removeprefix("abstract ")) for c in chunks
        ]

    assert parse("abstract class") == parse("class")


@pytest.mark.parametrize("language", [Language.TYPESCRIPT, Language.TSX])
@pytest.mark.parametrize(
    ("code", "symbols"),
    [
        ("declare function trackEvent(name: string): void;", ["trackEvent"]),
        ("declare const BUILD_ID: string;", ["BUILD_ID"]),
        ("declare let count: number;", ["count"]),
        ("declare var globalFlag: boolean;", ["globalFlag"]),
        ('declare module "*.svg";', ["*.svg"]),
        (
            "declare namespace App {\n"
            "  function start(): void;\n"
            "  const version: string;\n}",
            ["App", "start", "version"],
        ),
        (
            'declare module "my-lib" {\n'
            '  export function init(): void;\n'
            '  const version: string;\n}',
            ["my-lib", "init", "version"],
        ),
        (
            "declare global {\n  function boot(): void;\n  const env: string;\n}",
            ["boot", "env"],
        ),
    ],
)
def test_ts_ambient_and_namespace_declarations(language, code, symbols):
    parser = ParserFactory().create_parser(language)
    chunks = parser.parse_content(code, "globals.d.ts", FileId(1))
    assert [c.symbol for c in chunks] == symbols
