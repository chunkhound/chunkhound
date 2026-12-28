import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import ParserFactory

_JS = [
    "function load() {\n  return 1;\n}\n",
    "class Store {\n  load() {\n    return 1;\n  }\n}\n",
    "const save = () => {\n  return 1;\n};\n",
    "const retries = compute(1);\n",
]
_TS_ONLY = [
    "interface User {\n  id: string;\n}\n",
    "type UserId = {\n  id: string;\n};\n",
    "enum Color {\n  Red,\n}\n",
    "abstract class Base {\n  run() {\n    return 1;\n  }\n}\n",
    "declare function open(path: string): void;\n",
]
_CASES = [
    (language, source)
    for language in (Language.JAVASCRIPT, Language.JSX)
    for source in _JS
] + [
    (language, source)
    for language in (Language.TYPESCRIPT, Language.TSX)
    for source in _JS + _TS_ONLY
]
_NAMES = {
    "function load": "load",
    "class Store": "Store",
    "const save": "save",
    "const retries": "retries",
    "interface User": "User",
    "type UserId": "UserId",
    "enum Color": "Color",
    "abstract class Base": "Base",
    "declare function open": "open",
}


@pytest.mark.parametrize(("language", "source"), _CASES)
def test_exported_declaration_is_named_after_what_it_declares(language, source):
    parser = ParserFactory().create_parser(language)

    chunks = parser.parse_content(f"export {source}", "test", FileId(1))

    expected = next(name for head, name in _NAMES.items() if source.startswith(head))
    assert [c.symbol for c in chunks] == [expected]


@pytest.mark.parametrize(
    "source",
    [
        "class Store {\n  load() {\n    return 1;\n  }\n}\n",
        "const save = () => [1];\n",
        "const load = () => ({ a: 1 });\n",
        "const list = [1];\n",
        "const /* doc */ limit = 1;\n",
        "const first = make(), second = [1];\n",
        "const { a } = data, total = 1;\n",
    ],
)
@pytest.mark.parametrize("language", [Language.TYPESCRIPT, Language.TSX])
def test_export_keeps_the_name_and_type_of_the_declaration(language, source):
    parser = ParserFactory().create_parser(language)

    plain = parser.parse_content(source, "test", FileId(1))
    exported = parser.parse_content(f"export {source}", "test", FileId(1))

    assert plain
    assert [(c.symbol, c.chunk_type) for c in exported] == [
        (c.symbol, c.chunk_type) for c in plain
    ]


@pytest.mark.parametrize(
    ("source", "name", "chunk_type"),
    [
        ("declare /* doc */ function open(): void;", "open", ChunkType.FUNCTION),
        ("namespace Utils {}", "Utils", ChunkType.NAMESPACE),
    ],
)
def test_export_only_forms_are_named_and_typed(source, name, chunk_type):
    parser = ParserFactory().create_parser(Language.TYPESCRIPT)

    chunks = parser.parse_content(f"export {source}\n", "test", FileId(1))

    assert [(c.symbol, c.chunk_type) for c in chunks] == [(name, chunk_type)]


def test_exported_declarator_declares_the_variable_kind():
    parser = ParserFactory().create_parser(Language.TYPESCRIPT)

    chunks = parser.parse_content("export const x = make();\n", "test", FileId(1))

    assert [(c.metadata.get("kind"), c.chunk_type) for c in chunks] == [
        ("variable", ChunkType.VARIABLE)
    ]
