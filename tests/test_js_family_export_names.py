import pytest

from chunkhound.core.types.common import FileId, Language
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


@pytest.mark.parametrize("language", [Language.TYPESCRIPT, Language.TSX])
def test_exported_declaration_keeps_its_chunk_type(language):
    parser = ParserFactory().create_parser(language)
    source = "class Store {\n  load() {\n    return 1;\n  }\n}\n"

    plain = parser.parse_content(source, "test", FileId(1))
    exported = parser.parse_content(f"export {source}", "test", FileId(1))

    assert [c.chunk_type for c in exported] == [c.chunk_type for c in plain]
