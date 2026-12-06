"""Regression tests: Swift parser lifts async/inheritance facts into metadata."""

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import ParserFactory


def parse_swift(content: str):
    parser = ParserFactory().create_parser(Language.SWIFT)
    return parser.parse_content(content, "test.swift", FileId(1))


def _by_symbol(chunks, name, chunk_type):
    found = [c for c in chunks if name in c.symbol and c.chunk_type == chunk_type]
    assert found, f"No {chunk_type} chunk for {name}: {[c.symbol for c in chunks]}"
    return found[0]


def test_leading_async_function_has_async_metadata():
    chunks = parse_swift(
        "class DataManager {\n"
        "    async func fetchData() -> Data {\n"
        "        return Data()\n"
        "    }\n"
        "}\n"
    )
    func = _by_symbol(chunks, "fetchData", ChunkType.FUNCTION)
    assert func.metadata.get("async") is True


def test_trailing_async_throws_function_has_async_metadata():
    chunks = parse_swift(
        "class Client {\n"
        "    func request() async throws -> Int {\n"
        "        return 1\n"
        "    }\n"
        "}\n"
    )
    func = _by_symbol(chunks, "request", ChunkType.FUNCTION)
    assert func.metadata.get("async") is True
    assert func.metadata.get("throws") is True


def test_sync_function_has_no_async_metadata():
    chunks = parse_swift(
        "class Client {\n    func plain() -> Int {\n        return 1\n    }\n}\n"
    )
    func = _by_symbol(chunks, "plain", ChunkType.FUNCTION)
    assert not func.metadata.get("async")


def test_class_inheritance_metadata():
    chunks = parse_swift(
        'class BaseClass {\n    var name: String = ""\n}\n\n'
        "class DerivedClass: BaseClass {\n    var age: Int = 0\n}\n"
    )
    cls = _by_symbol(chunks, "DerivedClass", ChunkType.CLASS)
    assert cls.metadata.get("inherits") == ["BaseClass"]


def test_class_protocol_conformance_metadata():
    chunks = parse_swift(
        "class Shape: Base, Drawable {\n"
        "    func draw() {\n"
        '        print("Drawing")\n'
        "    }\n"
        "}\n"
    )
    cls = _by_symbol(chunks, "Shape", ChunkType.CLASS)
    assert cls.metadata.get("inherits") == ["Base", "Drawable"]
    assert cls.metadata.get("conforms_to") == ["Base", "Drawable"]


def test_struct_and_protocol_inheritance_metadata():
    chunks = parse_swift(
        "struct Point: Equatable, Hashable {\n"
        "    var x: Int = 0\n    var y: Int = 1\n}\n\n"
        "protocol Shape: Drawable, Sized {\n    func area() -> Int\n}\n"
    )
    struct = _by_symbol(chunks, "Point", ChunkType.CLASS)
    assert struct.metadata.get("conforms_to") == ["Equatable", "Hashable"]
    proto = [c for c in chunks if c.symbol == "protocol Shape"][0]
    assert proto.metadata.get("inherits") == ["Drawable", "Sized"]
