"""Tests for Swift language mapping and parsing."""

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory
from tests.helpers.mapping_helpers import assert_chunk_contains, find_chunk


def parse_swift(content: str):
    """Helper function to parse Swift content."""
    factory = get_parser_factory()
    parser = factory.create_parser(Language.SWIFT)
    return parser.parse_content(content, "test.swift", FileId(1))


class TestSwiftBasicTypes:
    """Test parsing of Swift basic type declarations."""

    def test_captures_class_declaration(self):
        """Test that class declarations are captured as CLASS chunks."""
        content = """
class MyClass {
    var name: String

    func doSomething() {
        print("Hello")
    }
}
"""
        chunks = parse_swift(content)

        class_chunk = assert_chunk_contains(
            chunks, "class MyClass", ChunkType.CLASS, "MyClass"
        )
        assert class_chunk.metadata.get("kind") == "class", (
            f"Expected kind='class', got: {class_chunk.metadata}"
        )
        assert_chunk_contains(
            chunks, "func doSomething()", ChunkType.FUNCTION, "doSomething"
        )

    def test_captures_struct_declaration(self):
        """Test that struct declarations are captured with value type metadata."""
        content = """
struct Point {
    let x: Int
    let y: Int

    func distance() -> Double {
        return sqrt(Double(x * x + y * y))
    }
}
"""
        chunks = parse_swift(content)

        struct_chunk = assert_chunk_contains(
            chunks, "struct Point", ChunkType.CLASS, "Point"
        )
        assert struct_chunk.metadata.get("kind") == "struct", (
            f"Expected kind='struct', got: {struct_chunk.metadata}"
        )
        assert struct_chunk.metadata.get("value_type") is True, (
            f"Struct should be marked as value type, got: {struct_chunk.metadata}"
        )
        assert_chunk_contains(chunks, "func distance()", ChunkType.FUNCTION, "distance")

    def test_captures_protocol_declaration(self):
        """Test that a protocol is an INTERFACE chunk named by the protocol alone."""
        content = """
protocol Drawable {
    func draw()
    var color: String { get }
}
"""
        chunks = parse_swift(content)

        assert_chunk_contains(
            chunks, "protocol Drawable", ChunkType.INTERFACE, "Drawable"
        )

    def test_captures_enum_declaration(self):
        """Test that enum declarations are captured."""
        content = """
enum Direction {
    case north
    case south
    case east
    case west
}
"""
        chunks = parse_swift(content)

        enum_chunk = assert_chunk_contains(
            chunks, "enum Direction", ChunkType.CLASS, "Direction"
        )
        assert enum_chunk.metadata.get("kind") == "enum", (
            f"Expected kind='enum', got: {enum_chunk.metadata}"
        )
        missing_cases = [
            d
            for d in ("north", "south", "east", "west")
            if f"case {d}" not in enum_chunk.code
        ]
        assert not missing_cases, (
            f"Missing enum cases {missing_cases} in: {enum_chunk.code!r}"
        )

    def test_captures_actor_declaration(self):
        """Test that actor declarations are captured with concurrency metadata."""
        content = """
actor BankAccount {
    private var balance: Double = 0

    func deposit(amount: Double) {
        balance += amount
    }
}
"""
        chunks = parse_swift(content)

        actor_chunk = assert_chunk_contains(
            chunks, "actor BankAccount", ChunkType.CLASS, "actor BankAccount"
        )
        assert actor_chunk.metadata.get("kind") == "actor", (
            f"Expected kind='actor', got: {actor_chunk.metadata}"
        )
        assert actor_chunk.metadata.get("concurrency") is True, (
            f"Actor should have concurrency=True, got: {actor_chunk.metadata}"
        )
        assert_chunk_contains(
            chunks, "func deposit(amount: Double)", ChunkType.FUNCTION, "deposit"
        )


class TestSwiftFunctions:
    """Test parsing of Swift functions and methods."""

    def test_captures_function_declaration(self):
        """Test that function declarations are captured as FUNCTION chunks."""
        content = """
func greet(name: String) -> String {
    return "Hello, \\(name)!"
}
"""
        chunks = parse_swift(content)

        func_chunk = assert_chunk_contains(
            chunks, "func greet(name: String)", ChunkType.FUNCTION, "greet"
        )
        assert func_chunk.metadata.get("kind") == "function", (
            f"Expected kind='function', got: {func_chunk.metadata}"
        )

    def test_captures_initializer(self):
        """Test that init methods are captured."""
        content = """
class Person {
    let name: String
    let age: Int

    init(name: String, age: Int) {
        self.name = name
        self.age = age
    }
}
"""
        chunks = parse_swift(content)

        assert_chunk_contains(chunks, "class Person", ChunkType.CLASS, "Person")
        init_chunk = assert_chunk_contains(
            chunks, "init(name: String, age: Int)", ChunkType.CONSTRUCTOR, "init"
        )
        assert init_chunk.metadata.get("kind") == "initializer", (
            f"Expected kind='initializer', got: {init_chunk.metadata}"
        )

    def test_captures_failable_initializer(self):
        """Test that failable initializers (init?) are captured with metadata."""
        content = """
struct Number {
    let value: Int

    init?(string: String) {
        guard let val = Int(string) else {
            return nil
        }
        self.value = val
    }
}
"""
        chunks = parse_swift(content)

        init_chunk = assert_chunk_contains(
            chunks, "init?(string: String)", ChunkType.CONSTRUCTOR, "init?"
        )
        assert init_chunk.metadata.get("kind") == "initializer", (
            f"Expected kind='initializer', got: {init_chunk.metadata}"
        )
        assert init_chunk.metadata.get("failable") is True, (
            f"Failable init should have failable=True, got: {init_chunk.metadata}"
        )

    def test_captures_deinitializer(self):
        """Test that deinit methods are captured."""
        content = """
class ResourceManager {
    var resource: String

    init(resource: String) {
        self.resource = resource
    }

    deinit {
        print("Cleaning up \\(resource)")
        // Make it substantial enough to not be filtered
        let message = "Releasing resource: \\(resource)"
        print(message)
    }
}
"""
        chunks = parse_swift(content)

        # The class is captured as a CLASS chunk whose code carries the deinit body
        class_chunk = find_chunk(chunks, ChunkType.CLASS, "ResourceManager")
        assert "deinit" in class_chunk.code, (
            f"deinit body not captured; code was: {class_chunk.code!r}"
        )

    def test_captures_subscript(self):
        """Test that subscript declarations are captured."""
        content = """
struct Matrix {
    var data: [[Int]]

    subscript(row: Int, column: Int) -> Int {
        get {
            // Make getter substantial
            let value = data[row][column]
            print("Getting value at [\\(row), \\(column)]: \\(value)")
            return value
        }
        set {
            // Make setter substantial
            print("Setting value at [\\(row), \\(column)] to \\(newValue)")
            data[row][column] = newValue
        }
    }
}
"""
        chunks = parse_swift(content)

        # The struct is captured as a CLASS chunk whose code carries the subscript
        class_chunk = find_chunk(chunks, ChunkType.CLASS, "Matrix")
        assert "subscript" in class_chunk.code, (
            f"subscript not captured; code was: {class_chunk.code!r}"
        )

    def test_captures_function_with_generics(self):
        """Test that generic functions are captured with generic parameters."""
        content = """
func swap<T>(a: inout T, b: inout T) {
    let temp = a
    a = b
    b = temp
}
"""
        chunks = parse_swift(content)

        func_chunk = assert_chunk_contains(
            chunks, "func swap<T>(a: inout T, b: inout T)", ChunkType.FUNCTION, "swap"
        )
        assert func_chunk.metadata.get("kind") == "function", (
            f"Expected kind='function', got: {func_chunk.metadata}"
        )


class TestSwiftExtensions:
    """Test parsing of Swift extensions."""

    def test_captures_extension_declaration(self):
        """Test that extensions are captured."""
        content = """
extension String {
    func reversed() -> String {
        return String(self.reversed())
    }
}
"""
        chunks = parse_swift(content)

        ext_chunk = assert_chunk_contains(
            chunks, "extension String", ChunkType.CLASS, "extension String"
        )
        assert ext_chunk.metadata.get("kind") == "extension", (
            f"Expected kind='extension', got: {ext_chunk.metadata}"
        )
        assert_chunk_contains(chunks, "func reversed()", ChunkType.FUNCTION, "reversed")

    def test_captures_extension_with_protocol_conformance(self):
        """Test that extensions with protocol conformance are captured."""
        content = """
protocol Drawable {
    func draw()
}

extension Array: Drawable {
    func draw() {
        print("Drawing array")
    }
}
"""
        chunks = parse_swift(content)

        assert_chunk_contains(
            chunks, "protocol Drawable", ChunkType.INTERFACE, "Drawable"
        )
        ext_chunk = assert_chunk_contains(
            chunks,
            "extension Array: Drawable",
            ChunkType.CLASS,
            "extension Array: Drawable",
        )
        assert ext_chunk.metadata.get("kind") == "extension", (
            f"Expected kind='extension', got: {ext_chunk.metadata}"
        )
        assert ext_chunk.metadata.get("adds_conformance") == ["Drawable"], (
            f"Expected adds_conformance=['Drawable'], got: {ext_chunk.metadata}"
        )

    def test_extension_symbol_includes_protocol(self):
        """Test that extension symbols include protocol conformance in name."""
        content = """
protocol Identifiable {
    var id: String { get }
}

extension String: Identifiable {
    var id: String { return self }
}
"""
        chunks = parse_swift(content)

        # The extension is captured as a CLASS chunk with kind='extension'
        extension_chunks = [
            c for c in chunks
            if c.chunk_type == ChunkType.CLASS and c.metadata.get("kind") == "extension"
        ]
        assert extension_chunks, (
            "Expected a CLASS chunk for 'extension String: Identifiable', got: "
            f"{sorted(c.symbol for c in chunks)}"
        )
        assert "Identifiable" in extension_chunks[0].code, (
            f"protocol conformance not captured; code was: {extension_chunks[0].code!r}"
        )


class TestSwiftAccessModifiers:
    """Test parsing of Swift access modifiers."""

    def test_open_modifier(self):
        """Test that open classes/methods are captured with access metadata."""
        content = """
open class BaseClass {
    open func overridableMethod() {
        print("Can be overridden")
    }
}
"""
        chunks = parse_swift(content)

        # Check for open access modifier in metadata
        class_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        assert class_chunks, "No CLASS chunk captured for 'open class BaseClass'"
        access = class_chunks[0].metadata.get("access")
        assert access == "open", f"Expected access='open', got: {access!r}"

    def test_public_modifier(self):
        """Test that public declarations are captured with access metadata."""
        content = """
public class PublicClass {
    public var name: String = ""

    public func publicMethod() {
        print("Public method")
    }
}
"""
        chunks = parse_swift(content)

        # Check for public access modifier
        class_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        assert class_chunks, "No CLASS chunk captured for 'public class PublicClass'"
        access = class_chunks[0].metadata.get("access")
        assert access == "public", f"Expected access='public', got: {access!r}"

    def test_internal_modifier(self):
        """Test that internal (default) access is handled correctly."""
        content = """
internal class InternalClass {
    internal func internalMethod() {
        print("Internal method")
    }
}
"""
        chunks = parse_swift(content)

        # Should capture the class with its internal access modifier
        class_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        assert class_chunks, (
            "No CLASS chunk captured for 'internal class InternalClass'"
        )
        access = class_chunks[0].metadata.get("access")
        assert access == "internal", f"Expected access='internal', got: {access!r}"

    def test_fileprivate_modifier(self):
        """Test that fileprivate access is captured with metadata."""
        content = """
fileprivate class FilePrivateClass {
    fileprivate func filePrivateMethod() {
        print("File private")
    }
}
"""
        chunks = parse_swift(content)

        # Check for fileprivate access modifier
        class_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        assert class_chunks, (
            "No CLASS chunk captured for 'fileprivate class FilePrivateClass'"
        )
        access = class_chunks[0].metadata.get("access")
        assert access == "fileprivate", (
            f"Expected access='fileprivate', got: {access!r}"
        )

    def test_private_modifier(self):
        """Test that private access is captured with metadata."""
        content = """
private class PrivateClass {
    private func privateMethod() {
        print("Private method")
    }
}
"""
        chunks = parse_swift(content)

        # Check for private access modifier
        class_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        assert class_chunks, "No CLASS chunk captured for 'private class PrivateClass'"
        access = class_chunks[0].metadata.get("access")
        assert access == "private", f"Expected access='private', got: {access!r}"


class TestSwiftAsyncAwait:
    """Test parsing of Swift async/await features."""

    def test_async_function_metadata(self):
        """Test that async functions are captured with async metadata."""
        content = """
class DataManager {
    func fetchData() async -> Data {
        // Simulated async operation
        return Data()
    }
}

class Scheduler {
    func schedule() {
        DispatchQueue.main.async { print("tick") }
    }
}
"""
        chunks = parse_swift(content)

        func_chunks = [c for c in chunks if c.chunk_type == ChunkType.FUNCTION]
        async_flags = {c.symbol: c.metadata.get("async") for c in func_chunks}

        # Only a function declared `async` is flagged, not one that calls `.async`
        assert async_flags == {"fetchData": True, "schedule": None}, (
            f"Expected async=True on fetchData only, got: {async_flags}"
        )

    def test_throwing_function_metadata(self):
        """Test that throwing functions are captured with throws metadata."""
        content = """
func processFile() throws {
    // Implementation that can throw
    throw NSError(domain: "test", code: 1, userInfo: nil)
}
"""
        chunks = parse_swift(content)

        # Find throwing function
        func_chunks = [c for c in chunks if c.chunk_type == ChunkType.FUNCTION]
        assert func_chunks, "No FUNCTION chunk captured for 'func processFile() throws'"
        throwing_funcs = [c for c in func_chunks if c.metadata and c.metadata.get("throws") is True]

        assert throwing_funcs, (
            "throws metadata not captured; metadata was: "
            f"{[c.metadata for c in func_chunks]}"
        )

    def test_async_throws_combination(self):
        """Test that async throws functions are captured correctly."""
        content = """
class NetworkClient {
    func request() async throws -> Response {
        // Async operation that can throw
        return Response()
    }
}
"""
        chunks = parse_swift(content)

        # Should capture the function with both effects
        func_chunks = [c for c in chunks if c.chunk_type == ChunkType.FUNCTION]
        assert [c.symbol for c in func_chunks] == ["request"], (
            f"Expected one FUNCTION chunk named 'request', got: {func_chunks}"
        )
        metadata = func_chunks[0].metadata
        assert metadata.get("async") is True and metadata.get("throws") is True, (
            f"Expected async=True and throws=True, got: {metadata}"
        )


class TestSwiftGenerics:
    """Test parsing of Swift generic types and functions."""

    def test_generic_class_parameters(self):
        """Test that generic class parameters are extracted."""
        content = """
class Container<T> {
    var item: T

    init(item: T) {
        self.item = item
    }
}
"""
        chunks = parse_swift(content)

        class_chunk = assert_chunk_contains(
            chunks, "class Container<T>", ChunkType.CLASS, "Container"
        )
        assert class_chunk.metadata.get("kind") == "class", (
            f"Expected kind='class', got: {class_chunk.metadata}"
        )
        assert_chunk_contains(chunks, "init(item: T)", ChunkType.CONSTRUCTOR, "init")

    def test_generic_function_parameters(self):
        """Test that generic functions with constraints are captured."""
        content = """
func findIndex<T: Equatable>(of value: T, in array: [T]) -> Int? {
    for (index, element) in array.enumerated() {
        if element == value {
            return index
        }
    }
    return nil
}
"""
        chunks = parse_swift(content)

        func_chunk = assert_chunk_contains(
            chunks, "func findIndex<T: Equatable>", ChunkType.FUNCTION, "findIndex"
        )
        assert func_chunk.metadata.get("kind") == "function", (
            f"Expected kind='function', got: {func_chunk.metadata}"
        )

    def test_generic_type_constraints(self):
        """Test that generic type constraints are handled."""
        content = """
class SortedArray<T: Comparable> {
    private var items: [T] = []

    func add(_ item: T) {
        items.append(item)
        items.sort()
    }
}
"""
        chunks = parse_swift(content)

        class_chunk = assert_chunk_contains(
            chunks, "class SortedArray<T: Comparable>", ChunkType.CLASS, "SortedArray"
        )
        assert class_chunk.metadata.get("kind") == "class", (
            f"Expected kind='class', got: {class_chunk.metadata}"
        )
        assert_chunk_contains(chunks, "func add(_ item: T)", ChunkType.FUNCTION, "add")

    def test_multiple_generic_parameters(self):
        """Test that classes with multiple generic parameters are captured."""
        content = """
class Pair<T, U> {
    let first: T
    let second: U

    init(first: T, second: U) {
        self.first = first
        self.second = second
    }
}
"""
        chunks = parse_swift(content)

        class_chunk = assert_chunk_contains(
            chunks, "class Pair<T, U>", ChunkType.CLASS, "Pair"
        )
        assert class_chunk.metadata.get("kind") == "class", (
            f"Expected kind='class', got: {class_chunk.metadata}"
        )
        assert_chunk_contains(
            chunks, "init(first: T, second: U)", ChunkType.CONSTRUCTOR, "init"
        )


class TestSwiftMetadata:
    """Test that Swift metadata is correctly extracted."""

    def test_value_type_metadata(self):
        """Test that structs are marked as value types."""
        content = """
struct ValueType {
    var x: Int
    var y: Int
}
"""
        chunks = parse_swift(content)

        # Find struct chunks
        struct_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS and "ValueType" in c.symbol]
        assert struct_chunks, "No CLASS chunk captured for 'struct ValueType'"
        value_type = struct_chunks[0].metadata.get("value_type")
        assert value_type is True, (
            f"Struct should have value_type=True, got: {value_type!r}"
        )

    def test_reference_type_metadata(self):
        """Test that classes are reference types (no value_type flag)."""
        content = """
class ReferenceType {
    var x: Int = 0
}
"""
        chunks = parse_swift(content)

        # Find class chunks
        class_chunks = [
            c for c in chunks
            if c.chunk_type == ChunkType.CLASS and "ReferenceType" in c.symbol
        ]
        assert class_chunks, (
            "Expected a CLASS chunk named 'ReferenceType', got: "
            f"{sorted(c.symbol for c in chunks)}"
        )
        # Classes should not have value_type=True
        assert class_chunks[0].metadata.get("value_type") is not True, (
            "Class should not have value_type=True"
        )

    def test_concurrency_metadata(self):
        """Test that actors have concurrency metadata."""
        content = """
actor Counter {
    private var count = 0

    func increment() {
        count += 1
    }
}
"""
        chunks = parse_swift(content)

        # Find actor chunks
        actor_chunks = [c for c in chunks if "Counter" in c.symbol]
        assert actor_chunks, "No chunk captured for 'actor Counter'"
        metadata = actor_chunks[0].metadata
        # Should have concurrency marker or kind=actor
        has_concurrency = metadata.get("concurrency") is True or metadata.get("kind") == "actor"
        assert has_concurrency, (
            f"Actor should have concurrency metadata, got: {metadata}"
        )

    def test_protocol_conformance_metadata(self):
        """Test that protocol conformance is extracted in metadata."""
        content = """
protocol Drawable {
    func draw()
}

class Shape: Drawable {
    func draw() {
        print("Drawing")
    }
}
"""
        chunks = parse_swift(content)

        # Find Shape class
        shape_chunks = [c for c in chunks if "Shape" in c.symbol and c.chunk_type == ChunkType.CLASS]
        assert shape_chunks, "No CLASS chunk captured for 'class Shape'"
        metadata = shape_chunks[0].metadata
        # Drawable is declared as a protocol in this file, so it is not a superclass
        assert metadata.get("conforms_to") == ["Drawable"], (
            f"Expected conforms_to == ['Drawable'], got: {metadata}"
        )
        assert "inherits" not in metadata, f"Drawable is not a superclass: {metadata}"

    def test_class_inheritance_metadata(self):
        """Test that class inheritance is extracted in metadata."""
        content = """
class BaseClass {
    var name: String = ""
}

class DerivedClass: BaseClass {
    var age: Int = 0
}
"""
        chunks = parse_swift(content)

        # Find DerivedClass
        derived_chunks = [c for c in chunks if "DerivedClass" in c.symbol and c.chunk_type == ChunkType.CLASS]
        assert derived_chunks, "No CLASS chunk captured for 'class DerivedClass'"
        metadata = derived_chunks[0].metadata
        assert metadata.get("inherits") == ["BaseClass"], (
            f"Expected inherits == ['BaseClass'], got: {metadata}"
        )
        assert "conforms_to" not in metadata, f"BaseClass is not a protocol: {metadata}"

    @pytest.mark.parametrize(
        "declaration, symbol, expected",
        [
            # Neither type is declared in the file: the first is recorded as the
            # superclass, and a later entry can only be a protocol
            (
                "class Shape: Base, Drawable {}",
                "Shape",
                {"inherits": ["Base"], "conforms_to": ["Drawable"]},
            ),
            # Generic and qualified types are recorded as written
            (
                "class Box: Foo<Int>, Module.Proto {}",
                "Box",
                {"inherits": ["Foo<Int>"], "conforms_to": ["Module.Proto"]},
            ),
            (
                "struct Point: Equatable, Hashable {}",
                "Point",
                {"conforms_to": ["Equatable", "Hashable"]},
            ),
            (
                "protocol Sized: Measurable, Module.Proto {}",
                "Sized",
                {"inherits": ["Measurable", "Module.Proto"]},
            ),
        ],
        ids=["class", "generic_and_qualified", "struct", "protocol"],
    )
    def test_inheritance_clause_metadata(self, declaration, symbol, expected):
        """Test that each listed type is recorded under the key for its role."""
        chunks = parse_swift(declaration)

        matching = [c for c in chunks if c.symbol == symbol]
        assert matching, (
            f"Expected a chunk named {symbol!r}, got: {sorted(c.symbol for c in chunks)}"
        )
        metadata = matching[0].metadata
        relations = {
            key: metadata[key] for key in ("inherits", "conforms_to") if key in metadata
        }
        assert relations == expected

    def test_failable_initializer_metadata(self):
        """Test that failable initializers have metadata."""
        content = """
struct SafeNumber {
    let value: Int

    init?(string: String) {
        guard let val = Int(string) else {
            return nil
        }
        self.value = val
    }
}
"""
        chunks = parse_swift(content)

        # Find init? method
        init_chunks = [c for c in chunks if "init?" in c.symbol]
        assert init_chunks, (
            f"Expected a chunk for 'init?', got: {sorted(c.symbol for c in chunks)}"
        )
        assert init_chunks[0].chunk_type == ChunkType.CONSTRUCTOR, (
            f"Expected a CONSTRUCTOR chunk, got: {init_chunks[0].chunk_type}"
        )
        assert init_chunks[0].metadata.get("failable") is True, (
            "Failable init should have failable=True"
        )


class TestSwiftSymbolNames:
    """Test that Swift parser generates correct symbol names."""

    def test_function_symbols_basic(self):
        """Test that function symbols are correctly extracted."""
        content = """
func calculateSum(a: Int, b: Int) -> Int {
    // Make substantial to avoid filtering
    let result = a + b
    print("Sum of \\(a) and \\(b) is \\(result)")
    return result
}

func greet(name: String) {
    // Make substantial to avoid filtering
    let message = "Hello, \\(name)"
    print(message)
    print("Nice to meet you!")
}
"""
        chunks = parse_swift(content)
        symbols = {c.symbol for c in chunks}

        # Should find both functions
        assert "calculateSum" in symbols, f"Expected 'calculateSum' in symbols, got: {sorted(symbols)}"
        assert "greet" in symbols, f"Expected 'greet' in symbols, got: {sorted(symbols)}"

    def test_function_symbols_with_generics(self):
        """Test that a generic function's symbol is its identifier without '<T>'."""
        content = """
func identity<T>(value: T) -> T {
    return value
}
"""
        chunks = parse_swift(content)

        assert_chunk_contains(
            chunks, "func identity<T>(value: T) -> T", ChunkType.FUNCTION, "identity"
        )

    def test_protocol_symbol_has_no_keyword_prefix(self):
        """Test that a protocol's symbol is its name, without the 'protocol' keyword."""
        content = """
protocol Equatable {
    static func == (lhs: Self, rhs: Self) -> Bool
}
"""
        chunks = parse_swift(content)
        symbols = {c.symbol for c in chunks}

        assert "Equatable" in symbols, f"Expected 'Equatable' in symbols, got: {sorted(symbols)}"

    def test_actor_symbols_prefix(self):
        """Test that actor symbols include 'actor' prefix."""
        content = """
actor DataStore {
    private var data: [String: Any] = [:]

    func set(key: String, value: Any) {
        data[key] = value
    }
}
"""
        chunks = parse_swift(content)

        actor_chunk = assert_chunk_contains(
            chunks, "actor DataStore", ChunkType.CLASS, "actor DataStore"
        )
        assert actor_chunk.metadata.get("kind") == "actor", (
            f"Expected kind='actor', got: {actor_chunk.metadata}"
        )

    def test_extension_symbols_with_protocols(self):
        """Test that extension symbols include protocol conformance."""
        content = """
protocol Printable {
    func printDescription()
}

extension Int: Printable {
    func printDescription() {
        print("Number: \\(self)")
    }
}
"""
        chunks = parse_swift(content)

        # Should capture the extension as a CLASS chunk that records its kind
        extension_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        symbols = sorted(c.symbol for c in chunks)
        assert any(c.metadata.get("kind") == "extension" for c in extension_chunks), (
            f"Expected a CLASS chunk with kind='extension', got: {symbols}"
        )
        named = [c for c in extension_chunks if c.symbol == "extension Int: Printable"]
        assert named, (
            f"Expected a CLASS chunk named 'extension Int: Printable', got: {symbols}"
        )
        assert named[0].metadata.get("adds_conformance") == ["Printable"], (
            f"Expected adds_conformance == ['Printable'], got: {named[0].metadata}"
        )


class TestSwiftComments:
    """Test parsing of Swift comments."""

    def test_captures_line_comments(self):
        """Test that single-line comments (//) are captured."""
        content = """
// This is a comment
class MyClass {
    var name: String = ""
}
"""
        chunks = parse_swift(content)

        # QUIRK (#593): the parser absorbs the leading line comment into the
        # enclosing class chunk's code; there is no separate COMMENT chunk.
        class_chunks = [
            c for c in chunks
            if c.chunk_type == ChunkType.CLASS and "This is a comment" in c.code
        ]
        assert class_chunks, (
            "Line comment text not captured in the CLASS chunk; "
            f"chunks were: {[(c.chunk_type, c.symbol, c.code) for c in chunks]}"
        )

    def test_captures_block_comments(self):
        """Test that block comments (/* */) are captured."""
        content = """
/* This is a
   block comment */
class MyClass {
    var name: String = ""
}
"""
        chunks = parse_swift(content)

        # Adjacent leading block comments are absorbed into the enclosing class chunk.
        class_chunk = assert_chunk_contains(
            chunks, "block comment", ChunkType.CLASS, "MyClass"
        )
        assert "/* This is a" in class_chunk.code

    def test_captures_doc_comments(self):
        """Test that documentation comments (///) are captured."""
        content = """
/// This is a documentation comment
/// It can span multiple lines
class MyClass {
    /// Property documentation
    var name: String = ""
}
"""
        chunks = parse_swift(content)

        # Leading doc comments stay attached to the declaration they document.
        class_chunk = assert_chunk_contains(
            chunks, "/// This is a documentation comment", ChunkType.CLASS, "MyClass"
        )
        assert "/// It can span multiple lines" in class_chunk.code
        prop_chunk = find_chunk(chunks, ChunkType.PROPERTY)
        assert "/// Property documentation" in prop_chunk.code, (
            f"Expected property doc comment in PROPERTY chunk, got: {prop_chunk.code!r}"
        )

    def test_captures_standalone_block_and_doc_comments(self):
        """Test standalone block and doc comments emit COMMENT chunks with metadata."""
        content = """
/* Standalone block comment */

class FirstClass {
    var x: Int = 0
}

/// Standalone doc comment

class SecondClass {
    var y: Int = 0
}
"""
        chunks = parse_swift(content)

        comment_chunks = [c for c in chunks if c.chunk_type == ChunkType.COMMENT]
        assert len(comment_chunks) == 2, (
            f"Expected 2 standalone COMMENT chunks, got: {comment_chunks}"
        )
        block_chunk, doc_chunk = comment_chunks
        assert block_chunk.code == "/* Standalone block comment */"
        assert block_chunk.metadata.get("comment_type") == "block"
        assert doc_chunk.code == "/// Standalone doc comment"
        assert doc_chunk.metadata.get("comment_type") == "doc"
        assert doc_chunk.metadata.get("is_doc_comment") is True


class TestSwiftImports:
    """Test parsing of Swift import statements."""

    def test_captures_module_imports(self):
        """Test that import statements are captured."""
        content = """
import Foundation
import UIKit

class MyClass {
    var name: String = ""
}
"""
        chunks = parse_swift(content)

        # Adjacent imports are merged into a single IMPORT chunk that keeps the
        # first module in metadata; every import line must survive in its code.
        import_chunks = [c for c in chunks if c.chunk_type == ChunkType.IMPORT]
        assert import_chunks, (
            "No IMPORT chunk captured for 'import Foundation' / 'import UIKit'; "
            f"chunk types were: {sorted({str(c.chunk_type) for c in chunks})}"
        )
        module = import_chunks[0].metadata.get("module")
        assert module == "Foundation", f"Expected module='Foundation', got: {module!r}"
        assert "import Foundation" in import_chunks[0].code
        assert "import UIKit" in import_chunks[0].code

    def test_import_metadata(self):
        """Test that import metadata is extracted."""
        content = """
import Foundation
import class UIKit.UIView

struct MyStruct {
    var data: Data?
}
"""
        chunks = parse_swift(content)

        # Adjacent imports merge into one IMPORT chunk keeping the first module.
        import_chunks = [c for c in chunks if c.chunk_type == ChunkType.IMPORT]
        assert import_chunks, (
            "No IMPORT chunk captured for 'import Foundation'; "
            f"chunk types were: {sorted({str(c.chunk_type) for c in chunks})}"
        )
        module = import_chunks[0].metadata.get("module")
        assert module == "Foundation", f"Expected module='Foundation', got: {module!r}"
        assert "import class UIKit.UIView" in import_chunks[0].code, (
            f"second import line not captured; code was: {import_chunks[0].code!r}"
        )


class TestSwiftProperties:
    """Test parsing of Swift properties."""

    def test_captures_property_declarations(self):
        """Test that property declarations are captured."""
        content = """
class Person {
    var name: String
    let age: Int
    private var email: String?

    init(name: String, age: Int) {
        self.name = name
        self.age = age
    }
}
"""
        chunks = parse_swift(content)

        # Should capture the class and its stored properties
        class_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        symbols = sorted(c.symbol for c in chunks)
        assert any(c.symbol == "Person" for c in class_chunks), (
            f"Expected a CLASS chunk named 'Person', got: {symbols}"
        )
        property_chunks = [c for c in chunks if c.chunk_type == ChunkType.PROPERTY]
        assert property_chunks, (
            "No PROPERTY chunk captured for 'var name' / 'let age' / "
            "'private var email'; chunk types were: "
            f"{sorted({str(c.chunk_type) for c in chunks})}"
        )
        assert any("email" in c.code for c in property_chunks), (
            "private var email not captured; property code was: "
            f"{[c.code for c in property_chunks]}"
        )

    def test_computed_properties(self):
        """Test that computed properties are handled."""
        content = """
struct Rectangle {
    var width: Double
    var height: Double

    var area: Double {
        return width * height
    }

    var perimeter: Double {
        get {
            return 2 * (width + height)
        }
    }
}
"""
        chunks = parse_swift(content)

        # Should capture the struct and its computed properties
        class_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        symbols = sorted(c.symbol for c in chunks)
        assert any(c.symbol == "Rectangle" for c in class_chunks), (
            f"Expected a CLASS chunk named 'Rectangle', got: {symbols}"
        )
        property_chunks = [c for c in chunks if c.chunk_type == ChunkType.PROPERTY]
        assert property_chunks, (
            "No PROPERTY chunk captured for 'var area' / 'var perimeter'; "
            f"chunk types were: {sorted({str(c.chunk_type) for c in chunks})}"
        )
        assert any("var area" in c.code and "var perimeter" in c.code
                   for c in property_chunks), (
            "computed properties not captured; property code was: "
            f"{[c.code for c in property_chunks]}"
        )


class TestSwiftModernFeatures:
    """Test parsing of modern Swift features."""

    def test_swiftui_view_parsing(self):
        """Test that SwiftUI View protocols are parsed correctly."""
        content = """
import SwiftUI

struct ContentView: View {
    @State private var count = 0

    var body: some View {
        VStack {
            Text("Count: \\(count)")
            Button("Increment") {
                count += 1
            }
        }
    }
}
"""
        chunks = parse_swift(content)

        import_chunk = find_chunk(chunks, ChunkType.IMPORT, "import SwiftUI")
        assert import_chunk.metadata.get("module") == "SwiftUI"
        view_chunk = assert_chunk_contains(
            chunks, "struct ContentView: View", ChunkType.CLASS, "ContentView"
        )
        assert view_chunk.metadata.get("kind") == "struct"
        assert view_chunk.metadata.get("value_type") is True
        assert view_chunk.metadata.get("conforms_to") == ["View"]
        prop_chunk = find_chunk(chunks, ChunkType.PROPERTY)
        assert "@State private var count = 0" in prop_chunk.code
        assert "var body: some View" in prop_chunk.code

    def test_property_wrappers(self):
        """Test that property wrappers like @State are handled."""
        content = """
struct MyView {
    @State private var isShowing = false
    @Published var data: [String] = []
    @ObservedObject var viewModel: ViewModel
}
"""
        chunks = parse_swift(content)

        # Should capture the wrapped properties with their attributes intact
        property_chunks = [c for c in chunks if c.chunk_type == ChunkType.PROPERTY]
        assert property_chunks, (
            "No PROPERTY chunk captured for '@State' / '@Published'; "
            f"chunk types were: {sorted({str(c.chunk_type) for c in chunks})}"
        )
        assert any("@State" in c.code and "@Published" in c.code
                   for c in property_chunks), (
            "property wrapper attributes not captured; property code was: "
            f"{[c.code for c in property_chunks]}"
        )

    def test_result_builder(self):
        """Test that result builders like @ViewBuilder are handled."""
        content = """
struct CustomContainer {
    @ViewBuilder
    func buildContent() -> some View {
        Text("Hello")
        Text("World")
    }
}
"""
        chunks = parse_swift(content)

        # Should capture the @ViewBuilder-annotated function
        func_chunks = [c for c in chunks if c.chunk_type == ChunkType.FUNCTION]
        symbols = sorted(c.symbol for c in chunks)
        assert any(c.symbol == "buildContent" for c in func_chunks), (
            f"Expected a FUNCTION chunk named 'buildContent', got: {symbols}"
        )


class TestSwiftComplexFile:
    """Test parsing of complex Swift files with multiple constructs."""

    def test_parses_complete_class_file(self):
        """Test parsing a complete Swift class with multiple features."""
        content = """
import Foundation

class Person {
    var name: String
    private(set) var age: Int

    init(name: String, age: Int) {
        self.name = name
        self.age = age
    }

    func greet() {
        print("Hello, I'm \\(name)")
    }

    func celebrateBirthday() {
        age += 1
    }
}

extension Person: CustomStringConvertible {
    var description: String {
        return "Person(name: \\(name), age: \\(age))"
    }
}
"""
        chunks = parse_swift(content)

        import_chunk = find_chunk(chunks, ChunkType.IMPORT, "import Foundation")
        assert import_chunk.metadata.get("module") == "Foundation"

        person_chunk = assert_chunk_contains(
            chunks, "class Person", ChunkType.CLASS, "Person"
        )
        assert person_chunk.metadata.get("kind") == "class"

        assert_chunk_contains(
            chunks, "init(name: String, age: Int)", ChunkType.CONSTRUCTOR, "init"
        )
        greet_chunk = assert_chunk_contains(
            chunks, "func greet()", ChunkType.FUNCTION, "greet"
        )
        assert "func celebrateBirthday()" in greet_chunk.code

        ext_chunk = assert_chunk_contains(
            chunks,
            "extension Person: CustomStringConvertible",
            ChunkType.CLASS,
            "extension Person: CustomStringConvertible",
        )
        assert ext_chunk.metadata.get("kind") == "extension"
        assert ext_chunk.metadata.get("adds_conformance") == [
            "CustomStringConvertible"
        ]

        prop_chunks = [c for c in chunks if c.chunk_type == ChunkType.PROPERTY]
        assert any(
            "var name: String" in c.code and "private(set) var age: Int" in c.code
            for c in prop_chunks
        ), f"Expected stored properties, got: {[c.code for c in prop_chunks]}"
        assert any(
            "var description: String" in c.code for c in prop_chunks
        ), f"Expected description property, got: {[c.code for c in prop_chunks]}"

    def test_swift_realistic_module(self):
        """Test parsing a realistic Swift module with multiple advanced features."""
        content = """
import Foundation

/// Error types for network operations
enum NetworkError: Error {
    case invalidURL
    case noData
    case decodingError
    case serverError(Int)
}

/// Protocol for data fetching
protocol DataFetcher {
    func fetch<T: Decodable>(from url: URL) async throws -> T
}

/// Network client for API calls
class NetworkClient: DataFetcher {
    private let session: URLSession
    private var cache: [String: Any] = [:]

    init(configuration: URLSessionConfiguration = .default) {
        self.session = URLSession(configuration: configuration)
    }

    /// Fetch data from URL with generic decoding
    func fetch<T: Decodable>(from url: URL) async throws -> T {
        let (data, response) = try await session.data(from: url)

        guard let httpResponse = response as? HTTPURLResponse else {
            throw NetworkError.noData
        }

        guard (200...299).contains(httpResponse.statusCode) else {
            throw NetworkError.serverError(httpResponse.statusCode)
        }

        do {
            let decoder = JSONDecoder()
            return try decoder.decode(T.self, from: data)
        } catch {
            throw NetworkError.decodingError
        }
    }

    /// Cache response for key
    private func cacheResponse(_ response: Any, for key: String) {
        cache[key] = response
    }
}

/// Extension for URL validation
extension URL {
    var isValid: Bool {
        return scheme != nil && host != nil
    }
}

/// Generic result type
enum Result<Success, Failure: Error> {
    case success(Success)
    case failure(Failure)

    var isSuccess: Bool {
        switch self {
        case .success:
            return true
        case .failure:
            return false
        }
    }
}

/// Actor for thread-safe counter
actor Counter {
    private var value = 0

    func increment() -> Int {
        value += 1
        return value
    }

    func decrement() -> Int {
        value -= 1
        return value
    }

    func reset() {
        value = 0
    }
}
"""
        chunks = parse_swift(content)

        # Each named construct must be its own chunk carrying its declaration text
        assert_chunk_contains(
            chunks, "class NetworkClient", ChunkType.CLASS, "NetworkClient"
        )

        # Swift maps a protocol to a FUNCTION chunk whose symbol keeps the
        # "protocol " keyword (tracked in #630). Match on the declaration text
        # alone: pinning the chunk type or the symbol here would make a fix to
        # either of them fail this test.
        protocol_chunks = [c for c in chunks if "protocol DataFetcher" in c.code]
        assert len(protocol_chunks) == 1, (
            "Expected exactly one chunk carrying the DataFetcher protocol, got: "
            f"{sorted((str(c.chunk_type), c.symbol) for c in chunks)}"
        )
        assert "func fetch" in protocol_chunks[0].code, (
            f"DataFetcher requirements not captured; "
            f"code was: {protocol_chunks[0].code!r}"
        )

        assert_chunk_contains(
            chunks, "enum NetworkError", ChunkType.CLASS, "NetworkError"
        )
        assert_chunk_contains(chunks, "enum Result", ChunkType.CLASS, "Result")
        assert_chunk_contains(chunks, "actor Counter", ChunkType.CLASS, "actor Counter")
        assert_chunk_contains(chunks, "extension URL", ChunkType.CLASS, "extension URL")


class TestSwiftSymbols:
    """Test that declarations are found under the name they are written with."""

    @pytest.mark.parametrize(
        ("code", "chunk_type", "symbol"),
        [
            ("let limit = 5", ChunkType.PROPERTY, "limit"),
            ("var area: Double { width * height }", ChunkType.PROPERTY, "area"),
            ("@State private var isOn = false", ChunkType.PROPERTY, "isOn"),
            ("var (width, height) = size", ChunkType.PROPERTY, "(width, height)"),
            ("static func == (a: P, b: P) -> Bool { true }", ChunkType.FUNCTION, "=="),
            ("static func <+> (a: P, b: P) -> P { a }", ChunkType.FUNCTION, "<+>"),
            (
                "subscript(row: Int, column name: [String]) -> Int { 0 }",
                ChunkType.FUNCTION,
                "subscript(Int, [String])",
            ),
            (
                "typealias Handler = (Int) -> Void",
                ChunkType.TYPE_ALIAS,
                "Handler",
            ),
        ],
    )
    def test_member_symbol(self, code, chunk_type, symbol):
        """Test that a member gets its own name instead of a placeholder."""
        chunks = parse_swift(f"struct P {{\n    {code}\n}}\n")

        assert_chunk_contains(chunks, code, chunk_type, symbol)

    def test_generic_parameters_are_metadata(self):
        """Test that generic parameters are recorded, with or without constraint."""
        chunks = parse_swift(
            "class Cache<Key: Hashable, Value> {\n"
            "    func map<T>(_ f: (Value) -> T) {}\n"
            "}\n"
        )

        cache = find_chunk(chunks, ChunkType.CLASS, "Cache")
        assert cache.metadata["generic_parameters"] == ["Key", "Value"]
        method = find_chunk(chunks, ChunkType.FUNCTION, "map")
        assert method.metadata["generic_parameters"] == ["T"]

    @pytest.mark.parametrize(
        ("parameters", "symbol"),
        [
            ("indices: Int...", "subscript(Int...)"),
            ("value: inout Int", "subscript(inout Int)"),
        ],
    )
    def test_subscript_symbol_keeps_parameter_modifiers(self, parameters, symbol):
        """Test that overloads differing only in a modifier get their own symbol."""
        member = f"subscript({parameters}) -> Int {{ 0 }}"

        chunks = parse_swift(f"struct P {{\n    {member}\n}}\n")

        find_chunk(chunks, ChunkType.FUNCTION, symbol)

    def test_protocol_subscript_requirement_is_not_a_function(self):
        """Test that a requirement without a body is only part of its protocol."""
        chunks = parse_swift(
            "protocol Table {\n    subscript(index: Int) -> String { get set }\n}\n"
        )

        assert [c.symbol for c in chunks] == ["Table"]

    def test_primary_associated_types_are_metadata(self):
        """Test that a protocol records its generic parameters like a class does."""
        chunks = parse_swift(
            "protocol Store<Element> {\n    associatedtype Element\n}\n"
        )

        store = find_chunk(chunks, symbol="Store")
        assert store.metadata["generic_parameters"] == ["Element"]

    def test_typed_throws_is_throwing(self):
        """Test that `throws(E)` counts although the grammar cannot parse it."""
        chunks = parse_swift("func risky() throws(MyError) {\n    try run()\n}\n")

        assert find_chunk(chunks, symbol="risky").metadata["throws"] is True

    def test_throws_is_read_from_the_signature(self):
        """Test that the word in a function's body does not make it throwing."""
        chunks = parse_swift(
            'func safe() {\n    log("never throws")\n}\n'
            "\n\n\n\n\n\n"
            "func risky() throws {\n    try run()\n}\n"
        )

        assert "throws" not in find_chunk(chunks, symbol="safe").metadata
        assert find_chunk(chunks, symbol="risky").metadata["throws"] is True

    def test_constants_of_one_declaration(self):
        """Test that every constant has its own type and its whole value."""
        chunks = parse_swift('let a = 1, b: Int = max(2, 3), c = "x" + "y"\n')

        assert find_chunk(chunks, symbol="a").metadata["constants"] == [
            {"name": "a", "value": "1"},
            {"name": "b", "value": "max(2, 3)", "type": "Int"},
            {"name": "c", "value": '"x" + "y"'},
        ]


class TestSwiftTopLevelCode:
    """main.swift, scripts and Package.swift have code outside any declaration."""

    def test_top_level_code_is_indexed(self):
        """Test that no line of a script is missing from the index."""
        content = """import Vapor

let app = try await Application.make(.detect())
app.serverConfiguration.port = 8080
app.get("users", ":id") { req async throws -> User in
    try await User.find(req.parameters.get("id"), on: req.db)
}
guard let path = CommandLine.arguments.last else { exit(1) }
if app.environment == .development { seed() }
for name in names { register(name) }
while queue.isBusy { wait() }
repeat { poll() } while !queue.isDone
switch mode {
case .once: runOnce()
default: runForever()
}
do { try migrate() } catch { print(error) }
defer { cleanup() }
await warmUp()
#registerPlugins
try await app.execute()
"""
        indexed = "\n".join(c.code for c in parse_swift(content))

        missing = [line for line in content.splitlines() if line not in indexed]
        assert missing == []

    @pytest.mark.parametrize(
        ("statement", "symbol"),
        [
            ('app.get("users") { _ in "OK" }', "app.get"),
            ("try await app.execute()", "app.execute"),
            ("app.server.port = 8080", "app.server.port"),
            ("_ = try connect()", "connect"),
            ('#Preview("Dark") {\n    ContentView()\n}', "#Preview"),
            ("if isDebug {\n    seed()\n}", "statement_line_3"),
        ],
    )
    def test_statement_symbol(self, statement, symbol):
        """Test that a statement is named by what it calls or assigns to."""
        chunks = parse_swift(f"import App\n\n{statement}\n")

        assert_chunk_contains(chunks, statement, ChunkType.BLOCK, symbol)

    def test_nested_function_is_not_indexed_twice(self):
        """Test that a function in a top-level statement is only its own chunk."""
        chunks = parse_swift(
            "if isDebug {\n"
            "    func seed() {\n"
            '        print("inside the function")\n'
            "    }\n"
            "    seed()\n"
            "}\n"
        )

        assert_chunk_contains(chunks, "func seed()", ChunkType.FUNCTION, "seed")
        indexed = "\n".join(c.code for c in chunks)
        assert indexed.count("inside the function") == 1

    def test_macro_declaration(self):
        """Test that a macro is found under its own name."""
        chunks = parse_swift(
            "@freestanding(expression)\n"
            "public macro stringify<T>(_ value: T) -> (T, String) =\n"
            '    #externalMacro(module: "Macros", type: "StringifyMacro")\n'
        )

        macro = assert_chunk_contains(
            chunks, "macro stringify", ChunkType.MACRO, "stringify"
        )
        assert "StringifyMacro" in macro.code
