"""Tests for C# language mapping and parsing."""

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory
from tests.helpers.mapping_helpers import find_chunk


def parse_csharp(content: str):
    """Helper function to parse C# content."""
    factory = get_parser_factory()
    parser = factory.create_parser(Language.CSHARP)
    return parser.parse_content(content, "test.cs", FileId(1))


def _chunk_types(chunks):
    """Chunk types present, for failure diagnostics."""
    return sorted({str(c.chunk_type) for c in chunks})


def _code_of(chunks, chunk_type):
    """Code of every chunk of one type; short neighbours can share a chunk."""
    return "\n".join(c.code for c in chunks if c.chunk_type == chunk_type)


class TestCSharpClassParsing:
    """Test parsing of C# class declarations."""

    def test_captures_class_declaration(self):
        """Test that class declarations are captured as CLASS chunks."""
        content = """
public class MyClass {
    private string name;

    public void DoSomething() {
        Console.WriteLine("Hello");
    }
}
"""
        chunks = parse_csharp(content)
        class_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        symbols = {c.symbol for c in chunks}

        assert len(class_chunks) > 0, "Should capture class declaration as CLASS chunk"
        assert "MyClass" in symbols, \
            f"Expected 'MyClass' in symbols, got: {sorted(symbols)}"

    def test_captures_generic_class(self):
        """Test that generic class declarations are captured."""
        content = """
public class Box<T> {
    private T value;

    public void SetValue(T value) {
        this.value = value;
    }

    public T GetValue() {
        return value;
    }
}
"""
        chunks = parse_csharp(content)
        assert "class Box<T>" in find_chunk(chunks, ChunkType.CLASS, "Box").code

    def test_captures_nested_class(self):
        """Test that nested/inner classes are captured."""
        content = """
public class OuterClass {
    private string outerField;

    public class InnerClass {
        private string innerField;

        public void InnerMethod() {
            Console.WriteLine("Inner method");
        }
    }
}
"""
        chunks = parse_csharp(content)
        outer = find_chunk(chunks, ChunkType.CLASS, "OuterClass")
        inner = find_chunk(chunks, ChunkType.CLASS, "InnerClass")
        assert outer.start_line < inner.start_line <= inner.end_line < outer.end_line, (
            f"InnerClass (lines {inner.start_line}-{inner.end_line}) is not inside "
            f"OuterClass (lines {outer.start_line}-{outer.end_line})"
        )


class TestCSharpInterfaceParsing:
    """Test parsing of C# interface declarations."""

    def test_captures_interface_declaration(self):
        """Test that interface declarations are captured."""
        content = """
public interface IMyInterface {
    void Method1();
    int Method2(string param);
}
"""
        chunks = parse_csharp(content)
        interface = find_chunk(chunks, ChunkType.INTERFACE, "IMyInterface")
        assert "public interface IMyInterface" in interface.code

    def test_captures_interface_with_default_method(self):
        """Test that interfaces with default methods are captured (C# 8.0+)."""
        content = """
public interface IMyInterface {
    void AbstractMethod();

    void DefaultMethod() {
        Console.WriteLine("Default implementation");
    }

    static void StaticMethod() {
        Console.WriteLine("Static method in interface");
    }
}
"""
        chunks = parse_csharp(content)
        find_chunk(chunks, ChunkType.INTERFACE, "IMyInterface")
        method_code = _code_of(chunks, ChunkType.METHOD)
        assert "void DefaultMethod() {" in method_code, (
            f"Default method not in a METHOD chunk; method code was: {method_code!r}"
        )


class TestCSharpStructParsing:
    """Test parsing of C# struct declarations."""

    def test_captures_struct_declaration(self):
        """Test that struct declarations are captured."""
        content = """
public struct Point {
    public int X { get; set; }
    public int Y { get; set; }

    public Point(int x, int y) {
        X = x;
        Y = y;
    }
}
"""
        chunks = parse_csharp(content)
        struct = find_chunk(chunks, ChunkType.CLASS, "Point")
        assert "public struct Point" in struct.code

    def test_captures_struct_with_methods(self):
        """Test that structs with methods and constructors are captured."""
        content = """
public struct Vector {
    public double X;
    public double Y;

    public Vector(double x, double y) {
        X = x;
        Y = y;
    }

    public double Magnitude() {
        return Math.Sqrt(X * X + Y * Y);
    }

    public override string ToString() {
        return $"({X}, {Y})";
    }
}
"""
        chunks = parse_csharp(content)
        find_chunk(chunks, ChunkType.CLASS, "Vector")
        constructor = find_chunk(chunks, ChunkType.CONSTRUCTOR, "Vector")
        assert "public Vector(double x, double y)" in constructor.code
        method = find_chunk(chunks, ChunkType.METHOD, "Magnitude")
        assert "public double Magnitude()" in method.code


class TestCSharpEnumParsing:
    """Test parsing of C# enum declarations."""

    def test_captures_enum_declaration(self):
        """Test that enum declarations are captured."""
        content = """
public enum Status {
    Active, Inactive, Pending
}
"""
        chunks = parse_csharp(content)
        enum_code = find_chunk(chunks, ChunkType.ENUM, "Status").code
        assert "Active, Inactive, Pending" in enum_code, (
            f"Enum members not captured; code was: {enum_code!r}"
        )

    def test_captures_enum_with_values(self):
        """Test that enums with explicit values are captured."""
        content = """
public enum Priority : int {
    Low = 1,
    Medium = 2,
    High = 3,
    Critical = 4
}
"""
        chunks = parse_csharp(content)
        enum_code = find_chunk(chunks, ChunkType.ENUM, "Priority").code
        for member in ("Low = 1", "Medium = 2", "High = 3", "Critical = 4"):
            assert member in enum_code, (
                f"Enum member {member!r} not captured; code was: {enum_code!r}"
            )


class TestCSharpRecordParsing:
    """Test parsing of C# record declarations (C# 9.0+)."""

    def test_captures_record_declaration(self):
        """Test that record declarations are captured."""
        content = """
public record Person(string FirstName, string LastName, int Age);
"""
        chunks = parse_csharp(content)
        record_code = find_chunk(chunks, ChunkType.CLASS, "Person").code
        assert "public record Person(string FirstName, string LastName, int Age)" in (
            record_code
        )

    def test_captures_record_struct(self):
        """Test that record structs are captured (C# 10.0+)."""
        content = """
public record struct Point3D(double X, double Y, double Z) {
    public double DistanceFromOrigin() {
        return Math.Sqrt(X * X + Y * Y + Z * Z);
    }
}
"""
        chunks = parse_csharp(content)
        record = find_chunk(chunks, ChunkType.CLASS, "Point3D")
        assert "record struct Point3D(double X, double Y, double Z)" in record.code
        method = find_chunk(chunks, ChunkType.METHOD, "DistanceFromOrigin")
        assert "public double DistanceFromOrigin()" in method.code


class TestCSharpMethodParsing:
    """Test parsing of C# methods and constructors."""

    def test_captures_instance_method(self):
        """Test that classes with instance methods are captured."""
        content = """
public class MyClass {
    // Making implementation substantial to prevent filtering
    public void InstanceMethod() {
        int x = 1;
        int y = 2;
        int z = x + y;
        int result = 0;
        for (int i = 0; i < 10; i++) {
            result += i;
        }
        Console.WriteLine(z + result);
    }
}
"""
        chunks = parse_csharp(content)
        method = find_chunk(chunks, ChunkType.METHOD, "InstanceMethod")
        assert "public void InstanceMethod()" in method.code

    def test_captures_static_method(self):
        """Test that classes with static methods are captured."""
        content = """
public class MyClass {
    // Making method substantial to prevent filtering
    public static void StaticMethod() {
        int x = 1;
        int y = 2;
        int z = x + y;
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            sum += i * 2;
        }
        Console.WriteLine(z + sum);
    }
}
"""
        chunks = parse_csharp(content)
        method = find_chunk(chunks, ChunkType.METHOD, "StaticMethod")
        assert "public static void StaticMethod()" in method.code

    def test_captures_constructor(self):
        """Test that constructors are captured."""
        content = """
public class MyClass {
    private string name;

    public MyClass(string name) {
        this.name = name;
    }
}
"""
        chunks = parse_csharp(content)
        constructor = find_chunk(chunks, ChunkType.CONSTRUCTOR, "MyClass")
        assert "public MyClass(string name)" in constructor.code

    def test_captures_destructor(self):
        """Test that destructors are captured."""
        content = """
public class MyClass {
    ~MyClass() {
        // Cleanup resources
        Console.WriteLine("Destructor called");
    }
}
"""
        chunks = parse_csharp(content)
        destructor = find_chunk(chunks, ChunkType.METHOD, "~MyClass")
        assert 'Console.WriteLine("Destructor called");' in destructor.code

    def test_captures_method_overloading(self):
        """Test that classes with overloaded methods are captured."""
        content = """
public class Calculator {
    // Making methods substantial to prevent filtering
    public int Add(int a, int b) {
        int result = a + b;
        for (int i = 0; i < 5; i++) {
            result += i;
        }
        return result;
    }

    public double Add(double a, double b) {
        double result = a + b;
        for (int i = 0; i < 5; i++) {
            result += i * 0.5;
        }
        return result;
    }

    public int Add(int a, int b, int c) {
        int result = a + b + c;
        for (int i = 0; i < 5; i++) {
            result += i * 2;
        }
        return result;
    }
}
"""
        chunks = parse_csharp(content)
        overloads = [
            c.code for c in chunks
            if c.chunk_type == ChunkType.METHOD and c.symbol == "Add"
        ]
        assert len(overloads) == 3, (
            f"Expected three METHOD chunks named 'Add', got: {overloads}"
        )
        for signature in (
            "public int Add(int a, int b)",
            "public double Add(double a, double b)",
            "public int Add(int a, int b, int c)",
        ):
            assert any(signature in code for code in overloads), (
                f"Overload {signature!r} not captured; method code was: {overloads}"
            )


class TestCSharpPropertyParsing:
    """Test parsing of C# properties."""

    def test_captures_auto_property(self):
        """Test that auto-implemented properties are captured."""
        content = """
public class MyClass {
    public string Name { get; set; }
    public int Age { get; set; }
    public bool IsActive { get; set; } = true;
}
"""
        chunks = parse_csharp(content)
        find_chunk(chunks, ChunkType.PROPERTY, "Name")
        property_code = _code_of(chunks, ChunkType.PROPERTY)
        for declaration in (
            "public string Name { get; set; }",
            "public int Age { get; set; }",
            "public bool IsActive { get; set; } = true;",
        ):
            assert declaration in property_code, (
                f"{declaration!r} not in a PROPERTY chunk; code was: {property_code!r}"
            )

    def test_captures_expression_bodied_property(self):
        """Test that expression-bodied properties are captured."""
        content = """
public class MyClass {
    private string firstName;
    private string lastName;

    public string FullName => $"{firstName} {lastName}";
    public int NameLength => FullName.Length;
}
"""
        chunks = parse_csharp(content)
        find_chunk(chunks, ChunkType.PROPERTY, "FullName")
        property_code = _code_of(chunks, ChunkType.PROPERTY)
        for declaration in (
            'public string FullName => $"{firstName} {lastName}";',
            "public int NameLength => FullName.Length;",
        ):
            assert declaration in property_code, (
                f"{declaration!r} not in a PROPERTY chunk; code was: {property_code!r}"
            )

    def test_captures_full_property(self):
        """Test that properties with get/set bodies are captured."""
        content = """
public class MyClass {
    private string name;

    public string Name {
        get { return name; }
        set {
            if (value != null) {
                name = value;
            }
        }
    }

    public int Count {
        get => items.Count;
        set => items = new List<string>(value);
    }
}
"""
        chunks = parse_csharp(content)
        find_chunk(chunks, ChunkType.PROPERTY, "Name")
        property_code = _code_of(chunks, ChunkType.PROPERTY)
        for accessor in (
            "get { return name; }",
            "name = value;",
            "get => items.Count;",
            "set => items = new List<string>(value);",
        ):
            assert accessor in property_code, (
                f"Accessor {accessor!r} not in a PROPERTY chunk; "
                f"code was: {property_code!r}"
            )


class TestCSharpAttributes:
    """Test parsing and metadata extraction of C# attributes."""

    def test_captures_obsolete_attribute(self):
        """Test that [Obsolete] attribute is captured."""
        content = """
public class MyClass {
    [Obsolete("This method is deprecated")]
    public void OldMethod() {
        Console.WriteLine("Old method");
    }
}
"""
        chunks = parse_csharp(content)

        # Should capture the method carrying the [Obsolete] attribute
        method_chunks = [c for c in chunks if c.chunk_type == ChunkType.METHOD]
        assert method_chunks, (
            "No METHOD chunk captured; chunk types were: "
            f"{_chunk_types(chunks)}"
        )
        assert any(
            c.symbol == "OldMethod" and "Obsolete" in c.code for c in method_chunks
        ), (
            "METHOD 'OldMethod' with [Obsolete] attribute not captured; methods were: "
            f"{[(c.symbol, c.code) for c in method_chunks]}"
        )

    def test_captures_multiple_attributes(self):
        """Test that multiple attributes are captured."""
        content = """
[Serializable]
[Obsolete("This class is deprecated")]
public class User {
    [Required]
    [MaxLength(100)]
    public string Username { get; set; }

    [JsonProperty("email_address")]
    [EmailAddress]
    public string Email { get; set; }
}
"""
        chunks = parse_csharp(content)
        class_code = find_chunk(chunks, ChunkType.CLASS, "User").code
        for attribute in ("[Serializable]", '[Obsolete("This class is deprecated")]'):
            assert attribute in class_code, (
                f"Class attribute {attribute} not captured; code was: {class_code!r}"
            )
        find_chunk(chunks, ChunkType.PROPERTY, "Username")
        property_code = _code_of(chunks, ChunkType.PROPERTY)
        for attribute in (
            "[Required]",
            "[MaxLength(100)]",
            '[JsonProperty("email_address")]',
            "[EmailAddress]",
        ):
            assert attribute in property_code, (
                f"Attribute {attribute} not in a PROPERTY chunk; "
                f"code was: {property_code!r}"
            )

    def test_captures_attribute_with_parameters(self):
        """Test that attributes with parameters are captured."""
        content = """
[Table("users")]
[Description("User entity class")]
public class User {
    [Key]
    [DatabaseGenerated(DatabaseGeneratedOption.Identity)]
    public int Id { get; set; }

    [Column("username", TypeName = "varchar(100)")]
    [Required(ErrorMessage = "Username is required")]
    public string Username { get; set; }
}
"""
        chunks = parse_csharp(content)
        class_code = find_chunk(chunks, ChunkType.CLASS, "User").code
        for attribute in ('[Table("users")]', '[Description("User entity class")]'):
            assert attribute in class_code, (
                f"Class attribute {attribute} not captured; code was: {class_code!r}"
            )
        find_chunk(chunks, ChunkType.PROPERTY, "Id")
        property_code = _code_of(chunks, ChunkType.PROPERTY)
        for attribute in (
            "[DatabaseGenerated(DatabaseGeneratedOption.Identity)]",
            '[Column("username", TypeName = "varchar(100)")]',
            '[Required(ErrorMessage = "Username is required")]',
        ):
            assert attribute in property_code, (
                f"Attribute {attribute} not in a PROPERTY chunk; "
                f"code was: {property_code!r}"
            )


class TestCSharpGenerics:
    """Test parsing of C# generic types and type parameters."""

    def test_generic_class_declaration(self):
        """Test that generic class declarations are captured."""
        content = """
public class Pair<K, V> {
    private K key;
    private V value;

    public Pair(K key, V value) {
        this.key = key;
        this.value = value;
    }

    public K GetKey() {
        return key;
    }

    public V GetValue() {
        return value;
    }
}
"""
        chunks = parse_csharp(content)
        assert "class Pair<K, V>" in find_chunk(chunks, ChunkType.CLASS, "Pair").code
        constructor = find_chunk(chunks, ChunkType.CONSTRUCTOR, "Pair")
        assert "public Pair(K key, V value)" in constructor.code

    def test_generic_method_declaration(self):
        """Test that classes with generic methods are captured."""
        content = """
public class Utils {
    // Making methods substantial to prevent filtering
    public static T GetFirst<T>(List<T> list) {
        if (list == null || list.Count == 0) {
            return default(T);
        }
        T first = list[0];
        for (int i = 1; i < list.Count; i++) {
            T current = list[i];
            Console.WriteLine(current);
        }
        return first;
    }

    public static Dictionary<K, V> CreateMap<K, V>(K key, V value) {
        var map = new Dictionary<K, V>();
        map[key] = value;
        for (int i = 0; i < 5; i++) {
            Console.WriteLine($"Processing: {i}");
        }
        return map;
    }
}
"""
        chunks = parse_csharp(content)
        get_first = find_chunk(chunks, ChunkType.METHOD, "GetFirst")
        assert "public static T GetFirst<T>(List<T> list)" in get_first.code
        create_map = find_chunk(chunks, ChunkType.METHOD, "CreateMap")
        assert "Dictionary<K, V> CreateMap<K, V>(K key, V value)" in create_map.code

    def test_type_constraints(self):
        """Test that generic type constraints are parsed correctly."""
        content = """
public class ComparableBox<T> where T : IComparable<T> {
    private T value;

    public ComparableBox(T value) {
        this.value = value;
    }

    public bool IsGreaterThan(T other) {
        return value.CompareTo(other) > 0;
    }
}
"""
        chunks = parse_csharp(content)
        class_code = find_chunk(chunks, ChunkType.CLASS, "ComparableBox").code
        assert "class ComparableBox<T> where T : IComparable<T>" in class_code, (
            f"Type constraint not captured; code was: {class_code!r}"
        )


class TestCSharpXmlDocComments:
    """Test parsing of C# XML documentation comments."""

    def test_captures_xml_doc_comments(self):
        """Test that XML documentation comments /// are captured."""
        content = """
/// <summary>
/// This is a class documentation comment.
/// It provides detailed information about the class.
/// </summary>
public class MyClass {
    /// <summary>
    /// This is a method documentation comment.
    /// </summary>
    /// <param name="name">The name parameter</param>
    /// <returns>A greeting string</returns>
    public string Greet(string name) {
        return $"Hello, {name}";
    }
}
"""
        chunks = parse_csharp(content)

        # Should capture the XML documentation comment
        comment_chunks = [c for c in chunks if c.chunk_type == ChunkType.COMMENT]
        assert comment_chunks, (
            "No COMMENT chunk captured for '///' XML doc comments; "
            f"chunk types were: {_chunk_types(chunks)}"
        )
        code = [c.code for c in comment_chunks]
        assert any("<summary>" in c.code for c in comment_chunks), (
            f"XML doc text not captured; comment code was: {code}"
        )

    def test_captures_summary_tag(self):
        """Test that <summary> tags in XML comments are captured."""
        content = """
public class Calculator {
    /// <summary>
    /// Adds two integers together.
    /// </summary>
    public int Add(int a, int b) {
        return a + b;
    }
}
"""
        chunks = parse_csharp(content)

        # QUIRK (#593): there is no COMMENT chunk for a '///' doc line; the
        # text is absorbed into the documented method chunk's code.
        method_chunks = [
            c for c in chunks
            if c.chunk_type == ChunkType.METHOD and c.symbol == "Add"
        ]
        assert any("<summary>" in c.code for c in method_chunks), (
            "XML '<summary>' tag not captured in METHOD 'Add'; chunk code was: "
            f"{[(c.chunk_type, c.symbol, c.code) for c in chunks]}"
        )

    def test_captures_param_returns_tags(self):
        """Test that <param> and <returns> tags are captured."""
        content = """
public class Calculator {
    /// <summary>
    /// Divides two numbers.
    /// </summary>
    /// <param name="dividend">The number to be divided</param>
    /// <param name="divisor">The number to divide by</param>
    /// <returns>The quotient of the division</returns>
    /// <exception cref="DivideByZeroException">Thrown when divisor is zero</exception>
    public double Divide(double dividend, double divisor) {
        if (divisor == 0) {
            throw new DivideByZeroException();
        }
        return dividend / divisor;
    }
}
"""
        chunks = parse_csharp(content)

        # QUIRK (#593): no COMMENT chunk is emitted for the '///' doc lines;
        # the text is absorbed into the documented method chunk's code.
        method_chunks = [
            c for c in chunks
            if c.chunk_type == ChunkType.METHOD and c.symbol == "Divide"
        ]
        assert any("<param" in c.code for c in method_chunks), (
            "XML '<param>' tag not captured in METHOD 'Divide'; chunk code was: "
            f"{[(c.chunk_type, c.symbol, c.code) for c in chunks]}"
        )
        assert any("<returns>" in c.code for c in method_chunks), (
            "XML '<returns>' tag not captured in METHOD 'Divide'; chunk code was: "
            f"{[(c.chunk_type, c.symbol, c.code) for c in chunks]}"
        )

    def test_keeps_declarations_next_to_empty_comments(self):
        """Empty comments merge into one COMMENT chunk and are not dropped.

        QUIRK (#593): the parser does not filter empty or very short comments;
        it merges them into a single COMMENT chunk (see its ``merged_from``
        metadata). What this test proves is that the declarations around them
        are still captured.
        """
        content = """
//
/* */
public class MyClass {
    // x
    private string field;
}
"""
        chunks = parse_csharp(content)

        comment_chunks = [c for c in chunks if c.chunk_type == ChunkType.COMMENT]
        assert any(c.metadata.get("merged_from") for c in comment_chunks), (
            "Expected the empty comments to merge into one COMMENT chunk; "
            f"comment metadata was: {[c.metadata for c in comment_chunks]}"
        )
        class_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        assert any(c.symbol == "MyClass" for c in class_chunks), (
            "CLASS 'MyClass' not captured; chunk types were: "
            f"{_chunk_types(chunks)}"
        )
        assert any(c.chunk_type == ChunkType.FIELD for c in chunks), (
            "FIELD 'field' not captured despite empty comments"
        )


class TestCSharpNamespacesAndUsings:
    """Test parsing of C# namespaces and using directives."""

    def test_extracts_namespace_declaration(self):
        """Test that namespace declarations are parsed."""
        content = """
namespace Com.Example.Demo {
    public class MyClass {
        private string field;
    }
}
"""
        chunks = parse_csharp(content)
        namespace_code = _code_of(chunks, ChunkType.NAMESPACE)
        assert "namespace Com.Example.Demo" in namespace_code, (
            "Namespace declaration not captured; chunk types were: "
            f"{_chunk_types(chunks)}"
        )
        find_chunk(chunks, ChunkType.CLASS, "MyClass")

    def test_captures_using_statements(self):
        """Test that using directives are parsed."""
        content = """
using System;
using System.Collections.Generic;
using System.Linq;

namespace MyApp {
    public class MyClass {
        private List<string> items = new List<string>();
    }
}
"""
        chunks = parse_csharp(content)

        # Should capture the using directives as an import chunk
        import_chunks = [c for c in chunks if c.chunk_type == ChunkType.IMPORT]
        assert import_chunks, (
            "using directives not captured; chunk types were: "
            f"{_chunk_types(chunks)}"
        )
        assert any("System.Collections.Generic" in c.code for c in import_chunks), (
            "using System.Collections.Generic not captured; import code was: "
            f"{[c.code for c in import_chunks]}"
        )


class TestCSharpModifiers:
    """Test parsing of C# modifiers (public, private, static, async, etc.)."""

    def test_method_modifiers(self):
        """Test that classes with methods having various modifiers are captured."""
        content = """
public class MyClass {
    // Making methods substantial to prevent filtering
    public void PublicMethod() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            sum += i;
        }
        Console.WriteLine($"Public: {sum}");
    }

    private void PrivateMethod() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            sum += i * 2;
        }
        Console.WriteLine($"Private: {sum}");
    }

    protected void ProtectedMethod() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            sum += i * 3;
        }
        Console.WriteLine($"Protected: {sum}");
    }

    internal void InternalMethod() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            sum += i * 4;
        }
        Console.WriteLine($"Internal: {sum}");
    }

    public static async Task<int> AsyncStaticMethod() {
        int sum = 0;
        await Task.Delay(100);
        for (int i = 0; i < 10; i++) {
            sum += i * 5;
        }
        return sum;
    }
}
"""
        chunks = parse_csharp(content)
        method_code = _code_of(chunks, ChunkType.METHOD)
        for signature in (
            "public void PublicMethod()",
            "private void PrivateMethod()",
            "protected void ProtectedMethod()",
        ):
            assert signature in method_code, (
                f"{signature!r} not in a METHOD chunk; method code was: {method_code!r}"
            )

    def test_class_modifiers(self):
        """Test that classes with various modifiers are captured."""
        content = """
public class PublicClass {
    private string field1;

    public void Method1() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            sum += i;
        }
        Console.WriteLine(sum);
    }
}

abstract class AbstractClass {
    public abstract void AbstractMethod();

    public void ConcreteMethod() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            sum += i * 2;
        }
        Console.WriteLine(sum);
    }
}

sealed class SealedClass {
    private string field2;

    public void Method2() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            sum += i * 3;
        }
        Console.WriteLine(sum);
    }
}

static class StaticClass {
    public static void StaticMethod() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            sum += i * 4;
        }
        Console.WriteLine(sum);
    }
}
"""
        chunks = parse_csharp(content)
        for symbol, declaration in (
            ("PublicClass", "public class PublicClass"),
            ("AbstractClass", "abstract class AbstractClass"),
            ("SealedClass", "sealed class SealedClass"),
            ("StaticClass", "static class StaticClass"),
        ):
            assert declaration in find_chunk(chunks, ChunkType.CLASS, symbol).code


class TestCSharpSymbolNames:
    """Test that C# parser generates correct symbol names."""

    def test_method_symbol_names(self):
        """Test that method symbols are correctly extracted."""
        content = """
public class MyClass {
    public void SimpleMethod() {
        int x = 1;
        int y = 2;
        int z = x + y;
    }

    public string GetName() {
        return "name";
    }

    public void SetName(string name) {
        this.name = name;
    }
}
"""
        chunks = parse_csharp(content)
        find_chunk(chunks, ChunkType.METHOD, "SimpleMethod")
        find_chunk(chunks, ChunkType.METHOD, "GetName")
        method_code = _code_of(chunks, ChunkType.METHOD)
        assert "public void SetName(string name)" in method_code, (
            f"SetName not in a METHOD chunk; method code was: {method_code!r}"
        )

    def test_class_symbol_names(self):
        """Test that class symbols are correctly extracted."""
        content = """
public class OuterClass {
    private string field1;

    public static class StaticNestedClass {
        private string field2;
    }

    public class InnerClass {
        private string field3;
    }
}
"""
        chunks = parse_csharp(content)
        for symbol in ("OuterClass", "StaticNestedClass", "InnerClass"):
            find_chunk(chunks, ChunkType.CLASS, symbol)

    def test_property_symbol_names(self):
        """Test that property symbols are correctly extracted."""
        content = """
public class MyClass {
    public string Name { get; set; }
    public int Age { get; set; }
    public bool IsActive => true;
}
"""
        chunks = parse_csharp(content)
        find_chunk(chunks, ChunkType.PROPERTY, "Name")
        property_code = _code_of(chunks, ChunkType.PROPERTY)
        for declaration in (
            "public int Age { get; set; }",
            "public bool IsActive => true;",
        ):
            assert declaration in property_code, (
                f"{declaration!r} not in a PROPERTY chunk; code was: {property_code!r}"
            )


class TestCSharpMetadata:
    """Test that C# metadata is correctly extracted."""

    def test_method_return_type_metadata(self):
        """Test that method return types are visible in code."""
        content = """
public class Calculator {
    public int Add(int a, int b) {
        return a + b;
    }

    public string GetString() {
        return "test";
    }

    public void VoidMethod() {
        Console.WriteLine("void");
    }
}
"""
        chunks = parse_csharp(content)

        # The return types must be visible inside the METHOD chunk for 'Add'
        method_code = find_chunk(chunks, ChunkType.METHOD, "Add").code
        assert "public int Add" in method_code, (
            f"'int' return type not captured; code was: {method_code!r}"
        )
        assert "public string GetString" in method_code, (
            f"'string' return type not captured; code was: {method_code!r}"
        )
        assert "public void VoidMethod" in method_code, (
            f"'void' return type not captured; code was: {method_code!r}"
        )

    def test_method_parameter_metadata(self):
        """Test that method parameters are visible in code."""
        content = """
public class MyClass {
    public void Method(string name, int age, bool active) {
        Console.WriteLine($"{name} {age} {active}");
    }

    public void GenericMethod(List<string> items, Dictionary<string, int> map) {
        Console.WriteLine($"{items.Count} {map.Count}");
    }
}
"""
        chunks = parse_csharp(content)

        # Parameters must be visible inside the METHOD chunk for 'Method'
        method_code = find_chunk(chunks, ChunkType.METHOD, "Method").code
        assert "string name" in method_code and "int age" in method_code, (
            f"Parameters not captured; code was: {method_code!r}"
        )
        assert "List<string>" in method_code, (
            f"Generic parameters not captured; code was: {method_code!r}"
        )
        assert "Dictionary<string, int>" in method_code, (
            f"Generic parameters not captured; code was: {method_code!r}"
        )

    def test_generic_type_parameter_metadata(self):
        """Test that generic type parameters are visible in code."""
        content = """
public class Container<T> where T : class {
    private T value;

    public T GetValue() {
        return value;
    }

    public void SetValue(T value) {
        this.value = value;
    }
}
"""
        chunks = parse_csharp(content)

        # The generic class and its methods are captured as typed chunks.
        class_chunks = [c for c in chunks if c.chunk_type == ChunkType.CLASS]
        assert any(c.symbol == "Container" for c in class_chunks), (
            "CLASS 'Container' not captured; chunk types were: "
            f"{_chunk_types(chunks)}"
        )
        assert any(c.chunk_type == ChunkType.METHOD for c in chunks), (
            "No METHOD chunk captured for 'GetValue' / 'SetValue'"
        )


class TestCSharpComplexModule:
    """Test parsing of complex C# files with multiple constructs."""

    def test_parses_complete_class_file(self):
        """Test parsing a complete C# class with multiple features."""
        content = """
namespace Com.Example;

using System;
using System.Collections.Generic;

public class CompleteExample {
    private string name;
    private int value;

    public CompleteExample(string name, int value) {
        this.name = name;
        this.value = value;
    }

    public string GetName() {
        return name;
    }

    public void SetName(string name) {
        this.name = name;
    }

    public override string ToString() {
        return $"CompleteExample({name}, {value})";
    }

    public void ProcessData() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            sum += i * value;
        }
        Console.WriteLine($"{name}: {sum}");
    }
}
"""
        chunks = parse_csharp(content)
        find_chunk(chunks, ChunkType.CLASS, "CompleteExample")
        assert "using System.Collections.Generic;" in _code_of(chunks, ChunkType.IMPORT)
        constructor = find_chunk(chunks, ChunkType.CONSTRUCTOR, "CompleteExample")
        assert "public CompleteExample(string name, int value)" in constructor.code
        find_chunk(chunks, ChunkType.METHOD, "GetName")

    def test_csharp_realistic_module(self):
        """Test parsing a realistic C# module with advanced features using Sample.cs."""
        # Read the Sample.cs fixture
        import pathlib
        fixture_path = pathlib.Path(__file__).parent / "fixtures" / "csharp" / "Sample.cs"

        if not fixture_path.exists():
            pytest.skip("Sample.cs fixture not found")

        content = fixture_path.read_text()
        chunks = parse_csharp(content)
        for chunk_type, symbol in (
            (ChunkType.CONSTRUCTOR, "Sample"),
            (ChunkType.PROPERTY, "Items"),
            (ChunkType.METHOD, "AddItem"),
            (ChunkType.CLASS, "InnerSample"),
            (ChunkType.ENUM, "Status"),
            (ChunkType.ENUM, "Priority"),
            (ChunkType.INTERFACE, "IProcessor"),
            (ChunkType.INTERFACE, "IExtendedProcessor"),
            (ChunkType.CLASS, "Configuration"),
            (ChunkType.CLASS, "BaseProcessor"),
            (ChunkType.CLASS, "ConcreteProcessor"),
            (ChunkType.CLASS, "SampleExtensions"),
            (ChunkType.METHOD, "IsValidEmail"),
        ):
            find_chunk(chunks, chunk_type, symbol)


class TestCSharpMemberSymbols:
    """Every member of a type is found under the name it has in the source."""

    @pytest.mark.parametrize(
        "member, symbol, chunk_type",
        [
            ("private const int MaxRetries = 3;", "MaxRetries", ChunkType.FIELD),
            ("private int width, height;", "width, height", ChunkType.FIELD),
            ("public event Handler Changed;", "Changed", ChunkType.FIELD),
            (
                "public event Handler Closed { add { } remove { } }",
                "Closed",
                ChunkType.PROPERTY,
            ),
            ("public int this[int i] => items[i];", "this[]", ChunkType.PROPERTY),
            ("~Box() { Release(); }", "~Box", ChunkType.METHOD),
            (
                "public static Box operator +(Box a, Box b) => a;",
                "operator +",
                ChunkType.METHOD,
            ),
            (
                "public static implicit operator int(Box b) => b.size;",
                "implicit operator int",
                ChunkType.METHOD,
            ),
            (
                "public static explicit operator List<int>(Box b) => b.items;",
                "explicit operator List<int>",
                ChunkType.METHOD,
            ),
        ],
    )
    def test_member_has_its_own_name(self, member, symbol, chunk_type):
        """Members are indexed by name, not as `field_line_N` or not at all."""
        chunks = parse_csharp(f"public class Box\n{{\n    {member}\n}}\n")
        assert member in find_chunk(chunks, chunk_type, symbol).code

    def test_top_level_variable_has_its_own_name(self):
        """A variable in a program without a Main method keeps its name."""
        chunks = parse_csharp("var builder = WebApplication.CreateBuilder(args);\n")
        assert "builder" in {c.symbol for c in chunks}

    @pytest.mark.parametrize("keyword", ["record", "record class", "record struct"])
    def test_records_are_classes(self, keyword):
        """A record is a type, so a search for classes finds it."""
        chunks = parse_csharp(f"public {keyword} Point(int X, int Y);\n")
        find_chunk(chunks, ChunkType.CLASS, "Point")
