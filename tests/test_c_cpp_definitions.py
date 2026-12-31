"""Tests for the definitions that the C and C++ mappings find.

The grammar nests a name in one declarator per operator, so the tests cover
declarations with pointers, references, scopes and operators as well as plain ones.
"""

import pytest
import tree_sitter_c
import tree_sitter_cpp
from tree_sitter import Language as TSLanguage
from tree_sitter import Parser

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.mappings.c import CMapping
from chunkhound.parsers.mappings.cpp import CppMapping
from chunkhound.parsers.parser_factory import get_parser_factory
from chunkhound.parsers.universal_engine import UniversalConcept

C_AND_CPP = pytest.mark.parametrize("language", [Language.C, Language.CPP])


def extract(source, language, concept=UniversalConcept.DEFINITION):
    """Get the chunks of a concept before small ones are merged."""
    parser = get_parser_factory().create_parser(language)
    root = parser.engine.parse_to_ast(source).root_node
    return parser.extractor.extract_concept(root, source.encode(), concept)


def by_name(source, language):
    chunks = extract(source, language)
    names = [chunk.name for chunk in chunks]
    assert len(names) == len(set(names)), f"defined twice: {names}"
    return {chunk.name: chunk for chunk in chunks}


@C_AND_CPP
@pytest.mark.parametrize(
    "source, name, returns",
    [
        ("int plain(void) { return 1; }", "plain", "int"),
        ("char *dup(const char *s) { return 0; }", "dup", "char*"),
        ("struct node **slot(void) { return 0; }", "slot", "struct node**"),
        ("static const char *label(void) { return 0; }", "label", "char*"),
        ("void (*signal(int s, void (*f)(int)))(int) { return f; }", "signal", None),
        ("int add(int a, int b);", "add", "int"),
        ("extern char *getenv(const char *name);", "getenv", "char*"),
    ],
)
def test_functions_are_named_whatever_they_return(language, source, name, returns):
    chunk = by_name(source, language)[name]
    assert chunk.content.rstrip(";") == source.rstrip(";")
    assert chunk.metadata["kind"] == "function"
    if returns:
        assert chunk.metadata["return_type"] == returns


@C_AND_CPP
def test_parameters_are_those_of_the_function(language):
    source = "void (*signal(int s, void (*f)(int)))(int) { return f; }"
    chunk = by_name(source, language)["signal"]
    assert chunk.metadata["parameters"] == ["int s", "void (*f)(int)"]


@C_AND_CPP
@pytest.mark.parametrize(
    "source, names",
    [
        ("int counter = 0;", ["counter"]),
        ('static const char *names[] = {"a", "b"};', ["names"]),
        ("int (*handler)(int) = 0;", ["handler"]),
        ("int a = 1, *b, c[3];", ["a, b, c"]),
        ("typedef int (*compare_fn)(const void *, const void *);", ["compare_fn"]),
        ("typedef unsigned char byte, *byte_ptr;", ["byte, byte_ptr"]),
        ("typedef struct { int x; } point_t;", ["point_t"]),
        ("#define MAX 10\n", ["MAX"]),
        ("#define MIN(a, b) ((a) < (b) ? (a) : (b))\n", ["MIN"]),
        ("#ifndef H\nint guarded(void);\n#else\nint other(void);\n#endif\n", None),
    ],
)
def test_file_scope_declarations(language, source, names):
    assert list(by_name(source, language)) == (names or ["guarded", "other"])


@C_AND_CPP
def test_a_use_of_a_type_is_not_its_definition(language):
    source = """
struct node;
struct node { struct node *next; };
enum color { RED };
enum color current(struct node *head, enum color fallback) {
    struct node *item = head;
    return fallback;
}
"""
    assert set(by_name(source, language)) == {"node", "color", "current"}


@C_AND_CPP
def test_locals_are_not_definitions_unless_constant(language):
    source = """
int main(void) {
    int local = 3;
    const int limit = 60;
    for (int i = 0; i < limit; i++) { local += i; }
    return local;
}
"""
    chunks = by_name(source, language)
    assert set(chunks) == {"main", "limit"}
    assert chunks["limit"].metadata["constants"] == [{"name": "limit", "value": "60"}]


@C_AND_CPP
def test_constants_with_pointers_and_expressions(language):
    source = 'const char *const NAME = "x";\nconst int DAY = 24 * 60, HOUR = 60;\n'
    constants = [
        constant
        for chunk in extract(source, language)
        for constant in chunk.metadata["constants"]
    ]
    assert constants == [
        {"name": "NAME", "value": '"x"'},
        {"name": "DAY", "value": "24 * 60"},
        {"name": "HOUR", "value": "60"},
    ]


@C_AND_CPP
def test_include_type(language):
    source = '#include <stdio.h>\n#include "list.h"\n#define MAX 1\n'
    imports = extract(source, language, UniversalConcept.IMPORT)
    assert [
        (chunk.metadata["include_path"], chunk.metadata["include_type"])
        for chunk in imports
    ] == [("stdio.h", "system"), ("list.h", "local")]


@C_AND_CPP
def test_struct_behind_a_macro(language):
    source = "struct PACKED(4) header { int size; };"
    parser = get_parser_factory().create_parser(language)
    assert [
        (chunk.symbol, chunk.chunk_type)
        for chunk in parser.parse_content(source, None, FileId(1))
        if chunk.symbol == "header"
    ] == [("header", ChunkType.CLASS)]


def test_cpp_members():
    source = """
class Shape : public ns::Base<int>, private Other {
 public:
  Shape(int a) : a_(a) {}
  ~Shape() {}
  int area() const { return a_; }
  const std::string& name() const { return name_; }
  auto size() const -> int { return a_; }
  operator bool() const { return true; }
};
"""
    chunks = extract(source, Language.CPP)
    assert [
        (c.name, c.metadata["kind"], c.metadata.get("return_type")) for c in chunks
    ] == [
        ("Shape", "class", None),
        ("Shape", "constructor", None),
        ("~Shape", "destructor", None),
        ("area", "function", "int"),
        ("name", "function", "std::string&"),
        ("size", "function", "int"),
        ("operator bool", "function", None),
    ]
    assert chunks[0].metadata["inheritance"] == [
        {"base_class": "ns::Base<int>", "access_specifier": "public"},
        {"base_class": "Other", "access_specifier": "private"},
    ]


@pytest.mark.parametrize(
    "source, name",
    [
        ("int Shape::area() const { return a_; }", "Shape::area"),
        ("ns::Shape::Shape(int a) : a_(a) {}", "ns::Shape::Shape"),
        ("Shape::~Shape() {}", "Shape::~Shape"),
        ("Shape& Shape::operator=(const Shape& s) { return *this; }", None),
        ("Shape::operator bool() const { return true; }", "Shape::operator bool"),
        ("Shape operator+(Shape a, Shape b) { return a; }", "operator+"),
        ("template <> int size<int>(int x) { return x; }", "size<int>"),
        ("[[nodiscard]] int checked() { return 1; }", "checked"),
    ],
)
def test_cpp_function_outside_of_its_class(source, name):
    assert list(by_name(source, Language.CPP)) == [name or "Shape::operator="]


@pytest.mark.parametrize(
    "source, name, kind",
    [
        ("using Names = std::vector<std::string>;", "Names", "type_alias"),
        ("enum class Color : char { Red };", "Color", "enum"),
        ("union Value { int i; float f; };", "Value", "union"),
        ("struct Outer::Inner { int z; };", "Outer::Inner", "struct"),
        ("namespace a::b { }", "a::b", "namespace"),
        ("template <class T> concept Small = sizeof(T) < 9;", "Small<T>", "type"),
    ],
)
def test_cpp_types(source, name, kind):
    chunks = by_name(source, Language.CPP)
    assert {n: c.metadata["kind"] for n, c in chunks.items()} == {name: kind}


@pytest.mark.parametrize(
    "source, name, parameters",
    [
        ("template <typename T, int N> struct Array { T v[N]; };", "Array<T>", "TN"),
        ("template <typename T = int> T zero() { return T(); }", "zero<T>", "T"),
        ("template <typename... T> void log(T... args);", "log<T>", "T"),
        ("template <int N> int twice() { return 2 * N; }", "twice", "N"),
        ("template <class T> using Ptr = T*;", "Ptr<T>", "T"),
    ],
)
def test_cpp_template_is_one_chunk(source, name, parameters):
    chunk = by_name(source, Language.CPP)[name]
    assert chunk.content.startswith("template <")
    assert chunk.metadata["template_parameters"] == list(parameters)


@pytest.mark.parametrize(
    "source, kind",
    [
        ("struct Box { Box() {} };", "constructor"),
        ("ns::Box::Box() {}", "constructor"),
        ("template <class T> Box<T>::Box() {}", "constructor"),
        ("Box::~Box() {}", "destructor"),
        ("int Box::size() { return 1; }", "function"),
        ("void destroy(T* p) { p->~T(); }", "function"),
    ],
)
def test_cpp_constructors_and_destructors(source, kind):
    assert extract(source, Language.CPP)[-1].metadata["kind"] == kind


@pytest.mark.parametrize(
    "mapping, grammar, source, name",
    [
        (CMapping, tree_sitter_c, "char *dup(const char *s) { return 0; }", "dup"),
        (CMapping, tree_sitter_c, "int (*pick(void))(int) { return 0; }", "pick"),
        (CppMapping, tree_sitter_cpp, "char *dup(const char *s) { return 0; }", "dup"),
        (CppMapping, tree_sitter_cpp, "Foo::~Foo() {}", "Foo::~Foo"),
        (
            CppMapping,
            tree_sitter_cpp,
            "bool Foo::operator==(int) { return 0; }",
            "Foo::operator==",
        ),
    ],
)
def test_extract_function_name(mapping, grammar, source, name):
    parser = Parser(TSLanguage(grammar.language()))
    function = parser.parse(source.encode()).root_node.named_children[0]
    assert mapping().extract_function_name(function, source) == name
