"""Tests for C# top-level statements, modifiers and constants."""

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory

PROGRAM = """
using System;

var builder = WebApplication.CreateBuilder(args);
var app = builder.Build();

app.MapGet("/users", () => "all");
app.Use(async (context, next) => { await next(); });
if (app.Environment.IsDevelopment()) { app.UseSwagger(); }
await app.RunAsync();

static int Twice(int a) => a * 2;
"""


def parse(source):
    parser = get_parser_factory().create_parser(Language.CSHARP)
    return parser.parse_content(source, "Program.cs", FileId(1))


def blocks(source):
    return [c.symbol for c in parse(source) if c.chunk_type == ChunkType.BLOCK]


def test_each_top_level_statement_has_a_chunk():
    assert blocks(PROGRAM) == [
        'app.MapGet("/users")',
        "app.Use",
        "statement_line_9",
        "app.RunAsync",
    ]
    functions = [c.symbol for c in parse(PROGRAM) if c.chunk_type == ChunkType.FUNCTION]
    assert "Twice" in functions


def test_statements_inside_preprocessor_branches():
    source = """
#if DEBUG
#if TRACE
app.MapGet("/x", () => "ok");
static int Twice(int a) => a * 2;
#endif
#else
app.Stop();
#endif
class C { void M() {
#if DEBUG
    Log();
    void Inner() { }
#endif
} }
"""
    assert blocks(source) == ['app.MapGet("/x")', "app.Stop"]
    symbols = [c.symbol for c in parse(source)]
    assert "Twice" in symbols
    assert "Inner" not in symbols


def test_any_kind_of_top_level_statement():
    source = "lock (o) { x++; }\n{ x++; }\nthrow new Exception();\nreturn 42;\n;\n"
    assert blocks(source) == [f"statement_line_{line}" for line in range(1, 6)]


def test_names_of_calls():
    source = """
app.MapGet("/a", () => "a").WithName("route");
app.MapGet("/a\\"b", () => "b");
app.MapGet(@"/c", () => "c");
app.MapGet(/* route */ "/d", () => "d");
await /* wait */ app.RunAsync();
app /* host */ .Use(next);
Map<int>(GetArgs());
"""
    assert blocks(source) == [
        'app.MapGet("/a")',
        'app.MapGet("/a\\"b")',
        'app.MapGet(@"/c")',
        'app.MapGet("/d")',
        "app.RunAsync",
        "app.Use",
        "Map<int>",
    ]


def test_modifiers_are_those_of_the_declaration():
    source = """
public abstract class Shape {
    private static readonly int Limit = 1;
    protected virtual void Draw() { }
}
"""
    modifiers = {c.symbol: c.metadata["modifiers"] for c in parse(source)}
    assert modifiers == {
        "Shape": ["public", "abstract"],
        "Limit": ["private", "static", "readonly"],
        "Draw": ["protected", "virtual"],
    }


def test_constants_have_name_value_and_type():
    # Methods keep the fields apart: merged chunks keep only one's metadata
    source = """
class Limits {
    const int Min = 1, Max = 9;
    void A() { }
    static readonly TimeSpan Wait = TimeSpan.FromSeconds(30);
    void B() { const string Key = "k"; int local = 2; }
    const double Tau = Math.PI * 2;
}
"""
    constants = [
        (constant["name"], constant["value"], constant["type"])
        for chunk in parse(source)
        for constant in chunk.metadata.get("constants", [])
    ]
    assert constants == [
        ("Min", "1", "int"),
        ("Max", "9", "int"),
        ("Wait", "TimeSpan.FromSeconds(30)", "TimeSpan"),
        ("Key", '"k"', "string"),
        ("Tau", "Math.PI * 2", "double"),
    ]


def test_a_local_function_keeps_its_own_lines():
    chunks = parse("static int A() => 1;\napp.Run();\n")
    spans = {c.symbol: (c.code, c.start_line, c.end_line) for c in chunks}
    assert spans["A"] == ("static int A() => 1;", 1, 1)
    assert spans["app.Run"] == ("app.Run();", 2, 2)


def test_equal_statements_in_two_branches_have_their_own_chunks():
    chunks = parse("#if DEBUG\napp.Run();\n#else\napp.Run();\n#endif\n")
    lines = [c.start_line for c in chunks if c.chunk_type == ChunkType.BLOCK]
    assert lines == [2, 4]
