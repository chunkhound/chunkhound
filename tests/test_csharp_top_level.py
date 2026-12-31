"""Tests for C# top-level statements, modifiers and constants."""

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory
from chunkhound.parsers.universal_engine import UniversalConcept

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


def extract(source, concept=UniversalConcept.DEFINITION):
    """Get the chunks of a concept before small ones are merged."""
    parser = get_parser_factory().create_parser(Language.CSHARP)
    root = parser.engine.parse_to_ast(source).root_node
    return parser.extractor.extract_concept(root, source.encode(), concept)


def test_top_level_statements():
    definitions = [(c.name, c.metadata["kind"]) for c in extract(PROGRAM)]
    assert definitions[-1] == ("Twice", "function")
    statements = extract(PROGRAM, UniversalConcept.BLOCK)
    assert [chunk.name for chunk in statements] == [
        'app.MapGet("/users")',
        "app.Use",
        "statement_line_9",
        "app.RunAsync",
    ]


def test_top_level_statements_have_a_chunk():
    parser = get_parser_factory().create_parser(Language.CSHARP)
    chunks = parser.parse_content(PROGRAM, "Program.cs", FileId(1))
    blocks = "\n".join(c.code for c in chunks if c.chunk_type == ChunkType.BLOCK)
    assert 'app.MapGet("/users", () => "all");' in blocks
    assert "await app.RunAsync();" in blocks


def test_modifiers_are_those_of_the_declaration():
    source = """
public abstract class Shape {
    private static readonly int Limit = 1;
    protected virtual void Draw() { }
}
"""
    modifiers = {c.name: c.metadata["modifiers"] for c in extract(source)}
    assert modifiers == {
        "Shape": ["public", "abstract"],
        "Limit": ["private", "static", "readonly"],
        "Draw": ["protected", "virtual"],
    }


def test_constants_have_name_value_and_type():
    source = """
class Limits {
    const int Min = 1, Max = 9;
    static readonly TimeSpan Wait = TimeSpan.FromSeconds(30);
    readonly int _size = 5;
    void Run() { const string Key = "k"; int local = 2; }
}
"""
    constants = [
        (constant["name"], constant["value"], constant["type"])
        for chunk in extract(source)
        for constant in chunk.metadata.get("constants", [])
    ]
    assert constants == [
        ("Min", "1", "int"),
        ("Max", "9", "int"),
        ("Wait", "30", "TimeSpan"),
        ("Key", '"k"', "string"),
    ]
