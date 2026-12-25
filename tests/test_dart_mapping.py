"""Tests for Dart language mapping and parsing."""

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import ParserFactory, get_parser_factory
from chunkhound.parsers.universal_engine import UniversalConcept
from chunkhound.services.research.shared.import_resolver import ImportResolverService
from tests.helpers.mapping_helpers import assert_chunk_contains, find_chunk


def parse_dart(content: str):
    """Parse Dart content into chunks."""
    parser = get_parser_factory().create_parser(Language.DART)
    return parser.parse_content(content, "test.dart", FileId(1))


def dart_definitions(content: str):
    """Return the DEFINITION concepts of a Dart source, in source order."""
    parser = ParserFactory().create_parser(Language.DART)
    ast = parser.engine.parse_to_ast(content)
    concepts = parser.extractor.extract_concept(
        ast.root_node, content.encode(), UniversalConcept.DEFINITION
    )
    return sorted(concepts, key=lambda c: (c.start_line, -c.end_line))


@pytest.mark.parametrize(
    ("code", "name"),
    [
        ("void main() => runApp(const MyApp());", "main"),
        ("Future<int> load(String path) async {\n  return read(path);\n}", "load"),
        ("int get size => _items.length;", "size"),
        ("set size(int value) {\n  resize(value);\n}", "size"),
    ],
)
def test_function_chunk_includes_its_body(code, name):
    """The grammar puts a body next to its signature, not inside of it."""
    chunks = parse_dart(f"import 'app.dart';\n\n{code}\n")

    chunk = assert_chunk_contains(chunks, code, ChunkType.FUNCTION, name)
    assert (chunk.start_line, chunk.end_line) == (3, 3 + code.count("\n"))


def test_class_members_have_their_name_and_body():
    """Every kind of member is a definition, with or without a body."""
    members = {
        "Dog(this.name);": "Dog",
        "Dog.named(this.name) : age = 1 { init(); }": "Dog.named",
        "factory Dog.stray() => Dog('');": "Dog.stray",
        "int get years => age;": "years",
        "set years(int value) { age = value; }": "years",
        "Dog operator +(Dog other) => this;": "operator +",
        "int operator [](int index) => index;": "operator []",
        "static Future<void> walk() async { await go(); }": "walk",
        "void speak();": "speak",
    }
    code = "abstract class Dog extends Animal with Pet implements Named {\n"
    code += "".join(f"  {member}\n" for member in members) + "}\n"

    dog, *definitions = dart_definitions(code)

    assert dog.metadata["inherits"] == ["Animal", "Pet", "Named"]
    assert {d.content.rstrip(";"): d.name for d in definitions} == {
        member.rstrip(";"): name for member, name in members.items()
    }
    assert [d.name for d in definitions if d.metadata.get("async")] == ["walk"]


@pytest.mark.parametrize(
    ("code", "chunk_type", "name"),
    [
        ("mixin Swimmer on Animal {\n  void swim() {}\n}", ChunkType.CLASS, "Swimmer"),
        (
            "extension on String {\n  bool get blank => trim().isEmpty;\n}",
            ChunkType.CLASS,
            "extension on String",
        ),
        ("typedef Callback = void Function(int);", ChunkType.TYPE_ALIAS, "Callback"),
        ("typedef int Compare(int a, int b);", ChunkType.TYPE_ALIAS, "Compare"),
        ("var counter = 0", ChunkType.VARIABLE, "counter"),
        ("late final Map<String, int>? ages", ChunkType.VARIABLE, "ages"),
        ("const String title = 'Home'", ChunkType.VARIABLE, "title"),
    ],
)
def test_other_top_level_declarations(code, chunk_type, name):
    """Mixins, extensions, typedefs and variables are chunked under their name."""
    chunks = parse_dart(f"{code};\n" if chunk_type == ChunkType.VARIABLE else code)

    assert_chunk_contains(chunks, code, chunk_type, name)


def test_constants_of_one_declaration_keep_their_own_value():
    definitions = dart_definitions("const min = 1, max = 9;\n")

    assert [d.metadata["constants"] for d in definitions] == [
        [{"name": "min", "value": "1"}],
        [{"name": "max", "value": "9"}],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "directive",
    [
        "import 'src/store.dart' as store show Store;",
        "import '../lib/src/store.dart';",
        "import 'package:shop/src/store.dart';",
        "export 'src/store.dart';",
        "part 'src/store.dart';",
    ],
)
async def test_directives_resolve_to_project_files(tmp_path, directive):
    target = tmp_path / "lib" / "src" / "store.dart"
    target.parent.mkdir(parents=True)
    target.write_text("class Store {}\n")
    (tmp_path / "pubspec.yaml").write_text("name: shop\n")

    content = f"import 'dart:io';\nimport 'package:http/http.dart';\n{directive}\n"
    resolver = ImportResolverService(get_parser_factory())

    assert await resolver.resolve_imports("lib/shop.dart", content, tmp_path) == [
        target
    ]
    find_chunk(parse_dart(f"{directive}\n"), ChunkType.IMPORT)


def test_multi_line_declaration_starts_on_its_first_line():
    code = "late final\n    Map<String, int>? ages;"

    chunks = parse_dart(f"import 'app.dart';\n\n{code}\n")

    chunk = assert_chunk_contains(chunks, "late final", ChunkType.VARIABLE, "ages")
    assert (chunk.start_line, chunk.end_line) == (3, 4)


@pytest.mark.asyncio
async def test_directives_outside_the_project_are_not_resolved(tmp_path):
    project = tmp_path / "project"
    (project / "lib").mkdir(parents=True)
    (project / "pubspec.yaml").write_text("name: shop\n")
    outside = tmp_path / "secret.dart"
    outside.write_text("class Secret {}\n")
    content = (
        "import '../../secret.dart';\n"
        "import 'package:shop/../../secret.dart';\n"
        f"import '{outside.as_posix()}';\n"
    )

    resolver = ImportResolverService(get_parser_factory())

    assert await resolver.resolve_imports("lib/shop.dart", content, project) == []
