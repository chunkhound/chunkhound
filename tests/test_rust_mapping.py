"""Tests for the definitions and imports of the Rust mapping."""

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory
from chunkhound.parsers.universal_engine import UniversalConcept


def parse(source):
    parser = get_parser_factory().create_parser(Language.RUST)
    return parser.parse_content(source, "lib.rs", FileId(1))


def extract(source, concept=UniversalConcept.DEFINITION):
    """Get the chunks of a concept before small ones are merged.

    Only for what merging hides, such as the names of neighbouring methods.
    """
    parser = get_parser_factory().create_parser(Language.RUST)
    root = parser.engine.parse_to_ast(source).root_node
    return parser.extractor.extract_concept(root, source.encode(), concept)


@pytest.mark.parametrize(
    "source, names",
    [
        (
            "impl Foo { fn a(&self) {} fn b(&self) {} }",
            ["impl_Foo", "Foo::a", "Foo::b"],
        ),
        ("impl fmt::Display for Foo {}", ["impl_Display_for_Foo"]),
        ("impl<T> Shape<T> for ns::Box<T> {}", ["impl_Shape_for_Box"]),
        ("union Value { i: u32, f: f32 }", ["Value"]),
        ("trait Shape { fn area(&self) -> f64; }", ["Shape", "area"]),
        ('extern "C" { fn malloc(n: usize) -> *mut u8; }', ["malloc"]),
        ("mod tests { fn works() {} }", ["tests", "works"]),
    ],
)
def test_definition_names(source, names):
    assert [chunk.name for chunk in extract(source)] == names


@pytest.mark.parametrize(
    "source, symbol",
    [
        ("impl Foo { fn new() -> Self { Foo } }", "impl_Foo"),
        ("union Value { i: u32, f: f32 }", "Value"),
    ],
)
def test_impl_and_union_are_not_functions(source, symbol):
    types = {chunk.symbol: chunk.chunk_type for chunk in parse(source)}
    assert types[symbol] == ChunkType.CLASS


def test_methods_are_named_after_their_type_once():
    source = "impl<T> Shape for ns::Box<T> { fn area(&self) { fn helper() {} } }"
    chunks = extract(source)
    assert [chunk.name for chunk in chunks][1:] == ["Box::area", "helper"]
    assert chunks[1].metadata["impl_type"] == "ns::Box"


@pytest.mark.parametrize(
    "impl, name",
    [
        ("impl crate::F", "F"),
        ("impl fmt::Display for crate::F", "F"),
        ("impl<'a> Run for &'a mut F", "F"),
        ("impl Run for *const u8", "u8"),
        ("impl dyn Foo", "Foo"),
        ("impl Run for Box<dyn Foo>", "Box"),
        ("impl dyn Foo + Send", "Foo"),
        ("impl Run for [crate::F; 4]", "[crate::F; 4]"),
    ],
)
def test_names_of_unusual_impl_types(impl, name):
    block, method = extract(impl + " { fn run(&self) {} }")
    assert block.name.startswith("impl_") and block.name.endswith(name)
    assert method.name == f"{name}::run"


@pytest.mark.parametrize(
    "source, aliased",
    [("use a::{b as c, d};", True), ("use a::b as c;", True), ("use a::{b, d};", None)],
)
def test_aliased_imports(source, aliased):
    [chunk] = parse(source)
    assert chunk.metadata.get("is_aliased") is aliased


def test_parameters_as_written():
    source = "fn run(&mut self, mut a: &str, (x, y): (i32, i32), _: u8) {}"
    assert parse(source)[0].metadata["parameters"] == [
        "&mut self",
        "mut a: &str",
        "(x, y): (i32, i32)",
        "_: u8",
    ]


@pytest.mark.parametrize(
    "source, name",
    [
        ("use std::collections::HashMap;", "use_HashMap"),
        ("use super::config::Config as Settings;", "use_Settings"),
        ("pub use crate::shapes::*;", "use_shapes_all"),
        ("use std::io::{self, Read};", "use_io"),
        ("use serde;", "use_serde"),
        ("use std::io::Write as _;", "use_Write"),
        ("use std::collections::{HashMap};", "use_HashMap"),
        ("use crate::{a, b::c};", "use_a_c"),
        ("use super::{Shape, Circle};", "use_Shape_Circle"),
        ("use a::{b as c, d};", "use_a"),
        ("mod config;", "mod_config"),
        ("extern crate serde;", "extern_crate_serde"),
    ],
)
def test_import_names(source, name):
    assert [chunk.symbol for chunk in parse(source)] == [name]


def test_neighbouring_imports_share_one_chunk():
    source = "use std::collections::HashMap;\nuse std::io::Read;\nuse crate::config;\n"
    assert "use_HashMap_use_Read_use_config" in [c.symbol for c in parse(source)]


@pytest.fixture
def workspace(tmp_path):
    for file in [
        "Cargo.toml",
        "crates/core/Cargo.toml",
        "crates/core/src/lib.rs",
        "crates/core/src/config.rs",
        "crates/core/src/config/file.rs",
        "crates/core/src/shapes/mod.rs",
        "crates/core/src/shapes/circle.rs",
        "crates/core/src/shapes/circle/arc.rs",
        "crates/core/src/bin/tool.rs",
        "crates/core/src/bin/config.rs",
    ]:
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return tmp_path


@pytest.mark.parametrize(
    "file, statement, expected",
    [
        ("lib.rs", "mod config;", ["config.rs"]),
        ("lib.rs", "pub mod shapes;", ["shapes/mod.rs"]),
        ("config.rs", "mod file;", ["config/file.rs"]),
        ("shapes/circle.rs", "mod arc;", ["shapes/circle/arc.rs"]),
        ("shapes/circle.rs", "use crate::config::Config;", ["config.rs"]),
        ("lib.rs", "use crate::config::file::read;", ["config/file.rs"]),
        ("shapes/circle.rs", "use crate::Error;", ["lib.rs"]),
        ("shapes/circle.rs", "use super::Shape;", ["shapes/mod.rs"]),
        ("shapes/circle.rs", "use super::super::config::Config;", ["config.rs"]),
        ("config/file.rs", "use super::Config;", ["config.rs"]),
        ("shapes/circle.rs", "use self::arc::Arc;", ["shapes/circle/arc.rs"]),
        ("lib.rs", "pub use shapes::circle::Circle;", ["shapes/circle.rs"]),
        (
            "lib.rs",
            "use crate::{\n    config::{Config, file},\n    shapes::circle as c,\n};",
            ["config.rs", "config/file.rs", "shapes/circle.rs"],
        ),
        ("lib.rs", "use std::io::{self, Read};", []),
        ("lib.rs", "use serde::Serialize;", []),
        ("bin/tool.rs", "mod config;", ["bin/config.rs"]),
        ("shapes/circle.rs", "use config::Config;", ["config.rs"]),
        ("shapes/circle.rs", "use serde::Serialize;", []),
        ("lib.rs", "use ::{config, shapes};", ["config.rs", "shapes/mod.rs"]),
    ],
)
def test_resolve_import_paths(workspace, file, statement, expected):
    source_dir = workspace / "crates/core/src"
    # The statement comes from the file that is resolved
    (source_dir / file).write_text(statement)
    mapping = get_parser_factory().create_parser(Language.RUST).extractor.mapping
    resolved = mapping.resolve_import_paths(statement, workspace, source_dir / file)
    assert resolved == [source_dir / path for path in expected]


@pytest.mark.parametrize(
    "source, expected",
    [
        ("use super::Shape;\n", ["mod.rs"]),
        ("mod tests {\n    use super::Shape;\n}\n", []),
        ("mod tests {\n    use super::arc::Arc;\n}\n", ["circle/arc.rs"]),
        ("mod tests {\n    use crate::config::Config;\n}\n", ["../config.rs"]),
    ],
)
def test_super_in_an_inline_module_is_the_file_itself(workspace, source, expected):
    shapes = workspace / "crates/core/src/shapes"
    (shapes / "circle.rs").write_text(source)
    mapping = get_parser_factory().create_parser(Language.RUST).extractor.mapping
    [statement] = [c.content for c in extract(source, UniversalConcept.IMPORT)]
    resolved = mapping.resolve_import_paths(statement, workspace, shapes / "circle.rs")
    assert [p.resolve() for p in resolved] == [
        (shapes / path).resolve() for path in expected
    ]


@pytest.mark.parametrize(
    "source, statement, expected",
    [
        (
            "use super::Shape; \nmod t {\n    use super::Z;\n}\n",
            "use super::Shape;",
            ["mod.rs"],
        ),
        ("mod a { mod b {\n    use super::X;\n} }\n", "use super::X;", []),
        (
            "mod a { mod b {\n    use super::super::super::Shape;\n} }\n",
            "use super::super::super::Shape;",
            ["mod.rs"],
        ),
        (
            "use super::Shape;\nmod t {\n    use super::Shape;\n}\n",
            "use super::Shape;",
            ["mod.rs"],
        ),
        (
            "mod tests {\n    use super::arc::Arc ;\n}\n",
            "use super::arc::Arc;",
            ["circle/arc.rs"],
        ),
        ("use super::Shape;\n", "use super::Gone;", []),
    ],
)
def test_super_counts_the_inline_modules(workspace, source, statement, expected):
    shapes = workspace / "crates/core/src/shapes"
    (shapes / "circle.rs").write_text(source)
    mapping = get_parser_factory().create_parser(Language.RUST).extractor.mapping
    resolved = mapping.resolve_import_paths(statement, workspace, shapes / "circle.rs")
    assert resolved == [shapes / path for path in expected]
