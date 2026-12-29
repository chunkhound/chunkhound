"""Tests for the definitions and imports of the Rust mapping."""

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import get_parser_factory
from chunkhound.parsers.universal_engine import UniversalConcept


def extract(source, concept=UniversalConcept.DEFINITION):
    """Get the chunks of a concept before small ones are merged."""
    parser = get_parser_factory().create_parser(Language.RUST)
    root = parser.engine.parse_to_ast(source).root_node
    return parser.extractor.extract_concept(root, source.encode(), concept)


@pytest.mark.parametrize(
    "source, names",
    [
        ("impl Foo { fn a(&self) {} fn b(&self) {} }", ["impl_Foo", "a", "b"]),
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
    "source",
    ["impl Foo { fn new() -> Self { Foo } }", "union Value { i: u32, f: f32 }"],
)
def test_impl_and_union_are_not_functions(source):
    parser = get_parser_factory().create_parser(Language.RUST)
    chunks = parser.parse_content(source, "lib.rs", FileId(1))
    types = {chunk.symbol: chunk.chunk_type for chunk in chunks}
    assert ChunkType.CLASS in (types.get("impl_Foo"), types.get("Value"))


def test_parameters_as_written():
    source = "fn run(&mut self, mut a: &str, (x, y): (i32, i32), _: u8) {}"
    assert extract(source)[0].metadata["parameters"] == [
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
        ("mod config;", "mod_config"),
        ("extern crate serde;", "extern_crate_serde"),
    ],
)
def test_import_names(source, name):
    chunks = extract(source, UniversalConcept.IMPORT)
    assert [chunk.name for chunk in chunks] == [name]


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
    ],
)
def test_resolve_import_paths(workspace, file, statement, expected):
    source_dir = workspace / "crates/core/src"
    mapping = get_parser_factory().create_parser(Language.RUST).extractor.mapping
    resolved = mapping.resolve_import_paths(statement, workspace, source_dir / file)
    assert resolved == [source_dir / path for path in expected]


@pytest.mark.parametrize(
    "source, expected",
    [
        ("use super::Shape;\n", ["mod.rs"]),
        ("mod tests {\n    use super::Shape;\n}\n", []),
        ("mod tests {\n    use super::arc::Arc;\n}\n", ["circle/arc.rs"]),
    ],
)
def test_super_in_an_inline_module_is_the_file_itself(workspace, source, expected):
    shapes = workspace / "crates/core/src/shapes"
    (shapes / "circle.rs").write_text(source)
    mapping = get_parser_factory().create_parser(Language.RUST).extractor.mapping
    [statement] = [c.content for c in extract(source, UniversalConcept.IMPORT)]
    resolved = mapping.resolve_import_paths(statement, workspace, shapes / "circle.rs")
    assert resolved == [shapes / path for path in expected]
