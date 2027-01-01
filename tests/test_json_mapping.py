"""Tests for the names of JSON chunks."""

import json

import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import ParserFactory

# Long values keep the chunker from merging neighbours into one chunk.
LONG = "x" * 700


def _chunks(data: object) -> list[tuple[ChunkType, str]]:
    parser = ParserFactory().create_parser(Language.JSON)
    content = json.dumps(data, indent=2, ensure_ascii=False)
    chunks = parser.parse_content(content, "test.json", FileId(1))
    return [(c.chunk_type, c.symbol) for c in chunks]


def test_pairs_are_named_after_their_key_path():
    """Every chunk used to get the name of the file's first or `name` key."""
    names = {
        name
        for _, name in _chunks(
            {
                "name": "demo",
                "scripts": {"build": LONG},
                "é": {"@scope/pkg": LONG},
            }
        )
    }

    assert {"name", "scripts.build", "é.@scope/pkg"} <= names
    assert not any("demo" in name for name in names)


def test_values_in_an_array_are_named_after_the_key_that_holds_it():
    names = {name for _, name in _chunks({"servers": [{"host": LONG}, {"host": LONG}]})}

    assert "servers.host" in names


@pytest.mark.parametrize(
    ("data", "names"),
    [
        ([LONG], {"array_block", "json_definition"}),
        (LONG, {"json_definition"}),
    ],
)
def test_values_without_a_key_get_a_generic_name(data, names):
    assert {name for _, name in _chunks(data)} == names
