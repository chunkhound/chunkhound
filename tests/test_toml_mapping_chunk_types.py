import pytest

from chunkhound.core.types.common import ChunkType, FileId, Language
from chunkhound.parsers.parser_factory import ParserFactory


@pytest.mark.skipif(
    not ParserFactory().is_language_available(Language.TOML),
    reason="TOML parser not available",
)
def test_toml_emits_key_value_and_table_chunk_types():
    factory = ParserFactory()
    parser = factory.create_parser(Language.TOML)

    content = "a = 1\n\n[tool]\nname = \"demo\"\n"
    chunks = parser.parse_content(content, "test.toml", FileId(1))
    assert chunks

    assert any(
        c.chunk_type == ChunkType.KEY_VALUE and c.metadata.get("chunk_type_hint") == "key_value"
        for c in chunks
    )
    assert any(
        c.chunk_type == ChunkType.TABLE and c.metadata.get("chunk_type_hint") == "table"
        for c in chunks
    )



@pytest.mark.skipif(
    not ParserFactory().is_language_available(Language.TOML),
    reason="TOML parser not available",
)
def test_toml_chunks_are_named_after_their_own_key():
    """Every chunk used to get the name of the file's first or `name` key."""
    parser = ParserFactory().create_parser(Language.TOML)
    # Long values keep the chunker from merging neighbours into one chunk.
    long = "x" * 700
    content = f'''[project]
name = "demo"

[tool."a.b" . lint]
select = "{long}"

[[servers]]
host = {{ primary = "{long}" }}

[[servers]]
host = "{long}é"
'''

    names = {
        (c.chunk_type, c.symbol)
        for c in parser.parse_content(content, "test.toml", FileId(1))
    }

    assert {
        (ChunkType.TABLE, "project"),
        (ChunkType.KEY_VALUE, "project.name"),
        (ChunkType.TABLE, 'tool."a.b".lint'),
        (ChunkType.KEY_VALUE, 'tool."a.b".lint.select'),
        (ChunkType.TABLE, "servers"),
        (ChunkType.KEY_VALUE, "servers.host"),
    } <= names
    assert not any(name.startswith("definition_") for _, name in names)
