"""Chunk text must not shift when multibyte characters come earlier in the file."""

import pytest

from chunkhound.core.types.common import FileId, Language
from chunkhound.parsers.mappings.vue import VueMapping
from chunkhound.parsers.parser_factory import ParserFactory
from chunkhound.parsers.universal_engine import UniversalConcept

PREFIX = "caf\u00e9 \u2615 \u65e5\u672c\u8a9e"

TOML_SOURCE = f"""title = "{PREFIX}"

[owner]
name = "Zo\u00eb"
city = "Oslo"
"""

JSON_SOURCE = f"""{{
  "title": "{PREFIX}",
  "owner": {{"name": "Zo\u00eb", "city": "Oslo"}}
}}
"""

VUE_SOURCE = f"""<template>
  <p>{PREFIX}</p>
</template>

<script setup lang="ts">
const total = 1
</script>

<style scoped>
.price {{ color: red; }}
</style>
"""


@pytest.mark.parametrize(
    ("language", "source", "expected"),
    [
        (
            Language.TOML,
            TOML_SOURCE,
            [
                f'title = "{PREFIX}"',
                '[owner]\nname = "Zo\u00eb"\ncity = "Oslo"\n',
                'name = "Zo\u00eb"',
                'city = "Oslo"',
            ],
        ),
        (
            Language.JSON,
            JSON_SOURCE,
            [
                f'"title": "{PREFIX}"',
                '"owner": {"name": "Zo\u00eb", "city": "Oslo"}',
                '"name": "Zo\u00eb"',
                '"city": "Oslo"',
            ],
        ),
    ],
)
def test_definition_text_after_multibyte_characters(
    language: Language, source: str, expected: list[str]
) -> None:
    parser = ParserFactory().create_parser(language)
    content = source.encode("utf-8")
    ast = parser.engine.parse_to_ast(source)

    chunks = parser.extractor.extract_concept(
        ast.root_node, content, UniversalConcept.DEFINITION
    )

    assert set(expected) <= {c.content for c in chunks}


def test_vue_sections_after_multibyte_characters() -> None:
    sections = VueMapping().extract_sections_ts(VUE_SOURCE)

    assert sections == {
        "template": [("", f"\n  <p>{PREFIX}</p>\n", 1)],
        "script": [('setup lang="ts"', "\nconst total = 1\n", 5)],
        "style": [("scoped", "\n.price { color: red; }\n", 9)],
    }


def test_vue_script_chunk_after_multibyte_template() -> None:
    chunks = (
        ParserFactory()
        .create_parser(Language.VUE)
        .parse_content(VUE_SOURCE, "price.vue", FileId(1))
    )

    scripts = [c for c in chunks if c.metadata.get("vue_section") == "script"]
    assert [(c.symbol, c.code) for c in scripts] == [("total", "const total = 1")]
