"""Vue chunks carry byte offsets that slice back to their source text (#840)."""

from pathlib import Path

import pytest

from chunkhound.core.models.chunk import Chunk
from chunkhound.core.types.common import FileId
from chunkhound.parsers.vue_parser import VueParser
from chunkhound.utils.normalization import normalize_content

FIXTURES = Path(__file__).parent / "fixtures" / "vue"

SFC = """<template>
  <p>Déjà vu — {{ title }}</p>
</template>

<script setup lang="ts">
import { ref } from 'vue'
const title = ref('café')
function greet() {
  console.log(title.value)
}
</script>

<style scoped>
.title { color: teal; }
</style>
"""


def _parse(path: Path) -> list[Chunk]:
    return VueParser().parse_file(path, FileId(1))


def _assert_offsets_slice_to_chunk_text(path: Path) -> list[Chunk]:
    # parse_file reads with universal newlines, so offsets count bytes of that text
    raw = path.read_text(encoding="utf-8").encode("utf-8")
    chunks = _parse(path)
    assert chunks, path.name
    for chunk in chunks:
        where = f"{path.name}:{chunk.symbol}@{chunk.start_line}-{chunk.end_line}"
        assert chunk.start_byte is not None, where
        assert chunk.end_byte is not None, where
        stored = raw[chunk.start_byte : chunk.end_byte].decode("utf-8")
        assert stored == normalize_content(chunk.code), where
    return chunks


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.vue")), ids=lambda p: p.name)
def test_vue_fixture_chunks_slice_to_their_text(path: Path) -> None:
    chunks = _assert_offsets_slice_to_chunk_text(path)
    sections = {chunk.metadata.get("vue_section") for chunk in chunks}
    assert {"script", "template"} <= sections


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_offsets_survive_crlf_and_non_ascii_text(tmp_path: Path, newline: str) -> None:
    path = tmp_path / "card.vue"
    path.write_bytes(SFC.replace("\n", newline).encode("utf-8"))
    chunks = _assert_offsets_slice_to_chunk_text(path)
    raw = path.read_text(encoding="utf-8").encode("utf-8")
    # "Déjà vu —" is 12 characters but 15 bytes, so character offsets would be short
    template = next(c for c in chunks if c.metadata.get("vue_section") == "template")
    assert raw[template.start_byte : template.end_byte].decode("utf-8") == "{{ title }}"
    greet = next(c for c in chunks if c.symbol == "greet")
    assert greet.start_line == 8
    assert (
        raw[greet.start_byte : greet.end_byte]
        .decode("utf-8")
        .startswith("function greet() {\n  console.log(title.value)\n}")
    )
