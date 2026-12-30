"""YAML chunks carry byte offsets that slice back to their source text (#837)."""

from pathlib import Path

import pytest

from chunkhound.core.models.chunk import Chunk
from chunkhound.core.types.common import FileId, Language
from chunkhound.parsers.parser_factory import create_parser_for_language
from chunkhound.utils.normalization import normalize_content

FIXTURES = Path(__file__).parent / "fixtures" / "yaml"

NON_ASCII = """title: café menu
owner:
  name: Zoë
  city: München
tags:
  - naïve
  - 日本語
"""

TEMPLATED = """name: Release
jobs:
  release:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
  docs:
    needs: release
    if: github.event.release.prerelease == false
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          ref: __SHA__
          token: __TOKEN__
"""


def _parse(path: Path) -> list[Chunk]:
    return create_parser_for_language(Language.YAML).parse_file(path, FileId(1))


def _assert_offsets_slice_to_chunk_text(path: Path) -> list[Chunk]:
    # Files are parsed with LF line endings, so offsets count bytes of that text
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


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.yaml")), ids=lambda p: p.name)
def test_yaml_fixture_chunks_slice_to_their_text(path: Path) -> None:
    _assert_offsets_slice_to_chunk_text(path)


def test_offsets_count_bytes_in_non_ascii_yaml(tmp_path: Path) -> None:
    path = tmp_path / "unicode.yaml"
    path.write_text(NON_ASCII, encoding="utf-8")
    chunks = _assert_offsets_slice_to_chunk_text(path)
    raw = path.read_bytes()
    # "日本語" is 9 bytes but 3 characters, so a character offset would be short
    last = max(chunk.end_byte for chunk in chunks)
    assert raw[:last].decode("utf-8").endswith("日本語")


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_offsets_survive_crlf_line_endings(tmp_path: Path, newline: str) -> None:
    path = tmp_path / "endings.yaml"
    path.write_bytes(NON_ASCII.replace("\n", newline).encode("utf-8"))
    _assert_offsets_slice_to_chunk_text(path)


def test_templated_yaml_offsets_point_into_the_original_file(tmp_path: Path) -> None:
    path = tmp_path / "release.yml"
    text = TEMPLATED.replace("__SHA__", "$" + "{{ github.sha }}").replace(
        "__TOKEN__", "$" + "{{ github.token }}"
    )
    path.write_text(text, encoding="utf-8")
    raw = path.read_bytes()
    chunks = _parse(path)
    assert chunks
    for chunk in chunks:
        where = f"{chunk.symbol}@{chunk.start_line}-{chunk.end_line}"
        assert chunk.start_byte is not None, where
        assert chunk.end_byte is not None, where
        stored = raw[chunk.start_byte : chunk.end_byte].decode("utf-8")
        if "__CH_TPL" in chunk.code:
            # The sanitizer replaced the template, so compare with the source line
            key = chunk.code.strip().split(":")[0]
            assert key in stored, where
        else:
            assert stored == normalize_content(chunk.code), where
    docs = next(chunk for chunk in chunks if chunk.symbol == "jobs.docs.needs")
    assert raw[docs.start_byte : docs.end_byte] == b"needs: release"
