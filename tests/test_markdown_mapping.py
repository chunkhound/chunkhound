"""Tests for the names of Markdown heading chunks."""

import pytest

from chunkhound.core.types.common import FileId, Language
from chunkhound.parsers.parser_factory import ParserFactory

HEADINGS = {"atx_heading", "setext_heading"}


def _heading_names(code: str) -> list[str]:
    parser = ParserFactory().create_parser(Language.MARKDOWN)
    chunks = parser.parse_content(code, "test.md", FileId(1))
    return [c.symbol for c in chunks if c.metadata.get("node_type") in HEADINGS]


@pytest.mark.parametrize(
    ("heading", "name"),
    [
        ("# Getting started", "Getting_started"),
        ("## The `run` command ##", "The_run_command"),
        ("### 概要", "概要"),
        ("Getting started\n===", "Getting_started"),
    ],
)
def test_heading_is_named_after_its_text(heading, name):
    assert _heading_names(f"{heading}\n") == [name]


@pytest.mark.parametrize(
    ("heading", "name"),
    [
        (
            "## [1.2.0](https://example.com/compare/a...b) (2026-01-02)",
            "1_2_0_2026_01_02",
        ),
        ("# tool [![CI](https://example.com/ci.svg)](https://example.com)", "tool"),
    ],
)
def test_heading_name_leaves_out_images_and_link_targets(heading, name):
    assert _heading_names(f"{heading}\n") == [name]


@pytest.mark.parametrize("heading", ["# ???", "#", "???\n==="])
def test_heading_without_letters_or_digits_is_named_after_its_line(heading):
    assert _heading_names(f"\n{heading}\n") == ["heading_2"]


def test_each_section_keeps_its_own_heading_name():
    code = "# Tool\n\nWhat it does.\n\n## Install\n\nHow to get it.\n"
    assert _heading_names(code) == ["Tool", "Install"]
