"""Contract tests for add_config_arguments / _add_section.

Guards the config-section argument registry: every section list used by real
parsers must build, and each section's arguments must be tagged so the CLI
reference docs can link to the configuration page. Regression test for the
websearch section being misplaced inside _add_section (NameError on configs).
"""

import argparse

import pytest

from chunkhound.api.cli.parsers import create_parser
from chunkhound.api.cli.parsers.common_arguments import (
    CONFIG_SECTION_FLAG,
    add_config_arguments,
)

# Distinct section lists as passed by real parsers (run, search, research,
# websearch, fetchurl, calibrate, daemon, code-mapper, autodoc, mcp).
REAL_SECTION_LISTS = [
    ["database", "embedding", "indexing"],
    ["fetchurl", "embedding", "llm"],
    ["embedding"],
    ["database", "embedding"],
    ["database", "embedding", "llm", "research"],
    ["embedding", "llm", "research", "websearch"],
    ["database", "embedding", "indexing", "llm", "mcp"],
    ["database", "embedding", "llm"],
    ["llm"],
]

ALL_SECTIONS = [
    "database",
    "embedding",
    "indexing",
    "llm",
    "mcp",
    "fetchurl",
    "research",
    "websearch",
]

# mcp is excluded here: its transport flags are the mcp command's own
# interface and are intentionally left untagged (keep_own).
TAGGED_SECTIONS = [s for s in ALL_SECTIONS if s != "mcp"]


def _tagged_actions(parser: argparse.ArgumentParser, section: str) -> list:
    return [
        a for a in parser._actions if getattr(a, CONFIG_SECTION_FLAG, None) == section
    ]


@pytest.mark.parametrize("sections", REAL_SECTION_LISTS + [[s] for s in ALL_SECTIONS])
def test_add_config_arguments_builds_for_section_lists(sections):
    parser = argparse.ArgumentParser()
    add_config_arguments(parser, sections)
    assert parser._actions


def test_each_section_registers_tagged_arguments():
    for section in TAGGED_SECTIONS:
        parser = argparse.ArgumentParser()
        add_config_arguments(parser, [section])
        tagged = _tagged_actions(parser, section)
        assert tagged, f"{section} registered no tagged arguments"


def test_create_parser_builds():
    # End-to-end: the full CLI parser must build, as the site CI requires.
    assert create_parser()._actions
