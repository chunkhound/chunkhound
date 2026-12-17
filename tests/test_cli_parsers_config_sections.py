"""Contract tests for add_config_arguments / _add_section.

Regression test for the websearch config section being misplaced inside
_add_section (NameError on configs): the section must build and its arguments
must be tagged so the CLI reference docs can link to the configuration page.
"""

import argparse

from chunkhound.api.cli.parsers import create_parser
from chunkhound.api.cli.parsers.common_arguments import (
    CONFIG_SECTION_FLAG,
    add_config_arguments,
)


def test_create_parser_builds():
    # End-to-end: the full CLI parser must build, as the site CI requires.
    assert create_parser()._actions


def test_websearch_section_registers_tagged_arguments():
    parser = argparse.ArgumentParser()
    add_config_arguments(parser, ["websearch"])
    tagged = [
        a
        for a in parser._actions
        if getattr(a, CONFIG_SECTION_FLAG, None) == "websearch"
    ]
    assert tagged
