"""Argument parser utilities for ChunkHound CLI commands."""

import argparse

from .main_parser import create_main_parser, setup_subparsers
from .mcp_parser import add_mcp_subparser
from .run_parser import add_run_subparser
from .search_parser import add_search_subparser

__all__ = [
    "create_parser",
    "create_main_parser",
    "setup_subparsers",
    "add_auth_subparser",
    "add_run_subparser",
    "add_mcp_subparser",
    "add_search_subparser",
]


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the complete argument parser.

    Returns:
        Configured ArgumentParser instance
    """
    # Import parsers dynamically to avoid early loading
    from .auth_parser import add_auth_subparser
    from .calibrate_parser import add_calibrate_subparser
    from .code_mapper_parser import add_map_subparser
    from .daemon_parser import add_daemon_subparser
    from .fetchurl_parser import add_fetchurl_subparser
    from .mcp_parser import add_mcp_subparser
    from .research_parser import add_research_subparser
    from .run_parser import add_run_subparser
    from .search_parser import add_search_subparser
    from .websearch_parser import add_websearch_subparser

    parser = create_main_parser()
    subparsers = setup_subparsers(parser)

    # Add command subparsers
    add_run_subparser(subparsers)
    add_mcp_subparser(subparsers)
    add_search_subparser(subparsers)
    add_websearch_subparser(subparsers)
    add_fetchurl_subparser(subparsers)
    add_research_subparser(subparsers)
    add_map_subparser(subparsers)
    # Diagnose command retired; functionality lives under: index --check-ignores
    add_calibrate_subparser(subparsers)
    add_auth_subparser(subparsers)
    # Internal commands (hidden from help)
    add_daemon_subparser(subparsers)

    return parser
