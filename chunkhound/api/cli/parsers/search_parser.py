"""Search command argument parser for ChunkHound CLI."""

import argparse
from pathlib import Path
from typing import Any, cast

from .common_arguments import (
    PATH_FILTER_HELP,
    add_common_arguments,
    add_config_arguments,
    add_git_diff_arguments,
)
from .doc_metadata import add_documented_argument, set_command_docs


def add_search_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add search command subparser to the main parser.

    Args:
        subparsers: Subparsers object from the main argument parser

    Returns:
        The configured search subparser
    """
    search_parser = subparsers.add_parser(
        "search",
        help="Search indexed codebase",
        description="Perform semantic or regex search on indexed code",
    )
    set_command_docs(
        search_parser,
        examples=(
            'chunkhound search "authentication flow"',
            'chunkhound search --regex "def.*auth"',
            'chunkhound search "database connection" --path-filter src/db/',
            'chunkhound search "retry logic" --chunk-type function --language python',
            'chunkhound search "error handling" --page-size 5 --offset 10',
            'chunkhound search "database migration" --commit-range main..HEAD',
        ),
        notes=(
            "Pass the project directory as the positional `path` so its "
            "`.chunkhound.json` resolves. A wrong `--db` subpath silently returns "
            "0 results, so verify with a regex search first.",
            "`--regex` ignores git diff flags (`--last-n`, `--commit-range`, "
            "`--commit-hash`). For diff-scoped search, use semantic search (default).",
        ),
    )

    # Required query argument
    search_parser.add_argument(
        "query",
        help="Search query (text for semantic search, pattern for regex search)",
    )

    # Optional positional argument with default to current directory
    search_parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Directory path to search (default: current directory)",
    )

    # Search type - mutually exclusive group
    search_type = search_parser.add_mutually_exclusive_group()
    search_type.add_argument(
        "--semantic",
        action="store_true",
        help="Perform semantic search (default)",
    )
    search_type.add_argument(
        "--single-hop",
        action="store_true",
        help="Force single-hop semantic search",
    )
    search_type.add_argument(
        "--multi-hop",
        action="store_true",
        help="Force multi-hop semantic search",
    )
    search_type.add_argument(
        "--regex",
        action="store_true",
        help="Perform regex pattern search",
    )

    # Search parameters (matching MCP server parameters)
    add_documented_argument(
        search_parser,
        "--page-size",
        type=int,
        default=10,
        help="Number of results per page (default: 10)",
        examples=("--page-size 5",),
    )
    add_documented_argument(
        search_parser,
        "--offset",
        type=int,
        default=0,
        help="Starting offset for pagination (default: 0)",
        examples=("--offset 10",),
    )
    add_documented_argument(
        search_parser,
        "--path-filter",
        type=str,
        help=PATH_FILTER_HELP,
        examples=("--path-filter src/db/",),
    )

    add_documented_argument(
        search_parser,
        "--chunk-type",
        dest="chunk_types",
        action="append",
        metavar="TYPE",
        help="Only show chunks of this type, such as function, method or class "
        "(can be specified multiple times)",
        examples=("--chunk-type function --chunk-type method",),
    )
    add_documented_argument(
        search_parser,
        "--language",
        dest="languages",
        action="append",
        metavar="LANGUAGE",
        help="Only show chunks of files in this language, such as python "
        "(can be specified multiple times)",
        examples=("--language python",),
    )

    # Git diff / commit-range arguments
    add_git_diff_arguments(search_parser)

    # Add common arguments
    add_common_arguments(search_parser)

    # Add config-specific arguments - only database and embedding needed for search
    add_config_arguments(search_parser, ["database", "embedding"])

    return cast(argparse.ArgumentParser, search_parser)


__all__: list[str] = ["add_search_subparser"]
