"""Research command argument parser for ChunkHound CLI."""

import argparse
from pathlib import Path
from typing import Any, cast

from .common_arguments import (
    add_common_arguments,
    add_config_arguments,
    add_git_diff_arguments,
    nonempty_path_filter,
)
from .doc_metadata import add_documented_argument, set_command_docs


def add_research_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add research command subparser to the main parser.

    Args:
        subparsers: Subparsers object from the main argument parser

    Returns:
        The configured research subparser
    """
    research_parser = subparsers.add_parser(
        "research",
        help="Perform deep code research",
        description=(
            "Answer complex questions about codebase architecture and patterns. "
            "Synthesis budgets scale automatically based on repository size."
        ),
    )
    set_command_docs(
        research_parser,
        examples=(
            'chunkhound research "How does the auth system work?"',
            'chunkhound research "How are database migrations handled?" '
            "--path-filter src/db/",
            'chunkhound research "Summarize behavior changes for reviewers" '
            "--commit-range main..HEAD",
            'chunkhound research "What changed in billing since v2.4?" '
            "--commit-range v2.4..HEAD",
        ),
        notes=(
            "`research` needs an embedding provider for reranking and an LLM provider "
            "for the answer. The configuration page explains how to set them up.",
        ),
    )

    # Required query argument
    research_parser.add_argument(
        "query",
        help="Question to research about the codebase",
    )

    # Optional positional argument with default to current directory
    research_parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Directory path to research (default: current directory)",
    )

    add_documented_argument(
        research_parser,
        "--path-filter",
        type=nonempty_path_filter,
        help=(
            "Match whole path segments: a directory such as src/db/ can occur "
            "anywhere in the path; a file such as db/query.py must match the end"
        ),
        examples=("--path-filter src/db/",),
    )

    add_documented_argument(
        research_parser,
        "--previous-query",
        type=str,
        default=None,
        help=(
            "Earlier question in the same topic. The answer is framed in that "
            "topic's context. It does not change which code is searched"
        ),
        examples=('--previous-query "How does the auth system work?"',),
    )

    # Git diff / commit-range arguments
    add_git_diff_arguments(research_parser)

    # Add common arguments
    add_common_arguments(research_parser)

    # Add config-specific arguments: database, embedding (reranking), llm, research
    add_config_arguments(research_parser, ["database", "embedding", "llm", "research"])

    return cast(argparse.ArgumentParser, research_parser)


__all__: list[str] = ["add_research_subparser"]
