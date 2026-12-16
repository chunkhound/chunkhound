"""Websearch command argument parser for ChunkHound CLI."""

import argparse
from typing import Any, cast

from chunkhound.utils.websearch_core import WEBSEARCH_LIMIT_MAX

from .common_arguments import add_common_arguments, add_config_arguments
from .doc_metadata import add_documented_argument, set_command_docs


def _limit_type(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be an integer, got {raw!r}") from None
    if not 1 <= value <= WEBSEARCH_LIMIT_MAX:
        raise argparse.ArgumentTypeError(
            f"must be between 1 and {WEBSEARCH_LIMIT_MAX}, got {value}"
        )
    return value


def add_websearch_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add websearch command subparser to the main parser."""
    p = subparsers.add_parser(
        "websearch",
        help="Search the web via configurable search engines",
        description=(
            "Search the web via configurable search engines (DuckDuckGo by "
            "default, with Bing fallback), fetch the top pages, and run deep "
            "research over the fetched content to produce a cited answer."
        ),
    )
    set_command_docs(
        p,
        examples=(
            'chunkhound websearch "OAuth refresh token rotation best practices"',
            'chunkhound websearch "Rust 2025 edition new features" --limit 50',
        ),
        notes=(
            "`websearch` needs an embedding provider, an LLM provider, and a reranker. "
            "See [Web Search](/docs/configuration/#web-search) for setup.",
        ),
    )

    p.add_argument(
        "query",
        help="Search query: natural language or keywords",
    )
    add_documented_argument(
        p,
        "--limit",
        type=_limit_type,
        default=30,
        metavar="N",
        help=(
            f"Maximum number of results to fetch (1 to {WEBSEARCH_LIMIT_MAX}, "
            "default: 30)"
        ),
        examples=("--limit 50",),
    )
    add_documented_argument(
        p,
        "--previous-query",
        default=None,
        metavar="Q",
        help=(
            "Earlier query in the same research topic. Steers the search toward new "
            "angles and frames the answer in that topic"
        ),
    )

    add_common_arguments(p)
    add_config_arguments(p, ["embedding", "llm", "research", "websearch"])

    return cast(argparse.ArgumentParser, p)


__all__: list[str] = ["add_websearch_subparser"]
