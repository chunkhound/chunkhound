"""Fetchurl command argument parser for ChunkHound CLI."""

import argparse
from typing import Any, cast

from .common_arguments import add_common_arguments, add_config_arguments
from .doc_metadata import add_documented_argument, set_command_docs


def add_fetchurl_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add fetchurl command subparser to the main parser."""
    p = subparsers.add_parser(
        "fetchurl",
        help="Fetch a single URL and produce a focused Markdown answer",
        description=(
            "Fetch a single URL (HTML or PDF), extract content, and produce "
            "a Markdown answer. Requires configured LLM and reranker."
        ),
    )
    set_command_docs(
        p,
        examples=(
            "chunkhound fetchurl https://example.com/spec.html",
            "chunkhound fetchurl https://example.com/rfc.pdf "
            '-q "how are retries bounded?"',
        ),
        notes=(
            "`fetchurl` needs an LLM provider and a reranker. See "
            "[Fetch URL](/docs/configuration/#fetch-url) for setup.",
            "Hosts that resolve to loopback, private, link-local, reserved, multicast, "
            "or unspecified addresses are rejected.",
        ),
    )

    p.add_argument(
        "url",
        help="Page to fetch: an http:// or https:// URL, HTML or PDF",
    )
    add_documented_argument(
        p,
        "--query",
        "-q",
        dest="query",
        default="",
        metavar="TEXT",
        help=(
            "Question to focus the extraction on. On long pages, this also turns "
            "on reranking (default: no question)"
        ),
        examples=('--query "how are retries bounded?"',),
    )

    add_common_arguments(p)
    add_config_arguments(p, ["fetchurl", "embedding", "llm"])

    return cast(argparse.ArgumentParser, p)
