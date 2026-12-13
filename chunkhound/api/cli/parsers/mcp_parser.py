"""MCP command argument parser for ChunkHound CLI."""

import argparse
from pathlib import Path
from typing import Any, cast

from .common_arguments import add_common_arguments, add_config_arguments
from .doc_metadata import add_documented_argument, set_command_docs


def add_mcp_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add MCP command subparser to the main parser.

    Args:
        subparsers: Subparsers object from the main argument parser

    Returns:
        The configured MCP subparser
    """
    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Run Model Context Protocol server",
        description="Start the MCP server for integration with MCP-compatible clients",
    )
    set_command_docs(
        mcp_parser,
        examples=(
            "chunkhound mcp",
            "chunkhound mcp /path/to/project",
            "chunkhound mcp --transport http --port 5173",
            "chunkhound mcp --transport http --host 0.0.0.0 --port 5173 "
            '--auth-token "$TOKEN" --cors',
        ),
        notes=(
            "With `--transport http`, binding a non-loopback `--host` without "
            "`--auth-token` is refused at startup. `--cors` also needs `--auth-token`, "
            "and is ignored with stdio. Without a token "
            "any website open in the same browser could read from the HTTP transport, "
            "even on the default loopback host.",
            "For a project with its own `.chunkhound.json`, pass the project directory "
            "as the positional `path`. If you must use `--db`, use the exact "
            "`database.path` from that file, because a wrong subpath silently returns "
            "0 results.",
        ),
    )

    # Optional positional argument with default to current directory
    mcp_parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Project directory to serve (default: current directory)",
    )

    # Daemon mode control
    add_documented_argument(
        mcp_parser,
        "--no-daemon",
        action="store_true",
        help=(
            "Run in this process without the shared daemon (single-client mode). "
            "Implied by --stdio and by --read-only."
        ),
    )

    add_documented_argument(
        mcp_parser,
        "--read-only",
        action="store_true",
        help=(
            "Open the database read-only. Disables indexing and file watching, and "
            "runs without the daemon. DuckDB only."
        ),
        examples=("--read-only",),
    )

    # Add common arguments
    add_common_arguments(mcp_parser)

    # Add config-specific arguments - include LLM so MCP can override providers
    add_config_arguments(
        mcp_parser, ["database", "embedding", "indexing", "llm", "mcp"]
    )

    return cast(argparse.ArgumentParser, mcp_parser)


__all__: list[str] = ["add_mcp_subparser"]
