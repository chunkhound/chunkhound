"""Run command argument parser for ChunkHound CLI."""

import argparse
from pathlib import Path
from typing import Any, cast

from .common_arguments import add_common_arguments, add_config_arguments
from .doc_metadata import add_documented_argument, set_command_docs


def validate_batch_sizes(
    embedding_batch_size: int | None, db_batch_size: int | None, provider: str
) -> tuple[bool, str]:
    """Validate batch size arguments against provider limits and system constraints.

    Args:
        embedding_batch_size: Number of texts per embedding API request
            (None uses default)
        db_batch_size: Number of records per database transaction (None uses default)
        provider: Embedding provider name

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Use defaults if None
    if embedding_batch_size is None:
        embedding_batch_size = 50  # Default from EmbeddingConfig
    if db_batch_size is None:
        db_batch_size = 100  # Default from IndexingConfig
    # Provider-specific embedding batch limits
    embedding_limits: dict[str, tuple[int, int]] = {
        "openai": (1, 2048),
    }

    # Database batch limits (DuckDB optimized for large batches)
    db_limits = (1, 10000)

    # Validate embedding batch size
    if provider in embedding_limits:
        min_emb, max_emb = embedding_limits[provider]
        if not (min_emb <= embedding_batch_size <= max_emb):
            return (
                False,
                f"Embedding batch size {embedding_batch_size} invalid for provider "
                f"'{provider}'. Must be between {min_emb} and {max_emb}.",
            )
    else:
        # Default limits for unknown providers
        if not (1 <= embedding_batch_size <= 1000):
            return (
                False,
                f"Embedding batch size {embedding_batch_size} invalid. "
                f"Must be between 1 and 1000.",
            )

    # Validate database batch size
    min_db, max_db = db_limits
    if not (min_db <= db_batch_size <= max_db):
        return (
            False,
            f"Database batch size {db_batch_size} invalid. "
            f"Must be between {min_db} and {max_db}.",
        )

    return True, ""


def process_batch_arguments(args: argparse.Namespace) -> None:
    """Process and validate batch arguments, handle deprecation warnings.

    Args:
        args: Parsed command line arguments

    Raises:
        SystemExit: If batch size validation fails
    """
    import sys

    # Only process batch arguments if embedding config is present
    if not hasattr(args, "embedding_batch_size"):
        return

    # Handle backward compatibility - --batch-size maps to --embedding-batch-size
    batch_size = getattr(args, "batch_size", None)
    if batch_size is not None:
        print(
            f"WARNING: --batch-size is deprecated. "
            f"Use --embedding-batch-size instead.\n"
            f"         Using --embedding-batch-size {batch_size} based on "
            f"your --batch-size {batch_size}\n"
            f"         Consider also setting --db-batch-size for optimal performance",
            file=sys.stderr,
        )
        # Only override if embedding_batch_size is still default
        if args.embedding_batch_size == 100:  # Default value
            args.embedding_batch_size = batch_size

    # Validate batch sizes if all required arguments are present
    if hasattr(args, "db_batch_size"):
        is_valid, error_msg = validate_batch_sizes(
            args.embedding_batch_size,
            args.db_batch_size,
            getattr(args, "provider", "openai"),
        )

        if not is_valid:
            print(f"Error: {error_msg}", file=sys.stderr)
            sys.exit(1)


def add_run_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add run command subparser to the main parser.

    Args:
        subparsers: Subparsers object from the main argument parser

    Returns:
        The configured run subparser
    """
    run_parser = subparsers.add_parser(
        "index",
        help="Index directory for code search",
        description=(
            "Scan and index a directory for code search, "
            "generating embeddings for semantic search."
        ),
    )
    set_command_docs(
        run_parser,
        examples=(
            "chunkhound index",
            "chunkhound index /path/to/project",
            "chunkhound index --simulate",
            "chunkhound index --simulate --json",
            "chunkhound index --check-ignores --vs git",
        ),
        notes=(
            "`--simulate` is a dry run: it lists the files that would be indexed and "
            "does not change the database.",
        ),
    )

    # Optional positional argument with default to current directory
    run_parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Project directory to index (default: current directory)",
    )

    # Add common arguments
    add_common_arguments(run_parser)

    # Add config-specific arguments
    add_config_arguments(run_parser, ["database", "embedding", "indexing"])

    # Simulate mode as a flag to preserve backward-compatible positional path usage
    add_documented_argument(
        run_parser,
        "--simulate",
        action="store_true",
        help=(
            "Dry run: list the files that would be indexed, without changing "
            "the database"
        ),
        examples=("--simulate",),
    )
    add_documented_argument(
        run_parser,
        "--json",
        action="store_true",
        help="Print --simulate or --check-ignores results as JSON",
        examples=("--simulate --json",),
    )
    add_documented_argument(
        run_parser,
        "--all-discovered",
        action="store_true",
        help=(
            "With --simulate: list every discovered file, before files that "
            "are unchanged since the last index are removed"
        ),
    )
    add_documented_argument(
        run_parser,
        "--show-sizes",
        action="store_true",
        help="With --simulate: include file sizes in the text output",
    )
    add_documented_argument(
        run_parser,
        "--sort",
        choices=["path", "size", "size_desc"],
        default="path",
        help=(
            "With --simulate: sort by path, by size, or by size descending "
            "(largest first)"
        ),
        examples=("--sort size_desc",),
    )

    # Debug ignores: print ignore context for troubleshooting without breaking JSON output
    add_documented_argument(
        run_parser,
        "--debug-ignores",
        action="store_true",
        help=(
            "With --simulate: print the root directory, the active ignore sources, "
            "and the first 10 default excludes to stderr"
        ),
    )

    # Ignore decision diffing against external sentinels (initially: Git)
    add_documented_argument(
        run_parser,
        "--check-ignores",
        action="store_true",
        help=(
            "Compare ChunkHound's ignore decisions with git's, and report the files "
            "where they differ"
        ),
        examples=("--check-ignores --vs git",),
    )
    add_documented_argument(
        run_parser,
        "--vs",
        choices=["git"],
        default="git",
        help="Tool to compare with, for --check-ignores (default: git)",
    )

    # Startup profiling (timings for discovery, cleanup, change-scan)
    add_documented_argument(
        run_parser,
        "--profile-startup",
        action="store_true",
        help=(
            "Print timings for discovery, cleanup, and the change scan to stderr "
            "as JSON"
        ),
    )

    # Discovery backend (A/B experiments): default remains python
    add_documented_argument(
        run_parser,
        "--discovery-backend",
        choices=["auto", "python", "git", "git_only"],
        default=None,
        help=(
            "How to find files for this run: auto, python, git, or git_only "
            "(overrides the configured backend)"
        ),
    )

    # Performance diagnostics
    add_documented_argument(
        run_parser,
        "--perf-diagnostics",
        action="store_true",
        help="Record timing for each embedding batch and write an analysis report",
    )
    add_documented_argument(
        run_parser,
        "--perf-output",
        type=Path,
        default=None,
        help=(
            "Path for the performance report JSON "
            "(default: next to the database, with a timestamp)"
        ),
    )

    return cast(argparse.ArgumentParser, run_parser)


__all__: list[str] = ["add_run_subparser"]
