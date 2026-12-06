"""Map command argument parser for ChunkHound CLI."""

import argparse
from pathlib import Path
from typing import Any, cast

from .common_arguments import (
    _parse_audience,
    add_common_arguments,
    add_config_arguments,
)
from .doc_metadata import add_documented_argument, set_command_docs


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def add_map_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add map command subparser to the main parser.

    Args:
        subparsers: Subparsers object from the main argument parser

    Returns:
        The configured map subparser
    """
    map_parser = subparsers.add_parser(
        "map",
        help="Generate agent-facing docs for a folder",
        description=(
            "Generate agent-facing documentation for a folder using a two-phase "
            "pipeline: plan points of interest, then run deep research per point "
            "and write topic artifacts plus an index."
        ),
    )

    set_command_docs(
        map_parser,
        examples=(
            "chunkhound map /path/to/project --out docs/",
            "chunkhound map /path/to/project --out docs/ --plan",
            "chunkhound map /path/to/project --out docs/ --high -j 4",
        ),
        notes=(
            "`map` needs a database, an embedding provider for reranking, and an LLM "
            "provider. Set them in the configuration file, or with the flags on the "
            "configuration page.",
            "`path` must be inside the project that was indexed. Paths are resolved "
            "relative to the project root used for indexing.",
        ),
    )

    # Optional positional argument with default to current directory
    map_parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("."),
        help="Directory to document (default: current directory)",
    )

    # Add common arguments
    add_common_arguments(map_parser)

    # Code Mapper requires database, embedding (for reranking), and llm configuration
    add_config_arguments(map_parser, ["database", "embedding", "llm"])

    # Optional flag: stop after overview/points-of-interest phase
    add_documented_argument(
        map_parser,
        "--plan",
        "--overview-only",
        dest="overview_only",
        action="store_true",
        help=(
            "Only plan: list the points of interest and stop before the research "
            "and writing steps"
        ),
        examples=("--plan --out docs/",),
    )

    add_documented_argument(
        map_parser,
        "--audience",
        type=_parse_audience,
        default="balanced",
        help=(
            "Audience the generated topics are written for: technical, balanced "
            "(default), or end-user. 1, 2, and 3 also work"
        ),
        examples=("--audience end-user",),
    )

    add_documented_argument(
        map_parser,
        "--context",
        type=Path,
        default=None,
        help=(
            "Markdown or text file to use as the only planning context. When set, "
            "it replaces the context ChunkHound builds from the code (file lists "
            "and code snippets)"
        ),
    )

    # Mandatory output directory for per-topic documents and index
    add_documented_argument(
        map_parser,
        "--out",
        type=Path,
        required=True,
        dest="out",
        help=(
            "Output directory. Writes an index file and one markdown file per point "
            "of interest"
        ),
        examples=("--out docs/",),
    )

    # Optional: write a single combined markdown document (CLI overrides env when set)
    try:
        boolean_optional_action = argparse.BooleanOptionalAction
    except AttributeError:  # pragma: no cover - older Python
        boolean_optional_action = None

    if boolean_optional_action is not None:
        map_parser.add_argument(
            "--combined",
            action=boolean_optional_action,
            default=None,
            help=(
                "Also write one combined markdown file. Without this flag, the "
                "CH_CODE_MAPPER_WRITE_COMBINED environment variable decides"
            ),
        )
    else:
        map_parser.add_argument(
            "--combined",
            action="store_true",
            default=None,
            help=(
                "Also write one combined markdown file. Without this flag, the "
                "CH_CODE_MAPPER_WRITE_COMBINED environment variable decides"
            ),
        )

    map_parser.add_argument(
        "-j",
        "--jobs",
        type=_positive_int,
        default=None,
        help=(
            "Number of points of interest researched in parallel (default: from "
            "CH_CODE_MAPPER_POI_CONCURRENCY, or a built-in default)"
        ),
    )

    map_parser.set_defaults(comprehensiveness="medium")
    level_group = map_parser.add_mutually_exclusive_group()
    level_group.add_argument(
        "--minimal",
        action="store_const",
        const="minimal",
        dest="comprehensiveness",
        help="Same as --comprehensiveness minimal: 1 point of interest",
    )
    level_group.add_argument(
        "--low",
        action="store_const",
        const="low",
        dest="comprehensiveness",
        help="Same as --comprehensiveness low: 5 points of interest",
    )
    level_group.add_argument(
        "--medium",
        action="store_const",
        const="medium",
        dest="comprehensiveness",
        help="Same as --comprehensiveness medium: 10 points of interest (default)",
    )
    level_group.add_argument(
        "--high",
        action="store_const",
        const="high",
        dest="comprehensiveness",
        help="Same as --comprehensiveness high: 15 points of interest",
    )
    level_group.add_argument(
        "--ultra",
        action="store_const",
        const="ultra",
        dest="comprehensiveness",
        help="Same as --comprehensiveness ultra: 20 points of interest",
    )
    level_group.add_argument(
        "--comprehensiveness",
        choices=["minimal", "low", "medium", "high", "ultra"],
        help=(
            "How many points of interest to plan and how much code to sample: "
            "minimal, low, medium (default), high, or ultra"
        ),
    )

    return cast(argparse.ArgumentParser, map_parser)


__all__: list[str] = ["add_map_subparser"]
