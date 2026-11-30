"""Calibrate command argument parser for ChunkHound CLI."""

import argparse
from typing import Any, cast

from .common_arguments import add_common_arguments, add_config_arguments
from .doc_metadata import add_documented_argument, set_command_docs


def add_calibrate_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add calibrate command subparser to the main parser.

    Args:
        subparsers: Subparsers object from the main argument parser

    Returns:
        The configured calibrate subparser
    """
    calibrate_parser = subparsers.add_parser(
        "calibrate",
        help="Calibrate batch sizes for optimal performance",
        description=(
            "Benchmark embedding and reranking operations to find optimal batch sizes "
            "for your hardware configuration. Tests different batch sizes and measures "
            "throughput and latency to provide performance-tuned recommendations."
        ),
    )

    set_command_docs(
        calibrate_parser,
        examples=(
            "chunkhound calibrate",
            "chunkhound calibrate --embedding-batch-sizes 64 128 256 512",
            "chunkhound calibrate --output-format json --output-file calibration.json",
        ),
        notes=(
            "`calibrate` runs real embedding and reranking requests, so it needs a "
            "configured provider. The configuration page explains how to set one up.",
        ),
    )

    # Batch size ranges to test
    add_documented_argument(
        calibrate_parser,
        "--embedding-batch-sizes",
        nargs="+",
        type=int,
        default=[32, 64, 128, 256, 512],
        help=(
            "Embedding batch sizes to test, as a list of numbers "
            "(default: 32 64 128 256 512)"
        ),
        examples=("--embedding-batch-sizes 64 128 256 512",),
    )

    add_documented_argument(
        calibrate_parser,
        "--reranking-batch-sizes",
        nargs="+",
        type=int,
        default=[32, 64, 96, 128],
        help=(
            "Reranking batch sizes to test, as a list of numbers "
            "(default: 32 64 96 128)"
        ),
    )

    # Test parameters
    add_documented_argument(
        calibrate_parser,
        "--test-document-count",
        type=int,
        default=500,
        help="Number of test documents to process in each run (default: 500)",
    )

    add_documented_argument(
        calibrate_parser,
        "--num-test-runs",
        type=int,
        default=5,
        help="Number of timed runs for each batch size (default: 5)",
    )

    # Output format
    add_documented_argument(
        calibrate_parser,
        "--output-format",
        choices=["text", "json"],
        default="text",
        help="Format for the results (default: text)",
        examples=("--output-format json",),
    )

    add_documented_argument(
        calibrate_parser,
        "--output-file",
        help=(
            "Write the results to this file. Use JSON to generate a configuration "
            "from them"
        ),
        examples=("--output-file calibration.json",),
    )

    # Add common arguments
    add_common_arguments(calibrate_parser)

    # Add config-specific arguments - only embedding needed
    add_config_arguments(calibrate_parser, ["embedding"])

    return cast(argparse.ArgumentParser, calibrate_parser)


__all__: list[str] = ["add_calibrate_subparser"]
