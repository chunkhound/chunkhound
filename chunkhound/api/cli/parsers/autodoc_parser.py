"""AutoDoc site generation command argument parser."""

import argparse
from pathlib import Path
from typing import Any, cast

from .common_arguments import (
    _parse_audience,
    add_common_arguments,
    add_config_arguments,
)
from .doc_metadata import add_documented_argument, set_command_docs


def add_autodoc_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Add AutoDoc site generator subparser to the main parser."""
    site_parser = subparsers.add_parser(
        "autodoc",
        help="Generate an AutoDoc Astro site from AutoDoc outputs",
        description=(
            "Transform an existing AutoDoc output folder into a polished "
            "Astro documentation site with a final technical-writer cleanup pass."
        ),
    )
    set_command_docs(
        site_parser,
        examples=(
            "chunkhound autodoc map-output/ --out-dir docs-site/",
            "chunkhound autodoc --assets-only --out-dir docs-site/",
            "chunkhound autodoc --out-dir docs-site/ --map-out-dir map-output/ "
            "--map-comprehensiveness high",
        ),
        notes=(
            "If the `map-in` folder has no index, AutoDoc offers to run `map` first, "
            "but only in an interactive terminal. `--map-out-dir` sets where that run "
            "writes its maps. In scripts, run `chunkhound map` first, then pass its "
            "output folder as `map-in`.",
            "`--assets-only` needs a site that was already generated into `--out-dir`.",
        ),
    )

    site_parser.add_argument(
        "map_in",
        metavar="map-in",
        nargs="?",
        type=Path,
        default=None,
        help=(
            "Folder with the Code Mapper output (an index file and topic files). "
            "If omitted, AutoDoc offers to run `map` first (interactive terminals only)"
        ),
    )

    site_parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Folder where the Astro site is written",
    )

    add_documented_argument(
        site_parser,
        "--force",
        "-f",
        action="store_true",
        help=(
            "Replace existing generated topic pages in --out-dir. If "
            "src/pages/topics exists, required for non-interactive runs; "
            "not needed for initial generation."
        ),
    )

    add_documented_argument(
        site_parser,
        "--assets-only",
        action="store_true",
        help=(
            "Refresh only the layout, styles, and config in --out-dir. Keeps the "
            "existing topic pages"
        ),
        examples=("--assets-only --out-dir docs-site/",),
    )

    add_documented_argument(
        site_parser,
        "--site-title",
        type=str,
        help="Replace the generated site title",
    )

    add_documented_argument(
        site_parser,
        "--site-tagline",
        type=str,
        help="Replace the generated site tagline",
    )

    site_parser.add_argument(
        "--cleanup-mode",
        choices=["llm"],
        default="llm",
        help="Cleanup pass for the generated docs (only llm is supported)",
    )

    site_parser.add_argument(
        "--cleanup-batch-size",
        type=int,
        default=4,
        help="Topic sections sent per LLM cleanup batch (default: 4)",
    )

    site_parser.add_argument(
        "--cleanup-max-tokens",
        type=int,
        default=4096,
        help="Maximum completion tokens per cleanup response (default: 4096)",
    )

    site_parser.add_argument(
        "--audience",
        type=_parse_audience,
        default="balanced",
        help=(
            "Audience for the generated docs, used by the LLM cleanup only: "
            "technical, balanced (default), or end-user. 1, 2, and 3 also work"
        ),
    )

    site_parser.add_argument(
        "--index-pattern",
        action="append",
        dest="index_patterns",
        help=(
            "Override index filename glob(s). Can be provided multiple times, "
            "e.g. --index-pattern '*_autodoc_index.md'."
        ),
    )

    site_parser.add_argument(
        "--map-out-dir",
        type=Path,
        help=(
            "When AutoDoc offers to run Code Mapper automatically (because the "
            "provided `map-in` directory does not contain an index), write the "
            "generated map outputs to this directory. If omitted, AutoDoc will prompt "
            "(TTY only)."
        ),
    )

    map_level_group = site_parser.add_mutually_exclusive_group()
    map_level_group.add_argument(
        "--map-minimal",
        action="store_const",
        const="minimal",
        dest="map_comprehensiveness",
        help="Same as --map-comprehensiveness minimal",
    )
    map_level_group.add_argument(
        "--map-low",
        action="store_const",
        const="low",
        dest="map_comprehensiveness",
        help="Same as --map-comprehensiveness low",
    )
    map_level_group.add_argument(
        "--map-medium",
        action="store_const",
        const="medium",
        dest="map_comprehensiveness",
        help="Same as --map-comprehensiveness medium",
    )
    map_level_group.add_argument(
        "--map-high",
        action="store_const",
        const="high",
        dest="map_comprehensiveness",
        help="Same as --map-comprehensiveness high",
    )
    map_level_group.add_argument(
        "--map-ultra",
        action="store_const",
        const="ultra",
        dest="map_comprehensiveness",
        help="Same as --map-comprehensiveness ultra",
    )
    map_level_group.add_argument(
        "--map-comprehensiveness",
        choices=["minimal", "low", "medium", "high", "ultra"],
        dest="map_comprehensiveness",
        help=(
            "Mapping depth for the maps that AutoDoc runs for you. If omitted, "
            "AutoDoc asks (interactive terminals only)"
        ),
    )

    site_parser.add_argument(
        "--map-audience",
        type=_parse_audience,
        default=None,
        help=(
            "When AutoDoc offers to run Code Mapper automatically, controls the "
            "intended audience for generated map topics. If omitted, AutoDoc will "
            "prompt (TTY only). Accepted: 1|2|3 or technical|balanced|end-user."
        ),
    )

    site_parser.add_argument(
        "--map-context",
        type=Path,
        default=None,
        help=(
            "When AutoDoc offers to run Code Mapper automatically, pass a context "
            "file through to Code Mapper planning as `chunkhound map --context ...`. "
            "If omitted, AutoDoc will prompt (TTY only)."
        ),
    )

    add_common_arguments(site_parser)
    add_config_arguments(site_parser, ["llm"])

    return cast(argparse.ArgumentParser, site_parser)


__all__: list[str] = ["add_autodoc_subparser"]
