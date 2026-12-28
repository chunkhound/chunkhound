"""Common CLI argument patterns shared across parsers."""

import argparse
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

from chunkhound.core.audience import parse_audience

# Set on arguments that come from a config model rather than the command itself.
CONFIG_SECTION_FLAG = "config_section_arg"

PATH_FILTER_HELP = (
    "Match whole path segments: a directory such as src/db/ can occur "
    "anywhere in the path; a file such as db/query.py must match the end"
)


def _parse_audience(value: str) -> str:
    try:
        return parse_audience(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def nonempty_path_filter(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("path filter must not be empty")
    return stripped


def add_remote_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Register --remote-config-url / --remote-config-auth-header on ``parser``.

    Shared between the top-level CLI (``add_common_arguments``) and the
    stdio/http MCP direct-invocation parsers (``add_common_mcp_arguments``)
    so the two surfaces cannot drift.
    """
    parser.add_argument(
        "--remote-config-url",
        type=str,
        default=None,
        help=(
            "URL to fetch remote configuration on startup. HTTPS required; "
            "http:// is accepted only for loopback hosts (localhost, "
            "127.0.0.0/8, ::1) as an escape hatch for local development."
        ),
    )
    parser.add_argument(
        "--remote-config-auth-header",
        type=str,
        default=None,
        help=(
            "Value for the Authorization header when fetching remote "
            "configuration. Supports ${VAR} interpolation against the "
            "environment at fetch time."
        ),
    )


def add_update_check_argument(parser: argparse.ArgumentParser) -> None:
    """Register --no-update-check on ``parser``.

    Shared by the CLI and the direct MCP server parsers, like
    ``add_remote_config_arguments``.
    """
    parser.add_argument(
        "--no-update-check",
        action="store_true",
        help="Do not check PyPI for a newer ChunkHound release",
    )


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add arguments common to all commands.

    Args:
        parser: Argument parser to add common arguments to
    """
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help=("Path to a configuration file. Same as setting CHUNKHOUND_CONFIG_FILE"),
    )
    add_remote_config_arguments(parser)
    add_update_check_argument(parser)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode",
    )


def add_config_arguments(parser: argparse.ArgumentParser, configs: list[str]) -> None:
    """Add CLI arguments for specified config sections.

    Every argument added here is tagged as a config-section argument, so the
    CLI reference docs can point to the configuration page instead of
    repeating these options in each command table.

    Args:
        parser: Argument parser to add config arguments to
        configs: List of config section names to include
    """
    if "database" in configs:
        from chunkhound.core.config.database_config import DatabaseConfig

        _add_section(parser, DatabaseConfig.add_cli_arguments, "database")

    if "embedding" in configs:
        from chunkhound.core.config.embedding_config import EmbeddingConfig

        _add_section(parser, EmbeddingConfig.add_cli_arguments, "embedding")

    if "indexing" in configs:
        from chunkhound.core.config.indexing_config import IndexingConfig

        _add_section(parser, IndexingConfig.add_cli_arguments, "indexing")

    if "mcp" in configs:
        from chunkhound.core.config.mcp_config import MCPConfig

        # The MCP transport flags are the mcp command's own interface, so they
        # stay untagged and appear in its command table.
        _add_section(
            parser, MCPConfig.add_cli_arguments, "mcp", keep_own=MCP_TRANSPORT_FLAGS
        )

    if "llm" in configs:
        from chunkhound.core.config.llm_config import LLMConfig

        _add_section(parser, LLMConfig.add_cli_arguments, "llm")

    if "fetchurl" in configs:
        from chunkhound.core.config.fetchurl_config import FetchUrlConfig

        _add_section(parser, FetchUrlConfig.add_cli_arguments, "fetchurl")

    if "research" in configs:
        from chunkhound.core.config.research_config import ResearchConfig

        _add_section(parser, ResearchConfig.add_cli_arguments, "research")

    if "websearch" in configs:
        from chunkhound.core.config.websearch_config import WebSearchConfig

        _add_section(parser, WebSearchConfig.add_cli_arguments, "websearch")


# Flags defined by MCPConfig that belong to the `mcp` command itself.
MCP_TRANSPORT_FLAGS = frozenset(
    {
        "--stdio",
        "--show-setup",
        "--transport",
        "--host",
        "--port",
        "--auth-token",
        "--cors",
    }
)


def _add_section(
    parser: argparse.ArgumentParser,
    add_arguments: Any,
    section: str,
    keep_own: frozenset[str] = frozenset(),
) -> None:
    """Run one config section's add_cli_arguments and tag the arguments it adds.

    The tag holds the section name (e.g. "llm"). Arguments whose flags are in
    ``keep_own`` are left untagged.
    """
    before = set(map(id, parser._actions))
    add_arguments(parser)
    for action in parser._actions:
        if id(action) in before:
            continue
        if keep_own and keep_own.intersection(action.option_strings):
            continue
        setattr(action, CONFIG_SECTION_FLAG, section)


def build_forwarded_argv(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    skip_dests: AbstractSet[str] = frozenset(),
) -> list[str]:
    """Serialize *args* flags for actions registered on *parser* as argv tokens."""
    forwarded: list[str] = []
    # _actions is a private but stable CPython attribute; no public API exposes
    # the full action list needed for argv reconstruction.
    for action in parser._actions:  # type: ignore[attr-defined]
        if not action.option_strings:
            continue  # positional — skip
        dest = action.dest
        if dest in skip_dests:
            continue
        val = getattr(args, dest, None)
        if val is None:
            continue
        flag = action.option_strings[0]
        if isinstance(action, argparse.BooleanOptionalAction):
            if val == action.default:
                continue
            if val:
                forwarded.append(flag)
            else:
                no_flag = next(
                    s for s in action.option_strings if s.startswith("--no-")
                )
                forwarded.append(no_flag)
        elif action.const is True or action.const is False:
            # store_true / store_false: forward only when flipped from the default.
            if val != action.default:
                forwarded.append(flag)
        elif isinstance(val, list):
            if val != action.default:
                for item in val:
                    forwarded.extend([flag, str(item)])
        else:
            if val != action.default:
                # Resolve Paths so the child process gets an absolute path
                # independent of the parent's CWD (subprocess may differ).
                resolved = val.resolve() if isinstance(val, Path) else val
                forwarded.extend([flag, str(resolved)])
    return forwarded


def add_git_diff_arguments(parser: argparse.ArgumentParser) -> None:
    """Add mutually-exclusive git commit-range arguments for search and research."""
    diff_group = parser.add_mutually_exclusive_group()
    diff_group.add_argument(
        "--commit-range",
        type=str,
        default=None,
        dest="commit_range",
        help=(
            "Limit to changes in a git revision range, such as HEAD~10..HEAD "
            "or v1.0..v2.0"
        ),
    )
    diff_group.add_argument(
        "--commit-hash",
        type=str,
        default=None,
        dest="commit_hash",
        help="Limit to the changes introduced by one commit",
    )
    diff_group.add_argument(
        "--last-n",
        type=int,
        default=None,
        dest="last_n_commits",
        help=(
            "Limit to the last N commits reachable from HEAD. A value above the "
            "available history covers all of it. Merged branches can add more "
            "commits than N"
        ),
    )
    parser.add_argument(
        "--vector-source",
        choices=["diff", "db", "both"],
        default="diff",
        dest="vector_source",
        help=(
            "With a commit option: search only the changed code (diff, the default), "
            "the changed code plus the indexed database (both), or only the indexed "
            "database (db)"
        ),
    )
