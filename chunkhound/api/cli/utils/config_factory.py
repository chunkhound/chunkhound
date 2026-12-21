"""Configuration factory for consolidated config loading and validation.

This module provides centralized functions to create and validate configuration
instances, eliminating duplication across CLI commands and MCP servers.
"""

import argparse
from pathlib import Path

from pydantic import ValidationError as PydanticValidationError

from chunkhound.core.config.config import Config
from chunkhound.core.config.database_config import DatabaseConfig
from chunkhound.core.config.indexing_config import IndexingConfig
from chunkhound.core.config.mcp_config import MCPConfig
from chunkhound.core.config.remote import run_remote_config_fetch
from chunkhound.core.config.research_config import ResearchConfig
from chunkhound.core.config.websearch_config import WebSearchConfig
from chunkhound.core.exceptions.core import UnsupportedDatabaseError

# Commands that resolve and open (or create) the project's DuckDB index. The
# leftover-LanceDB guard must not block commands that never touch it, such as
# fetchurl, websearch, calibrate, and `autodoc --assets-only`.
_INDEX_OPENING_COMMANDS = frozenset(
    {"index", "mcp", "search", "research", "map", "autodoc", "_daemon"}
)


def _opens_project_index(command: str, args: argparse.Namespace) -> bool:
    """Whether ``command`` opens or creates the project's DuckDB index."""
    if command not in _INDEX_OPENING_COMMANDS:
        return False
    if command == "autodoc" and getattr(args, "assets_only", False):
        return False
    return True


def _clean_config_error(exc: ValueError) -> str:
    """Format a ``Config`` construction failure for the user.

    A non-DuckDB provider surfaces as a pydantic ``ValidationError`` whose
    entries wrap ``UnsupportedDatabaseError``. Stringifying the pydantic error
    verbatim hides the human-readable removal message behind a header,
    ``input_value`` and a docs URL, so emit the wrapped messages instead.
    """
    if isinstance(exc, PydanticValidationError):
        wrapped = [
            str(error["ctx"]["error"])
            for error in exc.errors()
            if isinstance(
                (error.get("ctx") or {}).get("error"), UnsupportedDatabaseError
            )
        ]
        if wrapped:
            return "; ".join(wrapped)
    return str(exc)


def _fallback_config(args: argparse.Namespace) -> Config:
    """Construct a minimal config object when validated loading fails."""
    target_dir = getattr(args, "path", None)
    resolved_target = None
    if target_dir is not None:
        try:
            resolved_target = Path(target_dir).resolve()
        except (OSError, RuntimeError, TypeError, ValueError):
            resolved_target = None

    return Config.model_construct(
        database=DatabaseConfig(),
        embedding=None,
        llm=None,
        mcp=MCPConfig(),
        indexing=IndexingConfig(),
        research=ResearchConfig(),
        debug=False,
        target_dir=resolved_target,
        embeddings_disabled=bool(getattr(args, "no_embeddings", False)),
        websearch=WebSearchConfig.model_construct(),
    )


async def create_validated_config(
    args: argparse.Namespace, command: str
) -> tuple[Config, list[str]]:
    """Create and validate config for a specific command.

    This centralizes the config loading pattern that was duplicated across
    main.py, run.py, and mcp_server.py.

    Async so the remote-config pipeline can await inside without changing
    callers.

    Args:
        args: Parsed command-line arguments
        command: Command name for validation ('index', 'mcp')

    Returns:
        tuple: (config_instance, validation_errors)
    """
    # Remote-config pre-step: may rewrite the global JSON on disk so the
    # Config() call below observes the newly-fetched values. Silent on any
    # recoverable failure — only disk-write failures escalate (via sys.exit).
    # Internal subprocess commands are skipped inside the entry point itself.
    await run_remote_config_fetch(args, command)

    try:
        config = Config(args=args)
    except ValueError as exc:
        return _fallback_config(args), [_clean_config_error(exc)]

    validation_errors = config.validate_for_command(command, args)

    # Surface leftover-LanceDB / explicit .lancedb path errors as structured
    # config errors rather than letting them escape from a later get_db_path()
    # call with an unhandled traceback. Catch only UnsupportedDatabaseError —
    # a generic ValueError (e.g. an unset path) is not a config error for every
    # command and must not newly abort startup. Only commands that open the
    # project index are checked; the rest never resolve its path.
    if _opens_project_index(command, args):
        try:
            config.database.validate_db_path()
        except UnsupportedDatabaseError as exc:
            validation_errors.append(str(exc))

    return config, validation_errors


def create_config(args: argparse.Namespace) -> Config:
    """Create config without validation.

    Use this when validation isn't needed or will be done separately.

    Args:
        args: Parsed command-line arguments

    Returns:
        Config instance
    """
    return Config(args=args)


def create_default_config() -> Config:
    """Create config with defaults (no CLI args).

    Use this for fallback scenarios where args aren't available.

    Returns:
        Config instance with defaults
    """
    return Config()
