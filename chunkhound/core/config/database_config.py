"""Database configuration for ChunkHound.

This module provides database-specific configuration with support for
multiple database providers and storage backends.
"""

import argparse
import os
import warnings
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_EXPLICIT_DB_SUFFIXES = {".db", ".duckdb"}
_CHUNKS_DB_FILENAME = "chunks.db"
_LEGACY_DB_FILENAME = "db"


class DatabaseConfig(BaseModel):
    """Database configuration with support for multiple providers.

    Configuration can be provided via:
    - Environment variables (CHUNKHOUND_DATABASE_*)
    - Configuration files
    - CLI arguments
    - Default values
    """

    model_config = ConfigDict(validate_assignment=True)

    # Database location
    path: Path | None = Field(default=None, description="Path to database directory")

    # Provider selection
    provider: str = Field(
        default="duckdb", description="Database provider to use (DuckDB only)"
    )

    # Disk usage limits
    max_disk_usage_mb: float | None = Field(
        default=None,
        ge=0.0,
        description="Maximum database size in MB before indexing is stopped (None = no limit)",
        json_schema_extra={
            "docs": "Max DB size in MB before indexing stops (CLI flag uses GB)"
        },
    )

    # Read-only mode. The --read-only flag is registered only on the mcp
    # subparser; Config.validate_for_command rejects read_only=True for any
    # non-mcp subcommand and for any provider other than DuckDB, so JSON/env
    # config cannot silently break writers or open an unsupported provider.
    read_only: bool = Field(
        default=False,
        description=(
            "Open DB read-only; reject all writes. MCP + DuckDB only "
            "(validator rejects other commands/providers). Precedence: "
            "CLI --read-only > CHUNKHOUND_DATABASE__READ_ONLY > JSON. "
            "CLI can only set True; use the env var (false) or edit JSON "
            "to disable a persisted setting."
        ),
    )

    # Compaction / fragmentation management
    fragmentation_threshold_pct: float | None = Field(
        default=30.0,
        ge=0.0,
        description="Background/auto-compaction trigger: percentage overhead of "
        "file size above the provider's estimated minimum live size. "
        "30 = compact when the DB is ~30% larger than live data. "
        "0 = compact whenever any overhead exists, None = never auto-compact. "
        "Does not disable the fixed compaction boundaries in chunkhound index.",
        json_schema_extra={
            "docs": (
                "Background/auto-compaction trigger: file-size overhead above the "
                "provider's estimated live DB size (%). 30 = compact when the DB is "
                "~30% larger than live data. 0 = always, null = never. This does not "
                "disable the fixed `chunkhound index` compaction boundaries. CLI: "
                "`--fragmentation-threshold-pct`."
            )
        },
    )

    # Serial executor operation timeout (execute_sync waits only)
    execute_timeout_seconds: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Timeout for synchronous serial DB executor waits (seconds). "
            "Applies to execute_sync / _execute_in_db_thread_sync only; "
            "async dispatch (execute_async) remains unbounded. "
            "None = built-in defaults (30s normal, 660s compaction). "
            "When set, replaces both defaults for every sync operation "
            "including compaction. "
            "Env: CHUNKHOUND_DATABASE__EXECUTE_TIMEOUT_SECONDS or legacy "
            "CHUNKHOUND_DB_EXECUTE_TIMEOUT. CLI: --db-execute-timeout."
        ),
        json_schema_extra={
            "docs": (
                "Timeout for **synchronous** serial DB executor waits (`execute_sync` "
                "/ `_execute_in_db_thread_sync`) in seconds. `null` = built-in "
                "defaults (30s normal ops, 660s compaction). When set, replaces both "
                "defaults for every sync operation including compaction, HNSW rebuild, "
                "and queries. Does **not** apply to async dispatch (`execute_async`), "
                "which remains unbounded. CLI: `--db-execute-timeout`. Env: "
                "`CHUNKHOUND_DATABASE__EXECUTE_TIMEOUT_SECONDS` (or legacy "
                "`CHUNKHOUND_DB_EXECUTE_TIMEOUT`)."
            )
        },
    )

    # Bound on waiting for queued database work at shutdown and cancel
    shutdown_drain_timeout_seconds: float = Field(
        default=10.0,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Seconds to wait for queued database work when closing the "
            "database. After that, a warning names the stuck operation and the "
            "database is left unusable instead of waiting forever; a second "
            "Ctrl-C during the wait exits at once. "
            "Env: CHUNKHOUND_DATABASE__SHUTDOWN_DRAIN_TIMEOUT_SECONDS. "
            "CLI: --db-shutdown-drain-timeout."
        ),
    )

    @field_validator("path")
    def validate_path(cls, v: Path | None) -> Path | None:
        """Convert string paths to Path objects."""
        if v is not None and not isinstance(v, Path):
            return Path(v)
        return v

    @field_validator("provider")
    def validate_provider(cls, v: str) -> str:
        """Validate database provider selection."""
        if v != "duckdb":
            from chunkhound.core.exceptions.core import UnsupportedDatabaseError

            raise UnsupportedDatabaseError(v)
        return v

    @model_validator(mode="before")
    @classmethod
    def _warn_legacy_lancedb_keys(cls, data: Any) -> Any:
        """Warn about legacy LanceDB settings instead of silently ignoring them.

        These keys were removed along with the LanceDB provider. UserWarning
        (not DeprecationWarning) is used so the message is shown in normal CLI
        runs; Python's default filter drops DeprecationWarning outside
        ``__main__``, and this fires from a pydantic validator.
        """
        if isinstance(data, dict):
            legacy_keys = [
                "lancedb_index_type",
                "lancedb_optimize_fragment_threshold",
            ]
            found = [key for key in legacy_keys if key in data]
            if found:
                warnings.warn(
                    f"Legacy LanceDB settings are ignored and will become errors: "
                    f"{', '.join(sorted(found))}. "
                    "Remove them from your config; ChunkHound supports DuckDB only.",
                    UserWarning,
                    stacklevel=2,
                )
        return data

    def get_db_path(self, create_dirs: bool = True) -> Path:
        """Return the database location, rejecting a pre-7.0.0 LanceDB index.

        See ``_reject_leftover_lancedb_index``: a project indexed with LanceDB
        before 7.0.0 has no ``chunks.db``, so resolving to one would create a
        silent, empty index.
        """
        # Reject an explicit .lancedb path before resolving: resolution
        # creates directories, and must not create a foo.lancedb/chunks.db.
        configured = self.path
        if (
            configured is not None
            and str(configured) != ":memory:"
            and configured.suffix.lower() == ".lancedb"
        ):
            from chunkhound.core.exceptions.core import UnsupportedDatabaseError

            raise UnsupportedDatabaseError("lancedb", index_path=configured)
        resolved = self._resolve_db_path(create_dirs=create_dirs)
        self._reject_leftover_lancedb_index(resolved)
        return resolved

    def validate_db_path(self) -> Path:
        """Validate the database path without creating directories.

        Used during config validation so leftover-LanceDB detection runs
        once and surfaces as a structured config error instead of escaping
        from a later ``get_db_path()`` call.
        """
        return self.get_db_path(create_dirs=False)

    def _reject_leftover_lancedb_index(self, resolved: Path) -> None:
        """Reject a leftover LanceDB index, unless a live DuckDB one exists.

        The guard exists because resolving to ``chunks.db`` in a former LanceDB
        project would silently create an empty index. When a usable DuckDB file
        is already present, the legacy directory is stale rather than
        load-bearing, so it is reported as a warning instead of blocking all
        commands.
        """
        from loguru import logger

        from chunkhound.core.exceptions.core import UnsupportedDatabaseError

        candidate = self._find_lancedb_leftover(resolved)
        if candidate is None:
            return
        if resolved.exists():
            logger.warning(
                "Ignoring stale LanceDB directory '{}' — using the existing "
                "DuckDB index '{}'. Delete the stale directory when convenient.",
                candidate,
                resolved,
            )
            return
        raise UnsupportedDatabaseError("lancedb", index_path=candidate)

    @staticmethod
    def _find_lancedb_leftover(resolved: Path) -> Path | None:
        """Return the leftover LanceDB path for ``resolved``, or None.

        Matches the exact legacy sibling ``<parent>/lancedb.lancedb``, the
        default nested layout ``<parent>/db/lancedb.lancedb``, and any layout
        whose ancestor directory is named ``*.lancedb`` (for example
        ``--db ./lancedb.lancedb/chunks.db``).
        """
        if str(resolved) == ":memory:":
            return None
        parent = resolved.parent if resolved.suffix else resolved
        sibling = parent / "lancedb.lancedb"
        if sibling.is_dir():
            return sibling
        # A directory-style ``--db <root>`` resolves to ``<root>/chunks.db``,
        # but a former LanceDB index lived at ``<root>/db/lancedb.lancedb``.
        if resolved.name == _CHUNKS_DB_FILENAME:
            nested = resolved.parent / _LEGACY_DB_FILENAME / "lancedb.lancedb"
            if nested.is_dir():
                return nested
        for ancestor in resolved.parents:
            if ancestor.name.lower().endswith(".lancedb"):
                return ancestor
        return None

    def _resolve_db_path(self, create_dirs: bool = True) -> Path:
        """Get the actual database location for the configured provider.

        Returns the final path used by the provider, including all
        provider-specific transformations:
        - DuckDB: path/chunks.db for directory paths, explicit .db/.duckdb
          files and existing legacy files directly, or :memory: for in-memory.
          A directory without chunks.db that is the parent of an existing
          index (`--db .chunkhound`) resolves to that index: the legacy
          flat file path/db, or the default layout's path/db/chunks.db

        This is the authoritative source for database location checks.
        """
        if self.path is None:
            raise ValueError("Database path not configured")

        # Skip directory creation for in-memory databases (":memory:" is invalid on Windows)
        is_memory = str(self.path) == ":memory:"

        # Backwards-compatible handling:
        # - Older ChunkHound versions used `database.path` as the direct DuckDB
        #   file location (for example, `.chunkhound/db` as a file).
        # - Newer versions treat `database.path` as a directory and store the
        #   DuckDB file as `path/chunks.db`.
        #
        # When the configured path already exists as a file, we treat it as a
        # legacy DuckDB database file and return it directly instead of trying
        # to create a directory at that location.
        if self.provider == "duckdb" and not is_memory:
            if self.path.exists() and self.path.is_file():
                return self.path
            # `path` may be the parent of an existing index (for example
            # `--db .chunkhound` when the index lives under `.chunkhound/db`).
            # Prefer `path/chunks.db`; otherwise use the legacy flat file
            # `path/db` or the default layout's `path/db/chunks.db`.
            if self.path.is_dir() and not (self.path / _CHUNKS_DB_FILENAME).exists():
                nested = self.path / _LEGACY_DB_FILENAME
                if nested.is_file():
                    return nested
                if (nested / _CHUNKS_DB_FILENAME).is_file():
                    return nested / _CHUNKS_DB_FILENAME
            # Path ends with a known DB extension (.db / .duckdb) — treat as an explicit
            # database file rather than a directory layout. Create the parent and return as-is.
            if self.path.suffix.lower() in _EXPLICIT_DB_SUFFIXES:
                if create_dirs and not self.read_only:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                return self.path

        if create_dirs and not is_memory and not self.read_only:
            # For directory-style layouts, ensure the base path exists.
            self.path.mkdir(parents=True, exist_ok=True)

        if self.provider == "duckdb":
            return self.path if is_memory else self.path / _CHUNKS_DB_FILENAME
        else:
            raise ValueError(f"Unknown database provider: {self.provider}")

    def is_configured(self) -> bool:
        """Check if database is properly configured."""
        return self.path is not None

    @classmethod
    def add_cli_arguments(
        cls, parser: argparse.ArgumentParser, required_path: bool = False
    ) -> None:
        """Add database-related CLI arguments."""
        parser.add_argument(
            "--db",
            "--database-path",
            type=Path,
            help=(
                "Database directory path (default: from config or the project-local "
                "`.chunkhound/db`; DuckDB stores `chunks.db` inside it)"
            ),
            required=required_path,
        )

        # Intentionally no `choices`: a stale `lancedb` value must reach the
        # validator so the user gets the migration message, not argparse's
        # "invalid choice". `duckdb` is the only accepted value.
        parser.add_argument(
            "--database-provider",
            help="Database provider to use. Only 'duckdb' is supported.",
        )

        parser.add_argument(
            "--max-disk-usage-gb",
            type=float,
            help="Maximum database size in GB before indexing is stopped",
        )

        parser.add_argument(
            "--fragmentation-threshold-pct",
            type=float,
            help="Compaction trigger: %% overhead above estimated live DB size "
                 "(default: 30%%)",
        )

        parser.add_argument(
            "--db-execute-timeout",
            type=float,
            help=(
                "Timeout for synchronous serial DB executor waits in seconds. "
                "When unset: 30s normal, 660s compaction. When set: applies "
                "to every sync operation including compaction (replaces both "
                "defaults). Does not apply to async executor dispatch."
            ),
        )

        parser.add_argument(
            "--db-shutdown-drain-timeout",
            type=float,
            help=(
                "Seconds to wait for queued database work when closing the "
                "database (default: 10). A second Ctrl-C exits at once."
            ),
        )

    @classmethod
    def load_from_env(cls) -> dict[str, Any]:
        """Load database config from environment variables."""
        config: dict[str, Any] = {}
        # Support both new and legacy env var names
        if db_path := (
            os.getenv("CHUNKHOUND_DATABASE__PATH") or os.getenv("CHUNKHOUND_DB_PATH")
        ):
            config["path"] = Path(db_path)
        if provider := os.getenv("CHUNKHOUND_DATABASE__PROVIDER"):
            config["provider"] = provider
        # Disk usage limit from environment
        if max_disk_gb := os.getenv("CHUNKHOUND_DATABASE__MAX_DISK_USAGE_GB"):
            try:
                config["max_disk_usage_mb"] = float(max_disk_gb) * 1024.0
            except ValueError:
                # Invalid value - silently ignore
                pass
        if read_only := os.getenv("CHUNKHOUND_DATABASE__READ_ONLY"):
            config["read_only"] = read_only.lower() in ("true", "1", "yes")

        if threshold_pct := os.getenv("CHUNKHOUND_DATABASE__FRAGMENTATION_THRESHOLD_PCT"):
            try:
                config["fragmentation_threshold_pct"] = float(threshold_pct)
            except ValueError:
                pass

        # Executor timeout: canonical name first, then legacy flat alias
        if execute_timeout := (
            os.getenv("CHUNKHOUND_DATABASE__EXECUTE_TIMEOUT_SECONDS")
            or os.getenv("CHUNKHOUND_DB_EXECUTE_TIMEOUT")
        ):
            try:
                config["execute_timeout_seconds"] = float(execute_timeout)
            except ValueError:
                pass

        if drain_timeout := os.getenv(
            "CHUNKHOUND_DATABASE__SHUTDOWN_DRAIN_TIMEOUT_SECONDS"
        ):
            try:
                config["shutdown_drain_timeout_seconds"] = float(drain_timeout)
            except ValueError:
                pass

        legacy_lancedb_env = [
            name
            for name in (
                "CHUNKHOUND_DATABASE__LANCEDB_INDEX_TYPE",
                "CHUNKHOUND_DATABASE__LANCEDB_OPTIMIZE_FRAGMENT_THRESHOLD",
            )
            if os.getenv(name) is not None
        ]
        if legacy_lancedb_env:
            warnings.warn(
                "Legacy LanceDB environment settings are ignored and will "
                f"become errors: {', '.join(sorted(legacy_lancedb_env))}. "
                "Remove them; ChunkHound supports DuckDB only.",
                UserWarning,
                stacklevel=2,
            )
        return config

    @classmethod
    def extract_cli_overrides(cls, args: Any) -> dict[str, Any]:
        """Extract database config from CLI arguments."""
        overrides = {}
        if hasattr(args, "db") and args.db:
            overrides["path"] = args.db
        if hasattr(args, "database_path") and args.database_path:
            overrides["path"] = args.database_path
        if hasattr(args, "database_provider") and args.database_provider:
            overrides["provider"] = args.database_provider
        if hasattr(args, "max_disk_usage_gb") and args.max_disk_usage_gb is not None:
            overrides["max_disk_usage_mb"] = args.max_disk_usage_gb * 1024.0
        if getattr(args, "read_only", False):
            overrides["read_only"] = True
        if hasattr(args, "fragmentation_threshold_pct") and args.fragmentation_threshold_pct is not None:
            overrides["fragmentation_threshold_pct"] = float(args.fragmentation_threshold_pct)
        if (
            hasattr(args, "db_execute_timeout")
            and args.db_execute_timeout is not None
        ):
            overrides["execute_timeout_seconds"] = float(args.db_execute_timeout)
        if getattr(args, "db_shutdown_drain_timeout", None) is not None:
            overrides["shutdown_drain_timeout_seconds"] = float(
                args.db_shutdown_drain_timeout
            )
        return overrides

    def __repr__(self) -> str:
        """String representation of database configuration."""
        parts = [f"provider={self.provider}", f"path={self.path}"]
        if self.max_disk_usage_mb is not None:
            parts.append(f"max_disk_usage_mb={self.max_disk_usage_mb}")
        if self.fragmentation_threshold_pct is not None:
            parts.append(f"fragmentation_threshold_pct={self.fragmentation_threshold_pct}")
        if self.execute_timeout_seconds is not None:
            parts.append(f"execute_timeout_seconds={self.execute_timeout_seconds}")
        return f"DatabaseConfig({', '.join(parts)})"
