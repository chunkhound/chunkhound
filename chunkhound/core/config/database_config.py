"""Database configuration for ChunkHound.

This module provides database-specific configuration with support for
multiple database providers and storage backends.
"""

import argparse
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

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

    # Database location
    path: Path | None = Field(default=None, description="Path to database directory")

    # Provider selection
    provider: Literal["duckdb", "lancedb"] = Field(
        default="duckdb", description="Database provider to use"
    )

    # LanceDB-specific settings
    lancedb_index_type: Literal["auto", "ivf_hnsw_sq", "ivf_rq"] | None = Field(
        default=None,
        description="LanceDB vector index type: auto (default), ivf_hnsw_sq, or ivf_rq (requires 0.25.3+)",
    )

    lancedb_optimize_fragment_threshold: int = Field(
        default=100,
        ge=0,
        description="Minimum fragment count to trigger optimization (0 = always optimize, 50 = aggressive, 100 = balanced, 500 = conservative)",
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

    @field_validator("path")
    def validate_path(cls, v: Path | None) -> Path | None:
        """Convert string paths to Path objects."""
        if v is not None and not isinstance(v, Path):
            return Path(v)
        return v

    @field_validator("provider")
    def validate_provider(cls, v: str) -> str:
        """Validate database provider selection."""
        valid_providers = ["duckdb", "lancedb"]
        if v not in valid_providers:
            raise ValueError(f"Invalid provider: {v}. Must be one of {valid_providers}")
        return v

    def get_db_path(self) -> Path:
        """Get the actual database location for the configured provider.

        Returns the final path used by the provider, including all
        provider-specific transformations:
        - DuckDB: path/chunks.db for directory paths, explicit .db/.duckdb
          files and existing legacy files directly, or :memory: for in-memory.
          A directory without chunks.db that is the parent of an existing
          index (`--db .chunkhound`) resolves to that index: the legacy
          flat file path/db, or the default layout's path/db/chunks.db
        - LanceDB: path/lancedb.lancedb/ (directory with .lancedb suffix)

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
                if not self.read_only:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                return self.path

        if not is_memory and not self.read_only:
            # For directory-style layouts, ensure the base path exists.
            self.path.mkdir(parents=True, exist_ok=True)

        if self.provider == "duckdb":
            return self.path if is_memory else self.path / _CHUNKS_DB_FILENAME
        elif self.provider == "lancedb":
            # LanceDB adds .lancedb suffix to prevent naming collisions
            # and clarify storage structure (see lancedb_provider.py:111-113)
            lancedb_base = self.path / "lancedb"
            return lancedb_base.parent / f"{lancedb_base.stem}.lancedb"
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

        parser.add_argument(
            "--database-provider",
            choices=["duckdb", "lancedb"],
            help="Database provider to use",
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

    @classmethod
    def load_from_env(cls) -> dict[str, Any]:
        """Load database config from environment variables."""
        config = {}
        # Support both new and legacy env var names
        if db_path := (
            os.getenv("CHUNKHOUND_DATABASE__PATH") or os.getenv("CHUNKHOUND_DB_PATH")
        ):
            config["path"] = Path(db_path)
        if provider := os.getenv("CHUNKHOUND_DATABASE__PROVIDER"):
            config["provider"] = provider
        if index_type := os.getenv("CHUNKHOUND_DATABASE__LANCEDB_INDEX_TYPE"):
            config["lancedb_index_type"] = index_type
        if threshold := os.getenv(
            "CHUNKHOUND_DATABASE__LANCEDB_OPTIMIZE_FRAGMENT_THRESHOLD"
        ):
            config["lancedb_optimize_fragment_threshold"] = int(threshold)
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
