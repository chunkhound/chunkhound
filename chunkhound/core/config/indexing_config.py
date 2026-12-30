"""Indexing configuration for ChunkHound.

This module provides configuration for the file indexing process including
batch processing, and pattern matching.
"""

import argparse
import os
from typing import Any, Literal, cast

from pydantic import BaseModel, Field, field_validator, model_validator

from chunkhound.watchman_runtime.loader import (
    default_realtime_backend_for_current_install,
)


def _get_default_include_patterns() -> list[str]:
    """Get complete default patterns from Language enum.

    Returns all supported file extensions as glob patterns.
    This is the single source of truth for default file discovery.
    """
    from chunkhound.core.types.common import Language

    patterns = []
    for ext in Language.get_all_extensions():
        patterns.append(f"**/*{ext}")
    # Add special filename patterns
    patterns.extend(["**/Makefile", "**/makefile", "**/GNUmakefile", "**/gnumakefile"])
    return patterns


class IndexingConfig(BaseModel):
    """Configuration for file indexing behavior.

    Controls how files are discovered and indexed.
    """

    # Indexing behavior
    force_reindex: bool = Field(
        default=False, description="Force re-indexing of all files"
    )

    # Advanced tuning settings (user-settable)
    batch_size: int = Field(default=50, description="Files per parsing batch")
    db_batch_size: int = Field(
        default=100, description="Chunks per database write batch"
    )
    max_concurrent: int = Field(
        default=5, description="Max concurrent parser workers"
    )
    cleanup: bool = Field(
        default=True, description="Remove orphaned DB records after indexing"
    )
    max_file_size_mb: int = Field(
        default=10, description="Skip files larger than this (MB)"
    )
    config_file_size_threshold_kb: int = Field(
        default=20,
        description="Skip structured config files (JSON/YAML/TOML) larger than this (KB)",
        json_schema_extra={
            "docs": (
                "Skip structured config files (JSON/YAML/TOML) larger than this (KB); "
                "0 to disable"
            )
        },
    )
    detect_embedded_sql: bool = Field(
        default=True,
        description="Detect and index SQL embedded in string literals",
    )

    index_unknown_files: bool = Field(
        default=False,
        description=(
            "Index files with unrecognized extensions as plain text. "
            "Binary files (containing null bytes) are still skipped."
        ),
    )

    # File parsing safety
    per_file_timeout_seconds: float = Field(
        default=3.0,
        description=(
            "Maximum seconds to spend parsing a single file "
            "(0 disables timeout)"
        ),
    )
    per_file_timeout_min_size_kb: int = Field(
        default=128,
        description=(
            "Only apply timeout to files at or above this size (KB) to avoid "
            "overhead on small files"
        ),
    )
    mtime_epsilon_seconds: float = Field(
        default=0.01,
        description=(
            "Tolerance when comparing file mtimes with the database (seconds). "
            "Increase on filesystems with coarse timestamp precision."
        ),
    )

    # Parallel discovery settings
    parallel_discovery: bool = Field(
        default=True,
        description="Enable parallel directory traversal for large codebases (auto-disabled for <4 top-level dirs)",
    )
    min_dirs_for_parallel: int = Field(
        default=4,
        description="Minimum top-level directories required to activate parallel discovery",
    )
    max_discovery_workers: int = Field(
        default=16,
        description="Maximum worker processes for parallel directory discovery",
    )

    # File patterns
    include: list[str] = Field(
        default_factory=lambda: _get_default_include_patterns(),
        description="Glob patterns for files to include (all supported languages)",
        json_schema_extra={
            "docs": (
                "Glob patterns limiting which files are indexed; files not matching "
                "any pattern are skipped. Default: all supported file types"
            )
        },
    )

    # NOTE: For backwards-compatibility, users may set indexing.exclude to
    # the sentinel string ".gitignore" in .chunkhound.json.
    # We store the sentinel separately and keep `exclude` as a list to preserve
    # existing type semantics across the codebase.
    @staticmethod
    def _default_excludes() -> list[str]:
        return [
            # Virtual environments and package managers
            "**/node_modules/**",
            "**/.git/**",
            "**/__pycache__/**",
            "**/venv/**",
            "**/.venv/**",
            # ChunkHound config and working directory
            "**/.chunkhound/**",
            "**/.chunkhound.json",
            ".chunkhound.json",
            "**/.mypy_cache/**",
            # Build artifacts and distributions
            "**/dist/**",
            "**/build/**",
            "**/target/**",
            "**/.pytest_cache/**",
            # IDE and editor files
            "**/.vscode/**",
            "**/.idea/**",
            "**/.vs/**",
            # Cache and temporary directories
            "**/.cache/**",
            "tmp/**",
            "**/temp/**",
            # Database runtime artifacts — the DuckDB database, its WAL, and the
            # indexed-root sidecar. These are internal database state, never
            # source; a custom include list can no longer be relied on to keep
            # them out because include patterns now merge with the defaults.
            "**/*.duckdb",
            "**/*.duckdb.wal",
            "**/*.duckdb.root.json",
            # Static Site Generators (Docusaurus, Next.js, Gatsby, VuePress, Nuxt)
            "**/.docusaurus/**",
            "**/.docusaurus-cache/**",
            "**/.next/**",
            "**/out/**",
            "**/.nuxt/**",
            "**/.vuepress/dist/**",
            "**/.temp/**",
            # JavaScript bundler and build tool artifacts
            "**/.parcel-cache/**",
            "**/.serverless/**",
            "**/.fusebox/**",
            "**/.dynamodb/**",
            "**/.tern-port",
            "**/.vscode-test/**",
            # Yarn v2+ specific
            "**/.yarn/cache/**",
            "**/.yarn/unplugged/**",
            "**/.yarn/build-state.yml",
            "**/.yarn/install-state.gz",
            "**/.pnp.*",
            # Editor temporary file patterns
            # Vim patterns
            "**/*.swp",
            "**/*.swo",
            "**/.*.swp",
            "**/.*.swo",
            # VS Code / general patterns
            "**/*.tmp.*",
            "**/*.*.tmp",
            "**/*~.tmp",
            # Emacs patterns
            "**/.*#",
            "**/#*#",
            "**/.*~",
            # Generic temp patterns
            "**/*.tmp???",
            "**/*.???tmp",
            # Backup and old files
            "**/*.backup",
            "**/*.bak",
            "**/*~",
            "**/*.old",
            # Minified and generated files
            "**/*.min.js",
            "**/*.min.css",
            "**/*.min.html",
            "**/*.min.svg",
            "**/dist/*.js",
            "**/dist/*.css",
            "**/bundle.js",
            "**/vendor.js",
            "**/webpack.*.js",
            "**/*.bundle.js",
            "**/*.chunk.js",
            # JSON data files (not config)
            "**/*-lock.json",
            "**/package-lock.json",
            "**/yarn.lock",
            "**/composer.lock",
            "**/assets.json",
            "**/*.map.json",
            "**/*.min.json",
        ]

    exclude: list[str] = Field(
        default_factory=_default_excludes,
        description="Glob patterns for files to exclude",
    )

    # Private: sentinel value when user provides exclude as a string
    exclude_sentinel: str | None = Field(default=None, repr=False)
    # Private: whether user explicitly supplied an exclude list in input
    exclude_user_supplied: bool = Field(default=False, repr=False)
    # Optional: control how exclude list combines with gitignore
    # - None (default): if user supplies a list, combine with gitignore (overlay)
    # - "combined": same as default behavior
    # - "config_only": use only config excludes (legacy behavior)
    # - "gitignore_only": use only gitignore (rare; sentinel also forces this)
    exclude_mode: str | None = Field(
        default=None,
        description="Exclude source mode: combined|config_only|gitignore_only",
        json_schema_extra={
            "docs": (
                "`combined`, `config_only`, or `gitignore_only`. When an explicit "
                "`exclude` list is provided, defaults to `\"combined\"`; otherwise "
                "defaults to `\"gitignore_only\"`"
            )
        },
    )

    # Which ignore ruleset to evaluate with. Both names are served by the one
    # native Rust matcher since the ignore-engine cutover; the name selects the
    # ruleset, not an implementation.
    # - "python": python-mode rules — nested .gitignore, root-only gitignore for
    #   non-repo trees (default)
    # - "libgit2": libgit2-mode rules — config excludes first, nearest-repo
    #   rules, .git/info/exclude, core.excludesFile (no longer needs pygit2)
    gitignore_backend: str = Field(
        default="python", description="Backend for gitignore evaluation: python|libgit2"
    )

    # Discovery backend controls how files are enumerated before parsing.
    # - "python" (default): use ChunkHound's optimized os.walk-based traversal
    #   with repo-aware ignore engine.
    # - "git": for directories inside Git repositories, enumerate files using
    #   `git ls-files` (tracked + untracked non-ignored) and then apply ChunkHound
    #   include patterns and config excludes. Non-repo directories still fall back
    #   to the Python traversal.
    discovery_backend: str = Field(
        default="auto",
        description="Discovery backend for file enumeration: auto|python|git|git_only",
    )

    # Realtime backend controls how filesystem change monitoring is performed.
    realtime_backend: Literal["watchman", "watchdog", "polling"] = Field(
        default_factory=default_realtime_backend_for_current_install,
        description="Realtime backend for filesystem monitoring: watchman|watchdog|polling",
    )

    # Which realtime indexing consumer runs the change batches. "rust" (the
    # default since Milestone 4a of the realtime-indexing-to-Rust plan) routes
    # events to the native consumer; "python" selects the legacy asyncio
    # consumer and remains the rollback path until Milestone 4b.
    realtime_consumer: Literal["python", "rust"] = Field(
        default="rust",
        description="Realtime indexing consumer: rust (default) | python (rollback)",
    )

    # When true, also load the CH root's .gitignore as a global overlay in addition
    # to per-repo .gitignore files. This does not affect Git itself; it is a CH-only
    # convenience to apply workspace-wide rules across external repos.
    workspace_gitignore_overlay: bool = Field(
        default=False,
        description="Apply CH root .gitignore as global overlay across repos",
    )

    # Apply the CH root's .gitignore to NON-REPO paths only. Repo subtrees
    # continue to follow their native Git rules. Off by default.
    workspace_gitignore_nonrepo: bool = Field(
        default=True,
        description="Use CH root .gitignore only for non-repo paths",
    )

    @field_validator("include", "exclude")
    def validate_patterns(cls, v: list[str]) -> list[str]:
        """Validate glob patterns."""
        if not isinstance(v, list):
            raise ValueError("Patterns must be a list")

        # Remove duplicates while preserving order
        seen = set()
        unique = []
        for pattern in v:
            if pattern not in seen:
                seen.add(pattern)
                unique.append(pattern)

        return unique

    def get_max_file_size_bytes(self) -> int:
        """Get maximum file size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @classmethod
    def add_cli_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Add indexing-related CLI arguments."""
        parser.add_argument(
            "--force-reindex",
            action="store_true",
            help="Force reindexing of all files, even if they haven't changed",
        )

        parser.add_argument(
            "--include",
            action="append",
            help=(
                "Glob patterns to include in addition to the defaults "
                "(specify multiple times). Custom patterns extend the built-in "
                "supported-language set; they do not restrict it."
            ),
        )

        parser.add_argument(
            "--exclude",
            action="append",
            help="File patterns to exclude (can be specified multiple times)",
        )

        parser.add_argument(
            "--no-cleanup",
            action="store_true",
            help="Skip cleanup of orphaned database records for files no longer present",
        )

        parser.add_argument(
            "--max-concurrent",
            type=int,
            default=None,
            help=(
                "Maximum concurrent parser workers (processes). "
                "Overrides auto-detected concurrency and internal caps."
            ),
        )

        parser.add_argument(
            "--file-timeout",
            type=float,
            default=None,
            help=(
                "Maximum seconds to spend on any single file before skipping it "
                "(default: 0, disabled)"
            ),
        )
        parser.add_argument(
            "--file-timeout-min-size-kb",
            type=int,
            default=None,
            help=(
                "Only apply the per-file timeout to files >= this size (KB). "
                "Default: 128"
            ),
        )
        parser.add_argument(
            "--mtime-epsilon-seconds",
            type=float,
            default=None,
            help=(
                "Tolerance for mtime comparisons when skipping unchanged files. "
                "Default: 0.01"
            ),
        )
        parser.add_argument(
            "--config-file-size-threshold-kb",
            type=int,
            default=None,
            help=(
                "Structured config (JSON/YAML/TOML) larger than this KB are skipped. "
                "Set to 0 to disable. Default: 20"
            ),
        )
        parser.add_argument(
            "--nonrepo-gitignore",
            action="store_true",
            help=(
                "Apply the CH root's .gitignore to NON-REPO paths only; repo subtrees "
                "continue to follow their native Git rules"
            ),
        )
        parser.add_argument(
            "--realtime-backend",
            choices=["watchman", "watchdog", "polling"],
            default=None,
            help=(
                "Override realtime filesystem monitoring backend for this run: "
                "watchman|watchdog|polling"
            ),
        )
        parser.add_argument(
            "--realtime-consumer",
            choices=["python", "rust"],
            default=None,
            help=(
                "Override the realtime indexing consumer for this run: "
                "python (default) | rust (opt-in, Milestone 2)"
            ),
        )
        parser.add_argument(
            "--no-detect-embedded-sql",
            action="store_true",
            help="Disable detection of SQL code embedded in string literals",
        )
        parser.add_argument(
            "--index-unknown-files",
            action="store_true",
            default=False,
            dest="index_unknown_files",
            help=(
                "Index files with unrecognized extensions as plain text "
                "(binary files are still skipped)"
            ),
        )

    @classmethod
    def load_from_env(cls) -> dict[str, Any]:
        """Load indexing config from environment variables."""
        config: dict[str, Any] = {}

        if force_reindex := os.getenv("CHUNKHOUND_INDEXING__FORCE_REINDEX"):
            config["force_reindex"] = force_reindex.lower() in ("true", "1", "yes")

        # Handle comma-separated include/exclude patterns. Drop the spaces
        # around each item: a leading space is part of a gitignore pattern, so
        # "a, b" would otherwise yield " b", which never matches.
        if include := os.getenv("CHUNKHOUND_INDEXING__INCLUDE"):
            config["include"] = [p.strip() for p in include.split(",") if p.strip()]
        if exclude := os.getenv("CHUNKHOUND_INDEXING__EXCLUDE"):
            config["exclude"] = [p.strip() for p in exclude.split(",") if p.strip()]

        # Per-file timeout (seconds)
        if per_file_timeout := os.getenv(
            "CHUNKHOUND_INDEXING__PER_FILE_TIMEOUT_SECONDS"
        ):
            try:
                config["per_file_timeout_seconds"] = float(per_file_timeout)
            except ValueError:
                # Ignore invalid env values and keep default
                pass
        if per_file_timeout_min := os.getenv(
            "CHUNKHOUND_INDEXING__PER_FILE_TIMEOUT_MIN_SIZE_KB"
        ):
            try:
                config["per_file_timeout_min_size_kb"] = int(per_file_timeout_min)
            except ValueError:
                pass
        if mtime_eps := os.getenv("CHUNKHOUND_INDEXING__MTIME_EPSILON_SECONDS"):
            try:
                config["mtime_epsilon_seconds"] = float(mtime_eps)
            except ValueError:
                pass
        # Structured config file size threshold
        if cfg_sz := os.getenv("CHUNKHOUND_INDEXING__CONFIG_FILE_SIZE_THRESHOLD_KB"):
            try:
                config["config_file_size_threshold_kb"] = int(cfg_sz)
            except ValueError:
                pass

        # Cleanup orphaned records toggle
        if cleanup := os.getenv("CHUNKHOUND_INDEXING__CLEANUP"):
            config["cleanup"] = cleanup.lower() in ("true", "1", "yes")

        # Concurrency cap for parser workers
        if maxc := os.getenv("CHUNKHOUND_INDEXING__MAX_CONCURRENT"):
            try:
                config["max_concurrent"] = int(maxc)
            except ValueError:
                pass

        # Gitignore backend selection
        if backend := os.getenv("CHUNKHOUND_INDEXING__GITIGNORE_BACKEND"):
            config["gitignore_backend"] = backend

        # Discovery backend selection
        if dback := os.getenv("CHUNKHOUND_INDEXING__DISCOVERY_BACKEND"):
            config["discovery_backend"] = dback

        # Realtime backend selection
        if rback := os.getenv("CHUNKHOUND_INDEXING__REALTIME_BACKEND"):
            val = rback.strip().lower()
            if val in ("watchman", "watchdog", "polling"):
                config["realtime_backend"] = cast(
                    Literal["watchman", "watchdog", "polling"],
                    val,
                )

        # Realtime consumer selection (Milestone 2; default rust since 4a).
        if rconsumer := os.getenv("CHUNKHOUND_INDEXING__REALTIME_CONSUMER"):
            val = rconsumer.strip().lower()
            if val in ("python", "rust"):
                config["realtime_consumer"] = cast(
                    Literal["python", "rust"],
                    val,
                )


        # Exclude mode (combined | config_only | gitignore_only)
        if em := os.getenv("CHUNKHOUND_INDEXING__EXCLUDE_MODE"):
            val = em.strip().lower()
            if val in ("combined", "config_only", "gitignore_only"):
                config["exclude_mode"] = val

        # Non‑repo workspace .gitignore toggle
        if wr := os.getenv("CHUNKHOUND_INDEXING__WORKSPACE_GITIGNORE_NONREPO"):
            config["workspace_gitignore_nonrepo"] = wr.strip().lower() not in (
                "0",
                "false",
                "no",
            )

        if sql_detect := os.getenv("CHUNKHOUND_INDEXING__DETECT_EMBEDDED_SQL"):
            config["detect_embedded_sql"] = sql_detect.lower() in ("true", "1", "yes")

        if index_unknown := os.getenv("CHUNKHOUND_INDEXING__INDEX_UNKNOWN_FILES"):
            config["index_unknown_files"] = index_unknown.lower() in ("true", "1", "yes")

        return config

    @model_validator(mode="before")
    @classmethod
    def _coerce_exclude_sentinel(cls, data: Any) -> Any:
        """Allow exclude to be a sentinel string ('.gitignore').

        We convert it into `exclude_sentinel` and normalize `exclude` to a list
        to keep runtime type expectations stable.
        """
        try:
            if isinstance(data, dict) and "exclude" in (data.get("indexing") or data):
                # Support both nested under indexing and direct construction
                if "indexing" in data:
                    idx = data["indexing"] or {}
                    exc = idx.get("exclude")
                    if isinstance(exc, str) and exc in {".gitignore"}:
                        idx["exclude_sentinel"] = exc
                        idx["exclude"] = []
                        data["indexing"] = idx
                    elif isinstance(exc, str) and exc == ".chignore":
                        # No longer supported: drop the key so defaults apply
                        idx.pop("exclude", None)
                        data["indexing"] = idx
                else:
                    exc = data.get("exclude")
                    if isinstance(exc, str) and exc in {".gitignore"}:
                        data["exclude_sentinel"] = exc
                        data["exclude"] = []
                    elif isinstance(exc, str) and exc == ".chignore":
                        # No longer supported: drop the key so defaults apply
                        data.pop("exclude", None)
        except (KeyError, TypeError, AttributeError):
            # Be permissive; validation will catch true errors later
            pass
        return data

    @model_validator(mode="after")
    def _inject_wildcard_for_unknown_files(self) -> "IndexingConfig":
        """Append **/* to include patterns when index_unknown_files is enabled.

        This ensures files with unrecognised extensions are discovered during
        the directory scan. Existing exclude patterns still apply.
        """
        if self.index_unknown_files and "**/*" not in self.include:
            self.include = list(self.include) + ["**/*"]
        return self

    @model_validator(mode="after")
    def _merge_user_includes_with_defaults(self) -> "IndexingConfig":
        """Merge a user-supplied include list on top of the default patterns.

        A custom ``include`` list extends the defaults instead of replacing
        them: patterns are unioned (defaults first, user patterns appended)
        and deduplicated so a user pattern already covered by the defaults
        (e.g. ``**/*.py``) is not listed twice. An explicit empty list
        intentionally falls back to the defaults (index all supported types)
        rather than indexing nothing.

        User-supplied detection relies on ``model_fields_set``: ``include``
        is present there only when the caller explicitly provided it, never
        when the ``default_factory`` generated it. That covers every entry
        point uniformly - CLI flags, env vars, JSON config files, kwargs,
        and direct ``IndexingConfig(include=[...])`` construction.

        Ordering vs. ``_inject_wildcard_for_unknown_files`` is not
        load-bearing: injection appends the ``**/*`` sentinel only when
        absent, and the defaults never contain it, so either order yields
        the same final set. The same property makes re-validation safe:
        merging ``defaults + user patterns`` is idempotent (defaults first,
        deduplicated), so re-running this validator on an already-merged
        list -- including one that has since received the ``**/*`` sentinel
        -- never duplicates or reorders patterns.
        """
        if "include" not in self.model_fields_set:
            return self
        merged = list(_get_default_include_patterns())
        for pattern in self.include:
            if pattern not in merged:
                merged.append(pattern)
        self.include = merged
        return self

    # Convenience helper for callers to interpret ignore source selection
    def resolve_ignore_sources(self) -> list[str]:
        # 1) Sentinel or explicit mode -> gitignore only
        if self.exclude_sentinel == ".gitignore" or (
            self.exclude_mode and self.exclude_mode.lower() == "gitignore_only"
        ):
            return ["gitignore"]
        # 2) User provided exclude list (detect either explicit flag or any deviation from defaults)
        if getattr(self, "exclude_user_supplied", False):
            mode = (self.exclude_mode or "combined").lower()
            if mode == "config_only":
                return ["config"]
            # default and "combined": overlay gitignore + config
            return ["gitignore", "config"]
        # 3) Not provided at all -> default to gitignore only
        return ["gitignore"]

    def get_effective_config_excludes(self) -> list[str]:
        """Return the config-driven exclude globs to apply.

        If a sentinel is set (e.g., ".gitignore"), we still apply the default
        exclude set to preserve expected behavior (e.g., node_modules).
        """
        # Always include safe defaults; overlay user list unless gitignore-only sentinel
        defaults = list(self._default_excludes())
        if self.exclude_sentinel in {".gitignore"}:
            return defaults
        # Merge user-provided excludes on top of defaults (preserve order, dedupe)
        out = list(defaults)
        for pat in list(self.exclude or []):
            if pat not in out:
                out.append(pat)
        return out

    @classmethod
    def extract_cli_overrides(cls, args: Any) -> dict[str, Any]:
        """Extract indexing config from CLI arguments."""
        overrides = {}

        if hasattr(args, "force_reindex") and args.force_reindex:
            overrides["force_reindex"] = args.force_reindex

        # Include/exclude patterns
        if hasattr(args, "include") and args.include:
            overrides["include"] = args.include
        if hasattr(args, "exclude") and args.exclude:
            overrides["exclude"] = args.exclude

        # Per-file timeout override
        if hasattr(args, "file_timeout") and args.file_timeout is not None:
            try:
                overrides["per_file_timeout_seconds"] = float(args.file_timeout)
            except (TypeError, ValueError):
                # Ignore invalid values; validation not strict here
                pass
        if (
            hasattr(args, "file_timeout_min_size_kb")
            and args.file_timeout_min_size_kb is not None
        ):
            try:
                overrides["per_file_timeout_min_size_kb"] = int(
                    args.file_timeout_min_size_kb
                )
            except (TypeError, ValueError):
                pass
        if (
            hasattr(args, "mtime_epsilon_seconds")
            and args.mtime_epsilon_seconds is not None
        ):
            try:
                overrides["mtime_epsilon_seconds"] = float(args.mtime_epsilon_seconds)
            except (TypeError, ValueError):
                pass
        # Structured config file size threshold override via CLI
        if (
            hasattr(args, "config_file_size_threshold_kb")
            and args.config_file_size_threshold_kb is not None
        ):
            try:
                overrides["config_file_size_threshold_kb"] = int(
                    args.config_file_size_threshold_kb
                )
            except (TypeError, ValueError):
                pass

        # Cleanup toggle via CLI
        if hasattr(args, "no_cleanup") and args.no_cleanup:
            overrides["cleanup"] = False

        # Concurrency override via CLI
        if hasattr(args, "max_concurrent") and args.max_concurrent is not None:
            try:
                overrides["max_concurrent"] = int(args.max_concurrent)
            except (TypeError, ValueError):
                pass

        # Non‑repo workspace .gitignore toggle
        if hasattr(args, "nonrepo_gitignore") and args.nonrepo_gitignore is not None:
            overrides["workspace_gitignore_nonrepo"] = bool(args.nonrepo_gitignore)

        # Discovery backend override via CLI (if present)
        if hasattr(args, "discovery_backend") and args.discovery_backend is not None:
            overrides["discovery_backend"] = str(args.discovery_backend)

        # Realtime backend override via CLI (if present)
        if hasattr(args, "realtime_backend") and args.realtime_backend is not None:
            overrides["realtime_backend"] = str(args.realtime_backend)

        # Realtime consumer override via CLI (if present)
        if hasattr(args, "realtime_consumer") and args.realtime_consumer is not None:
            overrides["realtime_consumer"] = str(args.realtime_consumer)

        if hasattr(args, "no_detect_embedded_sql") and args.no_detect_embedded_sql:
            overrides["detect_embedded_sql"] = False

        if hasattr(args, "index_unknown_files") and args.index_unknown_files:
            overrides["index_unknown_files"] = True

        return overrides

    def __repr__(self) -> str:
        """String representation of indexing configuration."""
        return (
            f"IndexingConfig("
            f"force_reindex={self.force_reindex}, "
            f"patterns={len(self.include)} includes, {len(self.exclude)} excludes)"
        )
