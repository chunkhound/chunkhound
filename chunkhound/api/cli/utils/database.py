"""Database utility functions for CLI commands."""

from pathlib import Path

from chunkhound.core.config.config import Config


def verify_database_exists(config: Config) -> Path:
    """Verify database exists, raising if not found.

    Args:
        config: Configuration with database settings

    Raises:
        FileNotFoundError: If database doesn't exist
        ValueError: If database path not configured
    """
    db_path = config.database.path
    if not db_path:
        raise ValueError("Database path not configured")

    # Check existence using transformed path (includes provider-specific suffix)
    actual_db_path = config.database.get_db_path()
    if not actual_db_path.exists():
        # A crashed DuckDB compaction may leave the live file at .old or
        # .compact_backup with a .swap_intent marker; allow writable opens to
        # reach DuckDBConnectionManager recovery instead of failing early.
        if config.database.provider == "duckdb" and not config.database.read_only:
            intent_path = Path(f"{actual_db_path}.swap_intent")
            backup_path = actual_db_path.with_suffix(
                actual_db_path.suffix + ".compact_backup"
            )
            if intent_path.exists() or backup_path.exists():
                return actual_db_path
        raise FileNotFoundError(
            f"Database not found at {actual_db_path}. "
            f"Run 'chunkhound index <directory>' to create the database first."
        )
    return actual_db_path
