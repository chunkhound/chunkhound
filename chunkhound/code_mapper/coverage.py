from __future__ import annotations

from collections.abc import Iterable

from loguru import logger

from chunkhound.code_mapper.utils import compute_scope_prefix
from chunkhound.database_factory import DatabaseServices
from chunkhound.interfaces.database_provider import DatabaseProvider
from chunkhound.providers.database.like_utils import escape_like_pattern


def _norm_path(path: str) -> str:
    """Return a path with forward slashes."""
    return path.replace("\\", "/")


def _scoped_paths(provider: DatabaseProvider,prefix: str | None) -> list[str]:
    """Return the indexed file paths under the scope prefix, sorted.

    Reads paths only, never chunk code, and includes files without chunks.
    """
    if prefix is None:
        rows = provider.execute_query("SELECT path FROM files")
        paths = [row["path"] for row in rows if row.get("path")]
    else:
        paths = provider.list_file_paths_under_directory(prefix.rstrip("/"))
    normalized = {_norm_path(p) for p in paths if p}
    return sorted(p for p in normalized if prefix is None or p.startswith(prefix))


def _scoped_chunk_count(provider: DatabaseProvider,prefix: str | None) -> int:
    """Count the chunks of files under the scope prefix with one COUNT query."""
    if prefix is None:
        rows = provider.execute_query("SELECT COUNT(*) AS n FROM chunks")
    else:
        rows = provider.execute_query(
            "SELECT COUNT(*) AS n FROM chunks c JOIN files f ON c.file_id = f.id "
            "WHERE f.path LIKE ? ESCAPE '\\'",
            [f"{escape_like_pattern(prefix)}%"],
        )
    return int(rows[0]["n"]) if rows else 0


def compute_db_scope_stats(
    services: DatabaseServices, scope_label: str
) -> tuple[int, int, set[str]]:
    """Compute indexed file/chunk totals and scoped file set for the folder."""
    try:
        provider = services.provider
        prefix = compute_scope_prefix(scope_label)
        scope_total_chunks = _scoped_chunk_count(provider, prefix)
        if prefix is None:
            rows = provider.execute_query("SELECT COUNT(*) AS n FROM files")
            total_files = int(rows[0]["n"]) if rows else 0
            return total_files, scope_total_chunks, set()
        scoped_files = set(_scoped_paths(provider, prefix))
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning(f"Code Mapper: failed to compute scope stats: {exc}")
        return 0, 0, set()

    return len(scoped_files), scope_total_chunks, scoped_files


def compute_unreferenced_scope_files(
    services: DatabaseServices,
    scope_label: str,
    referenced_files: Iterable[str],
) -> list[str] | None:
    """Return list of unreferenced files for the scope, or None if unavailable."""
    try:
        prefix = compute_scope_prefix(scope_label)
        all_files = _scoped_paths(services.provider, prefix)
        referenced_set = {
            _norm_path(str(p))
            for p in referenced_files
            if p and (not prefix or _norm_path(str(p)).startswith(prefix))
        }
        return [p for p in all_files if p not in referenced_set]
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning(f"Code Mapper: failed to compute unreferenced files: {exc}")
        return None
