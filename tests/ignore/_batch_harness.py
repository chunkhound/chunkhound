"""Shared batch-discovery harness for ignore tests.

Runs ``IndexingCoordinator._discover_files`` against a real DuckDB provider and
returns repo-relative posix paths. Used by the ignore and contract suites so
every batch-side check goes through the same Config and coordinator wiring.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from chunkhound.core.config.config import Config
from chunkhound.core.types.common import Language
from chunkhound.parsers.parser_factory import create_parser_for_language
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.indexing_coordinator import IndexingCoordinator


def make_batch_config(
    root: Path,
    tmp_path: Path,
    backend: str,
    *,
    include: Sequence[str] = ("**/*",),
    exclude: Sequence[str] | None = None,
    index_unknown_files: bool = False,
) -> Config:
    """Config for batch discovery under ``root`` with the given gitignore backend.

    ``exclude`` is only written when given: an explicit key marks the exclude
    list as user-supplied, which changes which ignore sources apply.
    """
    indexing: dict[str, object] = {
        "include": list(include),
        "index_unknown_files": index_unknown_files,
        "gitignore_backend": backend,
    }
    if exclude is not None:
        indexing["exclude"] = list(exclude)
    return Config(
        target_dir=root,
        database={"path": str(tmp_path / "d.duckdb"), "provider": "duckdb"},
        indexing=indexing,
    )


async def batch_relpaths(
    root: Path,
    tmp_path: Path,
    backend: str,
    *,
    include: Sequence[str] = ("**/*",),
    exclude: Sequence[str] | None = None,
    index_unknown_files: bool = False,
    patterns: Sequence[str] | None = None,
    exclude_patterns: Sequence[str] | None = None,
    parallel_discovery: bool | None = False,
    config: Config | None = None,
) -> list[str]:
    """Batch-discover files under ``root`` and return sorted relative posix paths.

    ``patterns`` defaults to ``include``. Pass ``parallel_discovery=None`` to let
    the config decide. A prebuilt ``config`` overrides the keyword Config fields.
    The database is a DuckDB file at ``config.database.path`` (``tmp_path/d.duckdb``
    unless a prebuilt config points elsewhere), not ``:memory:``.
    """
    if config is None:
        config = make_batch_config(
            root,
            tmp_path,
            backend,
            include=include,
            exclude=exclude,
            index_unknown_files=index_unknown_files,
        )
    db = DuckDBProvider(config.database.path, base_directory=tmp_path)
    db.connect()
    try:
        coordinator = IndexingCoordinator(
            db,
            root,
            None,
            {Language.PYTHON: create_parser_for_language(Language.PYTHON)},
            None,
            config,
        )
        files = await coordinator._discover_files(
            root,
            patterns=list(patterns if patterns is not None else include),
            exclude_patterns=None
            if exclude_patterns is None
            else list(exclude_patterns),
            parallel_discovery=parallel_discovery,
        )
    finally:
        db.disconnect()
    return sorted(p.relative_to(root).as_posix() for p in files)
