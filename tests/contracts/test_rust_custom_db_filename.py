"""A DuckDB file with a non-default name must use the Rust pipeline."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.registry import configure_registry, create_indexing_coordinator


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    return root, tmp_path / "custom.duckdb"


def test_custom_db_filename_uses_the_rust_pipeline(tmp_path: Path) -> None:
    root, db_file = _repo(tmp_path)
    config = Config(
        target_dir=root,
        database={"provider": "duckdb", "path": db_file},
        indexing={"include": ["**/*"], "exclude": []},
        embeddings_disabled=True,
    )
    configure_registry(config)
    coordinator = create_indexing_coordinator()

    result = asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )

    assert result["pipeline"] == "rust", result
    assert result["files_processed"] == 1, result
    assert db_file.is_file(), "the configured file name must be the file written"


def test_memory_database_is_rejected_for_bulk_indexing(tmp_path: Path) -> None:
    """An in-memory DB cannot run the Rust bulk pipeline.

    Rust opens its own connection, so a ``:memory:`` database would not be the
    provider's — the indexed data would vanish when the run ends. ``:memory:``
    is not user-reachable (``Config.model_post_init`` resolves the path), so
    the only entry is programmatic construction; reject it clearly instead of
    silently writing to a database that vanishes.
    """
    from chunkhound.providers.database.duckdb_provider import DuckDBProvider
    from chunkhound.services.indexing_coordinator import IndexingCoordinator

    root, _ = _repo(tmp_path)
    db = DuckDBProvider(":memory:", base_directory=root)
    db.connect()
    assert db.supports_rust_pipeline, "precondition: DuckDB would otherwise use Rust"
    coordinator = IndexingCoordinator(db, root)

    with pytest.raises(ValueError, match="In-memory databases"):
        asyncio.run(
            coordinator.process_directory(
                root, patterns=["**/*"], exclude_patterns=[]
            )
        )
