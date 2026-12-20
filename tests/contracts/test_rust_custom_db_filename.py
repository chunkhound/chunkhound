"""A DuckDB file with a non-default name must use the Rust pipeline."""

from __future__ import annotations

import asyncio
from pathlib import Path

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
