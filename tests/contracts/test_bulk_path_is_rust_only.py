"""The bulk path has exactly one implementation, and it is the Rust one."""

from __future__ import annotations

import asyncio
from pathlib import Path

from chunkhound.core.config.config import Config
from chunkhound.registry import configure_registry, create_indexing_coordinator


def _config(root: Path, db_file: Path) -> Config:
    return Config(
        target_dir=root,
        database={"provider": "duckdb", "path": db_file},
        indexing={"include": ["**/*"], "exclude": []},
        embeddings_disabled=True,
    )


def test_second_run_skips_unchanged_files(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    configure_registry(_config(root, tmp_path / "custom.duckdb"))
    coordinator = create_indexing_coordinator()

    first = asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )
    second = asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )

    assert first["pipeline"] == "rust", first
    assert second["pipeline"] == "rust", second
    assert first["files_processed"] == 1, first
    assert second["files_processed"] == 0, second
    assert second["skipped_unchanged"] == 1, second


def test_deleted_files_are_removed_from_the_index(tmp_path: Path) -> None:
    """Rust's diff owns orphan cleanup now that the Python one is gone."""
    root = tmp_path / "repo"
    root.mkdir()
    keeper = root / "keeper.py"
    doomed = root / "doomed.py"
    keeper.write_text("def keeper():\n    return 1\n", encoding="utf-8")
    doomed.write_text("def doomed():\n    return 2\n", encoding="utf-8")
    configure_registry(_config(root, tmp_path / "custom.duckdb"))
    coordinator = create_indexing_coordinator()

    asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )
    doomed.unlink()
    second = asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )

    assert second["pipeline"] == "rust", second
    paths = {
        row["file_path"] for row in coordinator._db.get_all_chunks_with_metadata()
    }
    assert not any("doomed.py" in p for p in paths), paths
