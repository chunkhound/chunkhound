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

    # The no-change path never hands the DB to Rust, so it must still run the
    # idempotent HNSW-index recovery a crashed earlier run may need.
    recovery_calls: list[bool] = []
    real_recovery = coordinator._db.ensure_all_hnsw_indexes_async

    async def counted_recovery() -> None:
        recovery_calls.append(True)
        await real_recovery()

    coordinator._db.ensure_all_hnsw_indexes_async = counted_recovery

    second = asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )

    assert first["pipeline"] == "rust", first
    assert second["pipeline"] == "rust", second
    assert first["files_processed"] == 1, first
    assert second["files_processed"] == 0, second
    assert second["skipped_unchanged"] == 1, second
    assert recovery_calls == [True], (
        "the no-change path must still run HNSW index recovery"
    )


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

    # The Rust report carries the cleanup count/duration back to Python so the
    # startup profile no longer reports a hardcoded 0 (regression guard).
    profile = coordinator._startup_profile
    assert profile["orphaned_cleaned"] == 1, profile
    assert profile["cleanup_ms"] >= 0.0, profile


def test_orphan_cleanup_is_scoped_to_the_processed_subdirectory(
    tmp_path: Path,
) -> None:
    """A subdirectory run may only delete rows under that subdirectory.

    Rust's diff is global over the DB; ``cleanup_scope`` restores the
    per-directory scoping the old Python classifier had. Processing ``sub``
    must remove a deleted file in ``sub`` while leaving a deleted file under
    the sibling ``other`` alone (it is simply out of scope).
    """
    root = tmp_path / "repo"
    sub = root / "sub"
    other = root / "other"
    sub.mkdir(parents=True)
    other.mkdir()
    (sub / "kept.py").write_text("def kept():\n    return 1\n", encoding="utf-8")
    (sub / "gone.py").write_text("def gone():\n    return 2\n", encoding="utf-8")
    (other / "outside.py").write_text(
        "def outside():\n    return 3\n", encoding="utf-8"
    )
    configure_registry(_config(root, tmp_path / "scoped.duckdb"))
    coordinator = create_indexing_coordinator()

    asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )
    (sub / "gone.py").unlink()
    (other / "outside.py").unlink()

    result = asyncio.run(
        coordinator.process_directory(sub, patterns=["**/*"], exclude_patterns=[])
    )

    assert result["pipeline"] == "rust", result
    paths = {
        row["file_path"] for row in coordinator._db.get_all_chunks_with_metadata()
    }
    assert not any("sub/gone.py" in p for p in paths), paths
    assert any("other/outside.py" in p for p in paths), (
        "a subdirectory run must not delete DB rows outside its cleanup scope: "
        f"{paths}"
    )


def test_existing_but_excluded_file_is_dropped_from_the_index(
    tmp_path: Path,
) -> None:
    """A file that still exists but is no longer discovered is a removal.

    The Rust differ deletes in-scope rows it did not discover — the intended
    behaviour for a newly excluded file (it lets an exclude change take effect
    without ``--force-reindex``), not data loss. Pinned so the behaviour is a
    decision, not an accident.
    """
    root = tmp_path / "repo"
    root.mkdir()
    (root / "keeper.py").write_text("def keeper():\n    return 1\n", encoding="utf-8")
    dropme = root / "dropme.py"
    dropme.write_text("def dropme():\n    return 2\n", encoding="utf-8")
    configure_registry(_config(root, tmp_path / "excluded.duckdb"))
    coordinator = create_indexing_coordinator()

    asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )
    # Exclude dropme.py while it still exists on disk.
    second = asyncio.run(
        coordinator.process_directory(
            root, patterns=["**/*"], exclude_patterns=["**/dropme.py"]
        )
    )

    assert second["pipeline"] == "rust", second
    assert dropme.exists(), "the file must still be on disk"
    paths = {
        row["file_path"] for row in coordinator._db.get_all_chunks_with_metadata()
    }
    assert not any("dropme.py" in p for p in paths), paths


def test_gitignored_file_is_dropped_from_the_index(tmp_path: Path) -> None:
    """Discovery and cleanup agree on a newly gitignored path.

    The file still exists on disk, so it is not data loss: a `.gitignore`
    change must take effect on a plain reindex (no --force-reindex), and the
    stale row for the now-excluded file is removed. Ports the discovery/
    cleanup half of the retired gitignored-worktree consistency test.
    """
    root = tmp_path / "repo"
    root.mkdir()
    (root / "keep.py").write_text("def keep():\n    return 1\n", encoding="utf-8")
    doomed = root / "doomed.py"
    doomed.write_text("def doomed():\n    return 1\n", encoding="utf-8")
    configure_registry(_config(root, tmp_path / "gitignore.duckdb"))
    coordinator = create_indexing_coordinator()

    asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )
    assert any(
        "doomed.py" in row["file_path"]
        for row in coordinator._db.get_all_chunks_with_metadata()
    )

    (root / ".gitignore").write_text("doomed.py\n", encoding="utf-8")
    asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )

    assert doomed.exists(), "the ignored file must still be on disk"
    paths = {
        row["file_path"] for row in coordinator._db.get_all_chunks_with_metadata()
    }
    assert not any("doomed.py" in p for p in paths), paths


def test_incomplete_discovery_disables_orphan_cleanup(
    tmp_path: Path, monkeypatch
) -> None:
    """Fail closed: a tolerated walk error must not be read as "file gone".

    The native scanner tolerates an unreadable subtree as long as something
    else was found. Left unchecked that makes the missing file look deleted,
    so the deleted row would be removed. Discovery records the walk error and
    process_directory disables orphan cleanup for the run instead.
    """
    root = tmp_path / "repo"
    root.mkdir()
    (root / "keeper.py").write_text("def keeper():\n    return 1\n", encoding="utf-8")
    doomed = root / "doomed.py"
    doomed.write_text("def doomed():\n    return 2\n", encoding="utf-8")
    configure_registry(_config(root, tmp_path / "flaky.duckdb"))
    coordinator = create_indexing_coordinator()

    asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )
    doomed.unlink()

    from chunkhound.utils import file_patterns

    real_scan = file_patterns._rust_scan_files_counted

    def scan_reporting_one_walk_error(*args, **kwargs):
        files, errors = real_scan(*args, **kwargs)
        return files, max(1, errors)

    monkeypatch.setattr(
        file_patterns, "_rust_scan_files_counted", scan_reporting_one_walk_error
    )

    second = asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )

    assert second["pipeline"] == "rust", second
    paths = {
        row["file_path"] for row in coordinator._db.get_all_chunks_with_metadata()
    }
    assert any("doomed.py" in p for p in paths), (
        "orphan cleanup must be skipped when discovery reported a walk error, "
        f"but doomed.py's row was removed: {paths}"
    )
