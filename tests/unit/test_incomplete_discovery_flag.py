"""A discovery backend that can't enumerate the tree must not authorise deletion.

Each test forces one incomplete-discovery path and then asserts the DB outcome:
a file that exists in the DB but was not discovered keeps its row after
re-indexing. `process_directory` disables orphan cleanup when discovery was
incomplete, so the row survives; without that guard the Rust differ would treat
the missing file as deleted.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import subprocess
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.registry import configure_registry, create_indexing_coordinator
from chunkhound.services import indexing_coordinator as ic


class _InlineExecutor:
    """Run each submitted worker in-process, so tests need not pickle one."""

    def __init__(self, **_kwargs: object) -> None: ...

    def __enter__(self) -> _InlineExecutor:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def submit(self, fn, *args, **kwargs) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 — surfaced via the future
            future.set_exception(exc)
        return future


def _config(root: Path, db_file: Path) -> Config:
    return Config(
        target_dir=root,
        database={"provider": "duckdb", "path": db_file},
        indexing={"include": ["**/*"], "exclude": []},
        embeddings_disabled=True,
    )


def _index(root: Path, db_file: Path):
    configure_registry(_config(root, db_file))
    coordinator = create_indexing_coordinator()
    result = asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )
    assert result["pipeline"] == "rust", result
    return coordinator


def _rows(coordinator) -> set[str]:
    return {row["file_path"] for row in coordinator._db.get_all_chunks_with_metadata()}


def _four_top_level_dirs(root: Path) -> None:
    """Enough top-level dirs that discovery chooses the parallel path."""
    for name in ("a", "b", "c", "d"):
        d = root / name
        d.mkdir()
        (d / "keep.py").write_text("def keep():\n    return 1\n", encoding="utf-8")


def test_parallel_worker_error_keeps_orphan_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    _four_top_level_dirs(root)
    doomed = root / "a" / "doomed.py"
    doomed.write_text("def doomed():\n    return 1\n", encoding="utf-8")

    coordinator = _index(root, tmp_path / "worker.duckdb")
    assert any("doomed.py" in p for p in _rows(coordinator))
    doomed.unlink()

    monkeypatch.setattr(ic, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(ic, "walk_subtree_worker", lambda *a, **k: ([], ["boom"]))
    asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )

    assert any("doomed.py" in p for p in _rows(coordinator)), _rows(coordinator)


def test_parallel_root_slice_error_keeps_orphan_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    _four_top_level_dirs(root)
    doomed = root / "doomed.py"
    doomed.write_text("def doomed():\n    return 1\n", encoding="utf-8")

    coordinator = _index(root, tmp_path / "rootslice.duckdb")
    assert any("doomed.py" in p for p in _rows(coordinator))
    doomed.unlink()

    monkeypatch.setattr(ic, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(ic, "walk_subtree_worker", lambda *a, **k: ([], []))

    def root_walk(*_args: object, **kwargs: object):
        sink = kwargs.get("error_sink")
        if isinstance(sink, list):
            sink.append(1)
        return [], {}

    monkeypatch.setattr(ic, "walk_directory_tree", root_walk)
    asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )

    assert any("doomed.py" in p for p in _rows(coordinator)), _rows(coordinator)


def test_git_ls_failure_keeps_orphan_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Mixed layout (a repo subtree plus a non-repo subtree) so discovery picks
    # the git backend and returns the partial listing directly, rather than
    # resolving to git_only and falling back to a complete sequential walk.
    root = tmp_path / "root"
    root.mkdir()
    plain = root / "plain"
    plain.mkdir()
    (plain / "keep.py").write_text("def keep():\n    return 1\n", encoding="utf-8")
    repo = root / "repo"
    repo.mkdir()
    (repo / "keep.py").write_text("def keep():\n    return 1\n", encoding="utf-8")
    doomed = repo / "doomed.py"
    doomed.write_text("def doomed():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)

    coordinator = _index(root, tmp_path / "git.duckdb")
    assert any("doomed.py" in p for p in _rows(coordinator))
    doomed.unlink()

    from chunkhound.utils import git_discovery
    from chunkhound.utils.git_safe import GitCommandError

    # Fail at the git boundary: `git ls-files` errors, so the repo listing is
    # partial (not empty).
    def boom(*_args: object, **_kwargs: object):
        raise GitCommandError("git ls-files failed")

    monkeypatch.setattr(git_discovery, "run_git", boom)
    asyncio.run(
        coordinator.process_directory(root, patterns=["**/*"], exclude_patterns=[])
    )

    assert any("doomed.py" in p for p in _rows(coordinator)), _rows(coordinator)


def test_scoped_native_walk_error_keeps_orphan_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scoped run with a tolerated walk error must not delete its own rows."""
    root = tmp_path / "repo"
    sub = root / "sub"
    sub.mkdir(parents=True)
    (sub / "kept.py").write_text("def kept():\n    return 1\n", encoding="utf-8")
    (root / "other.py").write_text("def other():\n    return 1\n", encoding="utf-8")
    doomed = sub / "gone.py"
    doomed.write_text("def gone():\n    return 1\n", encoding="utf-8")

    coordinator = _index(root, tmp_path / "scoped.duckdb")
    assert any("gone.py" in p for p in _rows(coordinator))
    doomed.unlink()

    from chunkhound.utils import file_patterns

    real_scan = file_patterns._rust_scan_files_counted

    def scan_reporting_one_error(*args, **kwargs):
        files, _errors = real_scan(*args, **kwargs)
        return files, max(1, _errors)

    monkeypatch.setattr(
        file_patterns, "_rust_scan_files_counted", scan_reporting_one_error
    )
    asyncio.run(
        coordinator.process_directory(sub, patterns=["**/*"], exclude_patterns=[])
    )

    assert any("gone.py" in p for p in _rows(coordinator)), _rows(coordinator)
