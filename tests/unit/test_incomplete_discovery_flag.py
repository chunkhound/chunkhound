"""Every discovery backend must raise the incomplete-discovery marker.

`process_directory` disables orphan cleanup when `IndexingCoordinator.
_discovery_incomplete` is set. These tests pin the marker for the parallel
worker-error, parallel root-slice, git per-repo failure and git non-repo walk
paths — not just the sequential native-scan path covered by
`tests/contracts/test_bulk_path_is_rust_only.py`.
"""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services import indexing_coordinator as ic
from chunkhound.services.indexing_coordinator import IndexingCoordinator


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


def _coordinator(tmp_path: Path) -> IndexingCoordinator:
    db = DuckDBProvider(":memory:", base_directory=tmp_path)
    db.connect()
    (tmp_path / ".chunkhound.json").write_text(
        json.dumps({"version": "1.0"}), encoding="utf-8"
    )
    config = Config(target_dir=tmp_path)
    return IndexingCoordinator(db, tmp_path, None, {}, None, config)


def _four_top_level_dirs(root: Path) -> None:
    for name in ("a", "b", "c", "d"):
        d = root / name
        d.mkdir()
        (d / "f.py").write_text("x = 1\n", encoding="utf-8")


@pytest.mark.asyncio
async def test_parallel_worker_error_marks_discovery_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_top_level_dirs(tmp_path)
    coordinator = _coordinator(tmp_path)
    monkeypatch.setattr(ic, "ProcessPoolExecutor", _InlineExecutor)

    def failing_worker(*_args: object, **_kwargs: object):
        return [], ["worker exploded"]

    monkeypatch.setattr(ic, "walk_subtree_worker", failing_worker)

    files = await coordinator._discover_files(
        tmp_path, ["**/*.py"], [], parallel_discovery=True
    )

    assert files is not None
    assert coordinator._discovery_incomplete is True


@pytest.mark.asyncio
async def test_parallel_root_slice_error_marks_discovery_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _four_top_level_dirs(tmp_path)
    coordinator = _coordinator(tmp_path)
    monkeypatch.setattr(ic, "ProcessPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(ic, "walk_subtree_worker", lambda *a, **k: ([], []))

    def root_walk(*_args: object, **kwargs: object):
        sink = kwargs.get("error_sink")
        if isinstance(sink, list):
            sink.append(1)
        return [], {}

    monkeypatch.setattr(ic, "walk_directory_tree", root_walk)

    await coordinator._discover_files(
        tmp_path, ["**/*.py"], [], parallel_discovery=True
    )

    assert coordinator._discovery_incomplete is True


def test_git_per_repo_failure_marks_discovery_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "f.py").write_text("x = 1\n", encoding="utf-8")
    coordinator = _coordinator(tmp_path)
    monkeypatch.setattr(coordinator, "_get_or_detect_repo_roots", lambda *a, **k: [tmp_path])
    monkeypatch.setattr(coordinator, "_get_or_build_ignore_engine", lambda **k: None)

    from chunkhound.utils import git_discovery

    def boom(*_args: object, **_kwargs: object):
        raise RuntimeError("git ls-files failed")

    monkeypatch.setattr(git_discovery, "list_repo_files_via_git", boom)

    coordinator._discover_files_via_git(
        tmp_path, ["**/*.py"], [], fallback_to_python=True
    )

    assert coordinator._discovery_incomplete is True


def test_git_non_repo_walk_failure_marks_discovery_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "f.py").write_text("x = 1\n", encoding="utf-8")
    coordinator = _coordinator(tmp_path)
    monkeypatch.setattr(coordinator, "_get_or_detect_repo_roots", lambda *a, **k: [tmp_path])
    monkeypatch.setattr(coordinator, "_get_or_build_ignore_engine", lambda **k: None)

    from chunkhound.utils import file_patterns, git_discovery

    monkeypatch.setattr(
        git_discovery, "list_repo_files_via_git", lambda *a, **k: ([], {})
    )

    def boom(*_args: object, **_kwargs: object):
        raise RuntimeError("non-repo walk failed")

    monkeypatch.setattr(file_patterns, "walk_directory_tree", boom)

    coordinator._discover_files_via_git(
        tmp_path, ["**/*.py"], [], fallback_to_python=True
    )

    assert coordinator._discovery_incomplete is True
