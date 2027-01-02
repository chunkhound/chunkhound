"""Watchman junction discovery skips junctions under excluded directories."""

from __future__ import annotations

import os
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

from chunkhound.core.config.config import Config
from chunkhound.database_factory import create_services
from chunkhound.services.realtime.service import RealtimeIndexingService
from chunkhound.services.realtime_path_filter import RealtimePathFilter
from chunkhound.watchman import scope


def test_junction_discovery_prunes_excluded_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    (root / "node_modules" / "package").mkdir(parents=True)
    (root / "src" / "nested").mkdir(parents=True)
    (root / "src" / "file.py").touch()
    path_filter = RealtimePathFilter(config=Config(target_dir=root), root_path=root)
    visited: set[Path] = set()

    def excludes_directory(path: Path) -> bool:
        visited.add(path)
        return path_filter.excludes_directory(path)

    monkeypatch.setattr(scope, "sys", SimpleNamespace(platform="win32"))
    scope.discover_nested_windows_junction_scopes(root, excludes_directory)
    assert visited == {root / "node_modules", root / "src", root / "src" / "nested"}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junctions")
def test_junction_under_excluded_directory_gets_no_watch_scope(
    tmp_path: Path,
) -> None:
    import _winapi

    root = tmp_path / "repo"
    (root / "node_modules" / "@strasz").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / ".gitignore").write_text("shared/**\n!shared/keep.py\n", encoding="utf-8")
    package = tmp_path / "kit"
    shared = tmp_path / "shared"
    package.mkdir()
    shared.mkdir()
    (shared / "keep.py").touch()
    excluded_link = root / "node_modules" / "@strasz" / "kit"
    included_link = root / "shared"

    db_path = tmp_path / "db.duckdb"
    config = Config(
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={"exclude": ["**/node_modules/**"], "realtime_backend": "watchman"},
        target_dir=root,
    )
    with ExitStack() as cleanup:
        _winapi.CreateJunction(str(package), str(excluded_link))
        cleanup.callback(os.rmdir, excluded_link)
        _winapi.CreateJunction(str(shared), str(included_link))
        cleanup.callback(os.rmdir, included_link)
        services = create_services(db_path, config)
        cleanup.callback(services.provider.disconnect)
        service = RealtimeIndexingService(services, config)
        scopes = service._discover_nested_windows_junction_scopes(root)
        assert [scope.requested_path.name for scope in scopes] == ["shared"]
