"""A burst of events under an excluded directory matches each directory once.

Every file event under node_modules/ used to run the full ignore match for the
file itself, repeating the match that already excludes its directory: about
0.43 ms per event, 20 s for one junction to a real node_modules tree.

The kept directory decisions must never change an answer: where the policy
depends on more than the path (a link the engine resolves, a nested repository
with its own rules, rules libgit2 rereads), each path is still asked.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.services.realtime_path_filter import RealtimePathFilter
from chunkhound.utils import ignore_engine


def _count_matches(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Count work at the boundary between the filter and its chosen matcher."""
    calls: list[Path] = []
    build = ignore_engine.build_repo_aware_ignore_engine

    def counting_engine(*args, **kwargs):
        engine = build(*args, **kwargs)
        matches = engine.matches

        def counting(path: Path, is_dir: bool):
            calls.append(path)
            return matches(path, is_dir)

        monkeypatch.setattr(engine, "matches", counting)
        return engine

    monkeypatch.setattr(
        ignore_engine, "build_repo_aware_ignore_engine", counting_engine
    )
    return calls


def _config(tmp_path: Path, root: Path, **indexing) -> Config:
    return Config(
        database={"provider": "duckdb", "path": str(tmp_path / "db.duckdb")},
        indexing=indexing,
        target_dir=root,
    )


def _burst(root: Path) -> list[Path]:
    return [
        root / "node_modules" / f"pkg{i % 5}" / "lib" / f"f{i}.js" for i in range(200)
    ]


def test_files_under_an_excluded_directory_skip_per_file_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    cfg = _config(tmp_path, root, include=["**/*.js"], exclude=["**/node_modules/"])
    calls = _count_matches(monkeypatch)
    path_filter = RealtimePathFilter(config=cfg, root_path=root)

    burst = _burst(root)
    assert not any(path_filter.should_index(p) for p in burst)
    # At most one match per directory the burst touches; per file would be 200.
    directories = {p.parent for p in burst} | {p.parent.parent for p in burst}
    assert 0 < len(calls) <= len(directories | {root / "node_modules"}), len(calls)

    assert path_filter.should_index(root / "src" / "app.js")


def test_directory_decisions_start_over_past_their_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kept decisions are bounded; past the bound they are made again."""
    root = tmp_path / "repo"
    root.mkdir()
    cfg = _config(tmp_path, root, include=["**/*.js"], exclude=["**/pkg*/"])
    calls = _count_matches(monkeypatch)
    path_filter = RealtimePathFilter(config=cfg, root_path=root)

    # One more than the 8,192-directory budget. At least one decision must
    # be made again, regardless of which entries the filter evicts.
    directories = [root / f"pkg{i}" for i in range(8193)]
    assert all(path_filter.excludes_directory(p) for p in directories)
    calls.clear()
    assert all(path_filter.excludes_directory(p) for p in directories)
    assert calls, "the filter retained more than 8,192 directory decisions"
    assert path_filter.should_index(root / "src" / "app.js")


def _link_directory(link: Path, target: Path) -> None:
    if sys.platform == "win32":
        import _winapi  # A junction needs no admin rights or Developer Mode.

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_an_exclusion_decided_through_a_link_is_not_kept(tmp_path: Path) -> None:
    """alias/ sits in no repository, so the engine judges it by resolving it.

    While it links to repo/ignored/ it is excluded. Once a real directory
    replaces the link, it and its files are admitted, as the engine admits
    them when asked directly.
    """
    root = tmp_path / "workspace"
    (root / "repo" / ".git").mkdir(parents=True)
    (root / "repo" / "ignored").mkdir()
    alias = root / "alias"
    _link_directory(alias, root / "repo" / "ignored")
    cfg = _config(tmp_path, root, include=["**/*.py"], exclude=["/ignored/"])
    path_filter = RealtimePathFilter(config=cfg, root_path=root)

    assert path_filter.excludes_directory(alias)
    assert not path_filter.should_index(alias / "app.py")

    if sys.platform == "win32":
        alias.rmdir()  # Removes the junction, not its target.
    else:
        alias.unlink()
    alias.mkdir()
    (alias / "app.py").write_text("A = 1\n", encoding="utf-8")

    assert not path_filter.excludes_directory(alias)
    assert path_filter.should_index(alias / "app.py")


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_libgit2_backend_sees_a_removed_ignore_rule(tmp_path: Path) -> None:
    """libgit2 rereads .gitignore, so a directory decision must not outlive it."""
    pytest.importorskip("pygit2")
    root = tmp_path / "repo"
    (root / "foo").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    gitignore = root / ".gitignore"
    gitignore.write_text("foo/\n", encoding="utf-8")
    cfg = Config(
        database={"provider": "duckdb", "path": str(tmp_path / "db.duckdb")},
        indexing={
            "include": ["**/*.py"],
            "exclude": [],
            "exclude_sentinel": ".gitignore",
            "gitignore_backend": "libgit2",
        },
        target_dir=root,
    )
    path_filter = RealtimePathFilter(config=cfg, root_path=root)

    assert not path_filter.should_index(root / "foo" / "a.py")
    assert path_filter.excludes_directory(root / "foo")

    gitignore.write_text("# nothing ignored any more\n", encoding="utf-8")

    assert path_filter.should_index(root / "foo" / "b.py")
    assert not path_filter.excludes_directory(root / "foo")
