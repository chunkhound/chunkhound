from __future__ import annotations

import os
from pathlib import Path

import pytest

from chunkhound.utils.file_patterns import walk_directory_tree
from chunkhound_native import IgnoreMatcher
from tests.ignore._git_oracle import build_backend_engine, run_git


def test_walk_directory_tree_with_repo_boundaries(tmp_path: Path, backend: str) -> None:
    root = tmp_path
    assert run_git(["init"], root).returncode == 0
    (root / ".gitignore").write_text("*.txt\n")
    (root / "subrepo").mkdir()
    assert run_git(["init"], root / "subrepo").returncode == 0
    (root / "subrepo" / "keep.txt").write_text("x")

    eng = build_backend_engine(
        root,
        backend,
        config_exclude=["**/.git/**"],
    )

    files, _ = walk_directory_tree(
        root,
        root,
        patterns=["**/*.txt"],
        exclude_patterns=[],
        parent_gitignores={},
        ignore_engine=eng,
    )
    rels = sorted([p.resolve().relative_to(root).as_posix() for p in files])
    assert "subrepo/keep.txt" in rels


def test_walk_honors_call_time_exclude_patterns(tmp_path: Path, backend: str) -> None:
    """A pattern passed to walk_directory_tree reaches a native engine's walk.

    The native matcher contributes its own config excludes to the scanner; the
    caller's ``exclude_patterns`` must be merged in too, or a pattern passed to
    the walk is silently dropped whenever the engine is native. Before Phase 6
    the default engine was the Python one, so the excludes still reached
    the scanner; the cutover made the native matcher always-on and lost them.
    """
    root = tmp_path
    (root / "keep.py").write_text("x")
    (root / "drop.py").write_text("x")

    eng = build_backend_engine(root, backend, config_exclude=["**/.git/**"])

    files, _ = walk_directory_tree(
        root,
        root,
        patterns=["**/*.py"],
        exclude_patterns=["drop.py"],
        parent_gitignores={},
        ignore_engine=eng,
    )
    names = sorted(p.name for p in files)
    assert "keep.py" in names
    assert "drop.py" not in names, f"call-time exclude dropped: {names}"


def test_walk_reaches_an_admitted_repository_far_below_an_ignored_directory(
    tmp_path: Path,
) -> None:
    root = tmp_path.resolve()
    repo = root / "far" / "a" / "b" / "c" / "repo"
    repo.mkdir(parents=True)
    assert run_git(["init"], root).returncode == 0
    assert run_git(["init"], repo).returncode == 0
    (root / ".gitignore").write_text("far/\n")
    app = repo / "app.py"
    app.write_text("x")
    matcher = IgnoreMatcher(str(root), ["gitignore"], [], "libgit2")

    assert matcher.should_index(str(app))
    assert app in map(Path, matcher.walk_files(root)[0])


def test_walk_reaches_a_file_that_a_config_exception_admits(
    tmp_path: Path, backend: str
) -> None:
    root = tmp_path.resolve()
    keep = root / "cache" / "keep.py"
    other = root / "dist" / "skip.py"
    for path in (keep, other):
        path.parent.mkdir()
        path.write_text("x")
    excludes = ["cache/", "dist/", "!cache/keep.py"]
    matcher = IgnoreMatcher(str(root), ["config"], excludes, backend)

    assert matcher.should_index(str(keep))
    # The exception does not reach into dist/, so that directory stays pruned.
    assert [Path(p) for p in matcher.walk_files(root)[0]] == [keep]


def test_walk_files_reports_an_unreadable_directory_under_a_local_ignore_rule(
    tmp_path: Path,
) -> None:
    """The walk cannot see whether an ignored, unreadable directory holds a
    repository, so it reports the directory instead of pruning it."""
    root = (tmp_path / "repo").resolve()
    locked = root / "locked"
    locked.mkdir(parents=True)
    assert run_git(["init"], root).returncode == 0
    (root / ".gitignore").write_text("locked/\n")
    matcher = IgnoreMatcher(str(root), ["gitignore"], [], "libgit2")

    locked.chmod(0)
    try:
        try:
            os.listdir(locked)
        except PermissionError:
            pass
        else:
            pytest.skip("cannot make a directory unreadable here (root or Windows)")
        _, unreadable = matcher.walk_files(root)
    finally:
        locked.chmod(0o755)
    assert [Path(p) for p in unreadable] == [locked]
