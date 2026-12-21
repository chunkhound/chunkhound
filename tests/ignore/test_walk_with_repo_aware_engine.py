from __future__ import annotations

from pathlib import Path

from chunkhound.utils.file_patterns import walk_directory_tree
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
