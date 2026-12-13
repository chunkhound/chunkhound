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
        use_inode_ordering=False,
        ignore_engine=eng,
    )
    rels = sorted([p.resolve().relative_to(root).as_posix() for p in files])
    assert "subrepo/keep.txt" in rels
