import os
from pathlib import Path

import pytest

from chunkhound.utils.file_patterns import (
    should_exclude_path,
    should_include_file,
    walk_directory_tree,
)


def test_exclude_double_star_segment_wildcard_venv():
    base = Path("/workspaces/project")
    p = base / ".venv-docling" / "lib" / "python3.11" / "site-packages" / "pkg" / "mod.py"
    patterns = ["**/.venv*/**"]
    assert should_exclude_path(p, base, patterns, {}) is True


def test_exclude_double_star_segment_exact_venv():
    base = Path("/workspaces/project")
    p = base / ".venv" / "lib" / "python3.11" / "site-packages" / "pkg" / "mod.py"
    patterns = ["**/.venv/**"]
    assert should_exclude_path(p, base, patterns, {}) is True


def test_exclude_directory_suffix_phar():
    base = Path("/workspaces/project")
    p = base / "vendor.phar" / "data" / "file.txt"
    patterns = ["**/*.phar/**"]
    assert should_exclude_path(p, base, patterns, {}) is True


@pytest.mark.asyncio
async def test_walk_directory_tree_prunes_wildcard_dir_segments(tmp_path: Path):
    # Create structure
    (tmp_path / "src").mkdir(parents=True)
    (tmp_path / "src" / "a.py").write_text("print('ok')\n", encoding="utf-8")

    # .venv-docling subtree (should be pruned)
    venv_pkg = tmp_path / ".venv-docling" / "lib" / "python3.11" / "site-packages" / "pkg"
    venv_pkg.mkdir(parents=True)
    (venv_pkg / "b.py").write_text("# venv\n", encoding="utf-8")

    # *.phar directory (should be pruned)
    phar_dir = tmp_path / "vendor.phar" / "data"
    phar_dir.mkdir(parents=True)
    (phar_dir / "c.py").write_text("# phar\n", encoding="utf-8")

    # site-packages directly (should be pruned)
    sp_dir = tmp_path / "site-packages" / "other"
    sp_dir.mkdir(parents=True)
    (sp_dir / "d.py").write_text("# sp\n", encoding="utf-8")

    include = ["**/*.py"]
    exclude = ["**/.venv*/**", "**/*.phar/**", "**/site-packages/**"]

    files, _ = walk_directory_tree(
        start_path=tmp_path,
        root_directory=tmp_path,
        patterns=include,
        exclude_patterns=exclude,
        parent_gitignores={},
    )

    rels = sorted([f.relative_to(tmp_path).as_posix() for f in files])
    # Only the src/a.py file should be present
    assert rels == ["src/a.py"], f"unexpected files discovered: {rels}"


def test_walk_directory_tree_does_not_prune_a_heavy_named_scan_root(tmp_path: Path):
    """A scan root named like a HEAVY_DIRS entry is still walked.

    The skip list prunes subtrees *below* the scan root by name; applying it to
    the root itself made ``chunkhound index ~/proj/build`` (likewise dist,
    target, venv) report an empty scan for the whole workspace, which the
    pipeline treats as permission to delete every existing row for that
    directory.
    """
    root = tmp_path / "build"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("print('ok')\n", encoding="utf-8")

    # A HEAVY_DIRS-named subtree below the root is still pruned.
    heavy = root / "node_modules"
    heavy.mkdir()
    (heavy / "b.py").write_text("# vendored\n", encoding="utf-8")

    files, _ = walk_directory_tree(
        start_path=root,
        root_directory=root,
        patterns=["**/*.py"],
        exclude_patterns=[],
        parent_gitignores={},
    )

    rels = sorted(f.relative_to(root).as_posix() for f in files)
    assert rels == ["src/a.py"], f"unexpected files discovered: {rels}"

