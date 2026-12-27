import os
import shutil
import sys
from pathlib import Path

import pytest

from chunkhound.utils.git_discovery import list_repo_files_via_git


pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git binary required for git discovery tests")


def _init_repo(repo: Path) -> None:
    os.makedirs(repo, exist_ok=True)
    # Initialize a barebones repo
    assert shutil.which("git") is not None
    import subprocess

    subprocess.run(["git", "init"], cwd=str(repo), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def test_git_discovery_in_repo_root(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)

    # .gitignore to exclude build/
    (repo / ".gitignore").write_text("build/\n", encoding="utf-8")
    # Files
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("print('ok')\n", encoding="utf-8")
    (repo / "build").mkdir(parents=True)
    (repo / "build" / "ignored.txt").write_text("ignore\n", encoding="utf-8")

    # Discover via git from the repo root
    files, _stats = list_repo_files_via_git(repo, repo, include_patterns=["**/*.py"], config_excludes=[])
    rels = sorted([p.resolve().relative_to(repo).as_posix() for p in files])
    assert rels == ["src/a.py"]


def test_git_discovery_from_subdir(tmp_path: Path) -> None:
    repo = tmp_path / "repo2"
    _init_repo(repo)

    # Create structure
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "mod.py").write_text("print('x')\n", encoding="utf-8")
    (repo / "tools" / "gen.sh").parent.mkdir(parents=True)
    (repo / "tools" / "gen.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    start = repo / "src"
    files, _stats = list_repo_files_via_git(repo, start, include_patterns=["**/*.py"], config_excludes=[])
    rels = sorted([p.resolve().relative_to(repo).as_posix() for p in files])
    assert rels == ["src/pkg/mod.py"]


def test_git_discovery_lists_non_ascii_names(tmp_path: Path) -> None:
    # Git prints paths as UTF-8; decoding them with a Windows code page
    # (cp1252, cp950, ...) used to drop or empty the listing.
    repo = tmp_path / "repo3"
    _init_repo(repo)
    names = ["plain.py", "café.py", "說明.py"]
    for name in names:
        (repo / name).write_text("x = 1\n", encoding="utf-8")

    files, stats = list_repo_files_via_git(repo, repo, include_patterns=["**/*.py"], config_excludes=[])
    rels = sorted([p.relative_to(repo).as_posix() for p in files])
    assert rels == sorted(names)
    assert stats["git_ls_failed"] is False


@pytest.mark.skipif(sys.platform != "linux", reason="needs a filesystem that stores non-UTF-8 names")
def test_git_discovery_lists_undecodable_names(tmp_path: Path) -> None:
    repo = tmp_path / "repo4"
    _init_repo(repo)
    (repo / "plain.py").write_text("x = 1\n", encoding="utf-8")
    odd = repo / os.fsdecode(b"latin1-\xe9.py")
    odd.write_text("x = 1\n", encoding="utf-8")

    files, stats = list_repo_files_via_git(repo, repo, include_patterns=["**/*.py"], config_excludes=[])
    assert sorted(files) == sorted([repo / "plain.py", odd])
    assert stats["git_ls_failed"] is False
