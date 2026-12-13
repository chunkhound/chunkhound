"""core.excludesFile end to end: real git config, real files, real discovery.

tests/unit/test_global_gitignore.py mocks the git-config lookup. These tests
point GIT_CONFIG_GLOBAL and HOME at a real gitconfig and check what ChunkHound
does with it today.

Two kinds of test live here:
- Code-contract tests (passing): assert what the code does per backend and per
  side (batch, realtime). They are the expectation.
- Git-oracle xfails (strict): assert what git does. They fail today where the
  code disagrees with git, and name the exact disagreement and location.

Where the global file is read: ``_collect_global_gitignore_patterns``
(chunkhound/utils/ignore_engine.py) flattens it to '**/' patterns. Batch uses
them through ``_extend_with_global_gitignore`` (indexing_coordinator.py).
pygit2 reads ``$HOME/.gitconfig``, so the fixture writes the same file to both
locations.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from chunkhound.services.realtime_path_filter import (
    RealtimePathFilter,
    RealtimePathFilterSettings,
)
from tests.ignore import _backends
from tests.ignore._batch_harness import batch_relpaths
from tests.ignore._git_isolation import git_config_home
from tests.ignore._git_oracle import git_ignored, run_git, write_file

# Shared ``backend`` fixture (python, libgit2 with pygit2 skip).
backend = _backends.backend

GLOBAL_PATTERNS = "*.glob\nscratch/\n"
ALL_FILES = ["keep.py", "x.glob", "scratch/a.py"]


@pytest.fixture
def global_excludes(tmp_path: Path) -> Iterator[Path]:
    home = tmp_path / "home"
    home.mkdir()
    excludes = home / "global-ignore"
    excludes.write_text(GLOBAL_PATTERNS, encoding="utf-8")
    gitconfig = home / ".gitconfig"
    gitconfig.touch()
    # Let git escape the value: '#', ';', backslashes, etc. in the path would
    # otherwise be parsed as comments or escapes. as_posix() keeps Windows
    # paths free of backslash escapes.
    subprocess.run(
        [
            "git",
            "config",
            "--file",
            str(gitconfig),
            "core.excludesFile",
            excludes.as_posix(),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    # Point both the git CLI and pygit2 at this config (pygit2 caches it).
    with git_config_home(home):
        yield excludes


def _files(root: Path) -> None:
    for rel in ALL_FILES:
        write_file(root, rel)


def _git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    assert run_git(["init"], repo).returncode == 0
    _files(repo)
    return repo


@pytest.fixture
def git_repo(tmp_path: Path, global_excludes: Path) -> Path:
    """Setup for xfail tests: runs unmarked so only the semantic check is xfail."""
    return _git_repo(tmp_path)


def _plain_dir(tmp_path: Path) -> Path:
    plain = tmp_path / "plain"
    plain.mkdir()
    _files(plain)
    return plain


def _realtime_admitted_in_fresh_interpreter(
    root: Path, home: Path, backend: str
) -> set[str]:
    """Run the libgit2 realtime check in a new process (clean pygit2 config)."""
    script = (
        "import json,sys\n"
        "from pathlib import Path\n"
        "from tests.ignore._git_isolation import git_config_home\n"
        "from tests.ignore.test_global_excludes_end_to_end import "
        "_realtime_admitted\n"
        "with git_config_home(Path(sys.argv[2])):\n"
        "    admitted = _realtime_admitted(Path(sys.argv[1]), sys.argv[3])\n"
        "print(json.dumps(sorted(admitted)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(root), str(home), backend],
        capture_output=True,
        text=True,
        check=True,
        env=os.environ.copy(),
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    return set(json.loads(proc.stdout.strip().splitlines()[-1]))


def _realtime_admitted(root: Path, backend: str) -> set[str]:
    flt = RealtimePathFilter(
        config=None,
        root_path=root,
        settings=RealtimePathFilterSettings(
            include_patterns=("**/*",),
            ignore_sources=("gitignore",),
            gitignore_backend=backend,
            index_unknown_files=True,
        ),
    )
    return {rel for rel in ALL_FILES if flt.should_index(root / rel)}


# --- oracle precondition (git itself) -----------------------------------------


def test_fixture_gives_git_the_global_file(
    tmp_path: Path, global_excludes: Path
) -> None:
    """Precondition: git honors the fixture's core.excludesFile."""
    repo = _git_repo(tmp_path)
    assert git_ignored(ALL_FILES, repo) == {
        "keep.py": False,
        "x.glob": True,
        "scratch/a.py": True,
    }


# --- batch, git repo (git ls-files path) --------------------------------------


@pytest.mark.asyncio
@pytest.mark.usefixtures("clean_environment")
async def test_batch_in_git_repo_applies_glob_but_not_dir_pattern(
    tmp_path: Path, global_excludes: Path, backend: str
) -> None:
    """Code today: in a git repo batch drops '*.glob' but keeps scratch/a.py.

    Batch uses git ls-files (git_only), so the gitignore backend does not reach
    it. The global 'scratch/' is flattened to '**/scratch/', which does not
    match files under scratch/ (file_patterns.should_exclude_path).
    """
    repo = _git_repo(tmp_path)
    assert await batch_relpaths(repo, tmp_path, backend, index_unknown_files=True) == [
        "keep.py",
        "scratch/a.py",
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("clean_environment")
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "git ignores scratch/a.py via core.excludesFile 'scratch/', but "
        "batch keeps it: _extend_with_global_gitignore "
        "(indexing_coordinator.py) flattens it to '**/scratch/', which "
        "file_patterns.should_exclude_path does not match for files "
        "under the directory"
    ),
)
async def test_batch_in_git_repo_drops_scratch_dir_like_git(
    git_repo: Path, tmp_path: Path, backend: str
) -> None:
    assert await batch_relpaths(
        git_repo, tmp_path, backend, index_unknown_files=True
    ) == ["keep.py"]


# --- batch, plain directory (no git repo) -------------------------------------


@pytest.mark.asyncio
@pytest.mark.usefixtures("clean_environment")
async def test_batch_in_plain_dir_does_not_apply_core_excludes(
    tmp_path: Path, global_excludes: Path, backend: str
) -> None:
    """Code today: a non-repo directory gets no core.excludesFile filtering.

    There is no git repo, so git has no opinion here and this is not a git-oracle
    xfail. The global patterns are added to a local list in
    _extend_with_global_gitignore, but the walker receives exclude_patterns, and
    build_repo_aware_ignore_engine only reads .gitignore and config excludes for
    a non-repo root. So all three files are kept on both backends.
    """
    _backends.skip_unless_production_backend(
        backend, "test_batch_in_plain_dir_does_not_apply_core_excludes"
    )
    plain = _plain_dir(tmp_path)
    assert await batch_relpaths(plain, tmp_path, backend, index_unknown_files=True) == [
        "keep.py",
        "scratch/a.py",
        "x.glob",
    ]


# --- realtime -----------------------------------------------------------------


def test_realtime_admission_of_core_excludes_files_per_backend(
    tmp_path: Path, global_excludes: Path, backend: str
) -> None:
    """Realtime honors core.excludesFile only on the libgit2 (and rust-libgit2)
    backend.

    python / rust (python mode): the engine reads .gitignore and config excludes
    only, so all files are admitted.
    libgit2 / rust-libgit2 (libgit2 mode): the global file is read (the fixture
    sets HOME), so the git-ignored files are dropped, matching git.

    The libgit2 paths are checked in a fresh interpreter. pygit2 caches the
    global config per process, so an earlier libgit2 test (e.g.
    test_git_parity_slash_anchor) would otherwise leave a stale HOME in effect
    and change this result; the native matcher reads the same config, so it runs
    the same way.
    """
    repo = _git_repo(tmp_path)
    libgit2_like = backend in ("libgit2", "rust-libgit2")
    if libgit2_like:
        admitted = _realtime_admitted_in_fresh_interpreter(
            repo, global_excludes.parent, backend
        )
    else:
        admitted = _realtime_admitted(repo, backend)
    expected = {"keep.py"} if libgit2_like else set(ALL_FILES)
    assert admitted == expected


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "git ignores x.glob and scratch/a.py via core.excludesFile, but python "
        "realtime admits both: the python engine (build_repo_aware_ignore_engine, "
        "realtime_path_filter.py) has no global-excludes source"
    ),
)
def test_realtime_python_drops_core_excludes_files_like_git(git_repo: Path) -> None:
    assert _realtime_admitted(git_repo, "python") == {"keep.py"}
