"""Nested .gitignore parity tests.

Checks that each ``backend`` matches ``git check-ignore`` for .gitignore files
in subdirectories, including negation and anchored patterns. Setup, backend
verification and every path are normal assertions: the libgit2 ``!keep.log``
re-include that used to be a strict xfail is now checked strictly (see below).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.ignore._git_oracle import (
    build_backend_engine,
    engine_ignored,
    git_ignored,
    run_git,
    write_file,
)

KEEP_LOG = "sub/keep.log"

# The libgit2 ``!keep.log`` re-include disagreement used to be isolated as a
# strict xfail here. The native matcher honors the re-include in both modes and
# matches git, so the path is now checked strictly with every other path.


def _build_nested_repo(tmp_path: Path) -> tuple[Path, list[str]]:
    repo = tmp_path
    assert run_git(["init"], repo).returncode == 0

    # Root .gitignore: ignore logs everywhere and a root-only file
    write_file(repo, ".gitignore", "*.log\n/only-at-root.txt\n")

    # Subdirectory .gitignore: ignore 'build/' inside sub, but re-include keep.log
    write_file(repo, "sub/.gitignore", "build/\n!keep.log\n")

    write_file(repo, "a.log")
    write_file(repo, "only-at-root.txt")
    write_file(repo, "sub/b.log")
    write_file(repo, KEEP_LOG)
    write_file(repo, "sub/build/tool.txt")
    write_file(repo, "other/build/tool.txt")

    rels = [
        "a.log",  # ignored by root *.log
        "only-at-root.txt",  # ignored by root anchored path
        "sub/b.log",  # ignored by root *.log (still ignored)
        KEEP_LOG,  # re-included by sub/.gitignore
        "sub/build/tool.txt",  # ignored by sub/.gitignore build/
        "other/build/tool.txt",  # not ignored (no sub/.gitignore in 'other')
    ]
    return repo, rels


@pytest.fixture
def nested_repo(tmp_path: Path) -> tuple[Path, list[str]]:
    return _build_nested_repo(tmp_path)


@pytest.mark.asyncio
async def test_git_parity_nested_negation_and_anchoring(
    nested_repo: tuple[Path, list[str]], backend: str
) -> None:
    repo, rels = nested_repo
    # Unmarked: fails loudly if the requested backend is not the engine built.
    # No path is carved out any more: the libgit2 ``!keep.log`` gap that used to
    # exclude KEEP_LOG here was closed by the native matcher (Phase 6).
    build_backend_engine(repo, backend)

    gmap = git_ignored(rels, repo)
    emap = engine_ignored(rels, repo, backend)

    assert emap == gmap


@pytest.mark.asyncio
async def test_nested_keep_log_reinclude_is_honored(
    nested_repo: tuple[Path, list[str]], backend: str
) -> None:
    """A ``!keep.log`` re-include in a nested .gitignore is honored in both modes.

    The Python libgit2 engine dropped it (a recorded Phase 1 gap); the native
    matcher honors it and matches git in both modes, so the gap is closed and
    there is no longer a backend where this disagrees.
    """
    repo, _ = nested_repo
    # The engine must really be the requested backend before the comparison.
    build_backend_engine(repo, backend)
    assert engine_ignored([KEEP_LOG], repo, backend) == git_ignored([KEEP_LOG], repo)
