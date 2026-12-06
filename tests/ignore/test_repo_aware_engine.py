from __future__ import annotations

from pathlib import Path

import pytest

from tests.ignore._git_oracle import build_backend_engine, run_git


@pytest.mark.asyncio
async def test_repo_aware_engine_parent_child_rules(
    tmp_path: Path, backend: str
) -> None:
    root = tmp_path
    # Parent repo ignores *.txt. Real repos (git init), not bare .git dirs, so
    # the libgit2 backend can open them too.
    assert run_git(["init"], root).returncode == 0
    (root / ".gitignore").write_text("*.txt\n")

    # Child repo with its own .git, no .gitignore
    (root / "child").mkdir()
    assert run_git(["init"], root / "child").returncode == 0
    (root / "child" / "k.txt").write_text("x")

    eng = build_backend_engine(
        root,
        backend,
        config_exclude=["**/.git/**"],
    )

    # Parent match (ignored)
    assert eng.matches(root / "a.txt", is_dir=False) is not None
    # Inside child repo: should NOT be ignored by parent
    assert eng.matches(root / "child" / "k.txt", is_dir=False) is None
