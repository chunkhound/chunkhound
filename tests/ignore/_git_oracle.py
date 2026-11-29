"""Shared git-as-oracle helpers for tests/ignore/ parity tests.

Helper-test mapping (Phase 1). Helper tests stay until Phase 6. Each row
names the behavior-level test that covers the same behavior, or says it is
not yet covered.

- tests/test_fnmatch_to_gitignore.py (_fnmatch_to_gitignore table)
                                    -> NOT YET COVERED at behavior level;
                                       only the helper test checks it.
- tests/unit/test_prune_helpers.py (_extract_include_prefixes,
  _can_prune_dir_by_prefix, _should_prune_heavy_dir)
                                    -> NOT YET COVERED at behavior level.
                                       ignore/test_ignore_matrix_new_cases.py
                                       test_user_exclude_subtree_pattern_walk_
                                       uses_requested_backend covers only the
                                       plain-dir walk user exclude.
- tests/unit/test_global_gitignore.py (mocked git config)
                                    -> ignore/test_global_excludes_end_to_end.py
                                       (real core.excludesFile; batch + realtime).
- tests/unit/test_discovery_backend_gitignore_prune.py (repo-root prune gate)
                                    -> NOT YET COVERED at behavior level in
                                       tests/ignore; the unit file is the only
                                       coverage.
- tests/ignore/test_detect_repo_roots_gitignore_prune.py (detect_repo_roots prune)
                                    -> itself; no git-parity test covers prune.
- tests/test_rust_scanner.py::test_heavy_dir_anchor_conflict_declines_
  rust_fast_path (fast-path decline)
                                    -> itself. NOT covered by
                                       contracts/test_ignore_batch_realtime_
                                       consistency.py, which uses only
                                       include=['**/*'] and no anchored pattern.
- tests/realtime/test_realtime_ignore_parity.py::test_realtime_path_filter_
  logs_*_once (log-once)
                                    -> KEPT: wrapper must still log errors once.

Git is the oracle: decisions come from `git check-ignore --no-index`.
Engines are built through build_repo_aware_ignore_engine, so each ``backend``
(see conftest.py) is exercised the same way production builds it.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chunkhound.utils.ignore_engine import (
        RepoAwareIgnoreEvaluator,
        RepoAwareLibgit2Evaluator,
    )


def run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.safecrlf=false",
            *args,
        ],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        check=False,
    )


def write_file(repo: Path, rel: str, text: str = "x") -> None:
    """Create ``repo/rel`` (and parents) with ``text``, UTF-8."""
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class GitCheckIgnoreError(subprocess.CalledProcessError):
    """``git check-ignore`` failed (exit code not 0 or 1); stderr is in the message."""

    def __str__(self) -> str:
        return f"{super().__str__()}: {(self.stderr or '').strip()}"


def git_ignored(paths: Iterable[str], repo: Path) -> dict[str, bool]:
    """Return {path: is_ignored} from ``git check-ignore -q --no-index``.

    Exit 0 means ignored, exit 1 means not ignored. Any other exit code is an
    error (bad repo, bad args, ...) and raises instead of reading as "not ignored".
    """
    out: dict[str, bool] = {}
    for p in paths:
        proc = run_git(["check-ignore", "-q", "--no-index", "--", p], repo)
        if proc.returncode not in (0, 1):
            raise GitCheckIgnoreError(
                proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr
            )
        out[p] = proc.returncode == 0
    return out


def assert_engine_backend(
    eng: RepoAwareIgnoreEvaluator | RepoAwareLibgit2Evaluator, backend: str
) -> None:
    """Fail loudly if the built engine is not the requested backend.

    libgit2 can silently degrade: when pygit2 imports but a repo fails to
    open, RepoAwareLibgit2Evaluator is still returned with fewer opened repos
    (ignore_engine.py, RepoAwareLibgit2Evaluator.__init__). Nothing falls back
    to python there, so the open-repo check is what catches it.
    """
    from chunkhound.utils.ignore_engine import (
        RepoAwareIgnoreEvaluator,
        RepoAwareLibgit2Evaluator,
    )

    expected = {
        "python": RepoAwareIgnoreEvaluator,
        "libgit2": RepoAwareLibgit2Evaluator,
    }[backend]
    assert type(eng) is expected, (
        f"requested backend {backend!r} but engine is {type(eng).__name__}"
    )
    if isinstance(eng, RepoAwareLibgit2Evaluator):
        opened = set(eng._repos)  # private: which pygit2 repos actually opened
        assert opened == set(eng.repo_roots), (
            f"libgit2 opened {len(opened)} of {len(eng.repo_roots)} repo(s); "
            "the engine would silently ignore nothing for the rest"
        )


def build_backend_engine(
    repo: Path,
    backend: str = "python",
    *,
    sources: Iterable[str] = ("gitignore",),
    config_exclude: Iterable[str] = (),
) -> RepoAwareIgnoreEvaluator | RepoAwareLibgit2Evaluator:
    """Build the repo-aware engine for ``backend`` and verify what was built."""
    from chunkhound.utils.ignore_engine import build_repo_aware_ignore_engine

    eng = build_repo_aware_ignore_engine(
        repo,
        sources=list(sources),
        chignore_file=".chignore",
        config_exclude=list(config_exclude),
        backend=backend,
    )
    assert_engine_backend(eng, backend)
    return eng


def engine_ignored(
    paths: Iterable[str],
    repo: Path,
    backend: str = "python",
    config_exclude: list[str] | None = None,
    *,
    is_dir: bool = False,
) -> dict[str, bool]:
    """Return {path: is_ignored} from the repo-aware engine for ``backend``."""
    eng = build_backend_engine(repo, backend, config_exclude=config_exclude or [])
    return {p: eng.matches(repo / p, is_dir=is_dir) is not None for p in paths}
