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

Documented Python-bug exceptions (Phase 3)
------------------------------------------

These are divergences where the *Python* engine (not the Rust matcher) is wrong.
They stay as strict, named xfails with the corrected expectation until the
Python engine is deleted in Phase 6; the Rust matcher already matches git on all
of them. Each entry names the xfail that records it.

- libgit2 re-includes: ``!keep.log`` after a nested ``.gitignore`` exclude is not
  honored (``test_git_parity_nested.py::test_libgit2_nested_keep_log_known_gap``).
- Global ``core.excludesFile`` directory patterns: batch flattens ``scratch/`` to
  ``**/scratch/`` and keeps files under it
  (``test_global_excludes_end_to_end.py``: ``..._drops_scratch_dir_like_git``).
- Python realtime has no ``core.excludesFile`` source, so it admits files git
  ignores (``test_global_excludes_end_to_end.py``: ``..._core_excludes_files...``).
- Git-repo batch discovery keeps a tracked-but-ignored file
  (``test_ignore_matrix_new_cases.py``: ``..._batch_discovery_drops_it``).
- libgit2 reports a submodule's inner directory as ignored
  (``test_ignore_matrix_new_cases.py``: ``..._submodule_directory_...``).

Open design question (not a Python bug)
---------------------------------------

- ``.chignore`` is not applied by any backend, though the design says python mode
  honors it (``test_ignore_matrix_new_cases.py``:
  ``test_chignore_wiki_claim_python_honors_it``). The native matcher ignores it
  too (``src/ignore_matcher/py.rs``), so removing the Python engine does not close
  this, and git has no ``.chignore`` concept, so "matches git" does not apply. It
  stays a strict xfail until the intended behavior is decided.

The cross-path suite (``test_cross_path_consistency.py``) adds the two
``scan_files`` ↔ ``should_index`` gaps that Phase 5 closes.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tests.ignore._backends import (
    BACKEND_SPECS,
    expected_evaluator_class,
    require_known_backend,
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


def assert_engine_backend(eng: object, backend: str) -> None:
    """Fail loudly if the built engine is not the requested backend.

    libgit2 can silently degrade: when pygit2 imports but a repo fails to
    open, RepoAwareLibgit2Evaluator is still returned with fewer opened repos
    (ignore_engine.py, RepoAwareLibgit2Evaluator.__init__). Nothing falls back
    to python there, so the open-repo check is what catches it.
    """
    spec = BACKEND_SPECS[require_known_backend(backend)]
    expected = expected_evaluator_class(backend)
    assert type(eng) is expected, (
        f"requested backend {backend!r} but engine is {type(eng).__name__}"
    )
    if spec.verify is not None:
        spec.verify(eng)


def build_backend_engine(
    repo: Path,
    backend: str = "python",
    *,
    sources: Iterable[str] = ("gitignore",),
    config_exclude: Iterable[str] = (),
) -> Any:
    """Build the repo-aware engine for ``backend`` and verify what was built."""
    from chunkhound.utils.ignore_engine import build_repo_aware_ignore_engine

    if backend in ("rust", "rust-libgit2"):
        from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher

        native_backend = "libgit2" if backend == "rust-libgit2" else "python"
        rust_eng = RustIgnoreMatcher(
            repo,
            sources=list(sources),
            chignore_file=".chignore",
            config_exclude=list(config_exclude),
            backend=native_backend,
        )
        assert_engine_backend(rust_eng, backend)
        return rust_eng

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
