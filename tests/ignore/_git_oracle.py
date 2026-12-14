"""Shared git-as-oracle helpers for tests/ignore/ parity tests.

Helper-test mapping (Phase 6, when the helper tests were deleted). Each row
names the behavior-level test that covers the same behavior, or says it is not
covered at behavior level. The Phase 6 cutover removed the Python ignore engine
and the ``os.walk`` fallback, so the helper tests whose *subject* was deleted
(`tests/unit/test_prune_helpers.py`,
`tests/unit/test_discovery_backend_gitignore_prune.py`) are gone. A helper test
is only deleted together with its helper: where the helper survives, its test
stays (see the `_fnmatch_to_gitignore` row).

- tests/test_fnmatch_to_gitignore.py (_fnmatch_to_gitignore table)
                                    -> KEPT, because the helper survives: the
                                       ``scan_files`` exclude path still calls it
                                       (whenever the walker has no native
                                       engine), so its table test stays with it.
                                       NOTE: no parity test can substitute for
                                       it. tests/test_rust_scanner.py::
                                       test_walk_applies_exclude_patterns_like_a_direct_scan
                                       compares two runs that both call the same
                                       transform, so
                                       a wrong transform is equally wrong on both
                                       sides and the comparison still passes;
                                       parity catches divergence, not shared
                                       error.
- tests/unit/test_prune_helpers.py (_extract_include_prefixes,
  _can_prune_dir_by_prefix, _should_prune_heavy_dir)
                                    -> DELETED with the helpers: the Phase 6
                                       os.walk fallback that used them is gone.
                                       The plain-dir walk user exclude is
                                       covered by
                                       ignore/test_ignore_matrix_new_cases.py::
                                       test_user_exclude_subtree_pattern_walk_
                                       uses_requested_backend.
- tests/unit/test_global_gitignore.py (mocked git config)
                                    -> DELETED. The surviving
                                       ``_collect_global_gitignore_patterns``
                                       and the real ``core.excludesFile``
                                       behavior are covered end to end by
                                       ignore/test_global_excludes_end_to_end.py:
                                       test_batch_in_git_repo_applies_glob_but_
                                       not_dir_pattern (the 'scratch/' dir
                                       pattern) and
                                       test_realtime_python_drops_core_excludes_
                                       files_like_git ('*.glob' + 'scratch/').
- tests/unit/test_discovery_backend_gitignore_prune.py (repo-root prune gate)
                                    -> DELETED. Its subject,
                                       ``IndexingCoordinator._get_or_detect_repo_
                                       roots`` (the repo-root cache key), is
                                       internal to the coordinator and is not
                                       covered at behavior level in
                                       tests/ignore.
- tests/ignore/test_detect_repo_roots_gitignore_prune.py (detect_repo_roots prune)
                                    -> itself; no git-parity test covers prune.
- tests/test_rust_scanner.py::test_heavy_dir_anchor_conflict_declines_
  rust_fast_path (fast-path decline)
                                    -> DELETED with the fallback: there is no
                                       slow Python path left to decline to.
- tests/realtime/test_realtime_ignore_parity.py::test_realtime_path_filter_
  logs_*_once (log-once)
                                    -> KEPT: wrapper must still log errors once.

Git is the oracle: decisions come from `git check-ignore --no-index`.
Engines are built through build_repo_aware_ignore_engine, so each ``backend``
(see conftest.py) is exercised the same way production builds it.

Remaining documented divergences
-------------------------------

Every entry here is a divergence that the Phase 6 cutover did **not** close, and
each is recorded by a strict, named xfail that points at it. The two divergences
the cutover did close (the libgit2 ``!keep.log`` re-include and the libgit2
submodule-directory false positive) are gone from this list and from the tests
that recorded them.

- Global ``core.excludesFile`` directory patterns: batch flattens ``scratch/`` to
  ``**/scratch/`` and keeps files under it
  (``test_global_excludes_end_to_end.py``: ``..._drops_scratch_dir_like_git``).
- Python-mode realtime has no ``core.excludesFile`` source (only the libgit2
  rules read it), so it admits files git ignores
  (``test_global_excludes_end_to_end.py``: ``..._core_excludes_files...``).
- Git-repo batch discovery keeps a tracked-but-ignored file
  (``test_ignore_matrix_new_cases.py``: ``..._batch_discovery_drops_it``).

``.chignore`` is not a divergence and no longer an open question
--------------------------------------------------------------

``.chignore`` is not applied by any backend. The design page used to claim
python mode honored it; that claim was false (the code path was removed before
Phase 1) and has been **dropped** from the design rather than implemented —
decided during Phase 6. git has no ``.chignore`` concept, so "matches git" does
not apply and there is nothing to xfail: the tests assert the documented
behavior (not applied) directly.

The cross-path suite (``test_cross_path_consistency.py``) covers the two
``scan_files`` ↔ ``should_index`` layouts (``.git/info/exclude`` in libgit2 mode
and the non-repo root-only overlay in python mode); Phase 5 rebuilt ``scan_files``
on the matcher, so both now pass without an xfail.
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

    Every backend is served by the one native matcher now, so the check is that
    the factory really returned ``RustIgnoreMatcher`` and not some other object.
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
    """Build the repo-aware engine for ``backend`` and verify what was built.

    Every backend goes through the production factory
    (``build_repo_aware_ignore_engine``), so the native backends exercise the
    same dispatch the realtime and batch paths use.
    """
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
