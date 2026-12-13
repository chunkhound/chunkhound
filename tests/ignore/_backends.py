"""Shared ``backend`` fixture and backend registry for ignore-engine tests.

Imported by tests/ignore/conftest.py, tests/ignore/_git_oracle.py and by
tests/contracts/ and tests/realtime/ so every suite that parametrizes over
gitignore backends uses the same list, the same expected engine class and the
same libgit2 skip rule.

``BACKEND_SPECS`` is the ONE mapping: backend name -> expected evaluator class
name (in ``chunkhound.utils.ignore_engine``) plus an optional extra check.
``IGNORE_BACKENDS`` (the fixture params), ``require_known_backend`` and
``assert_engine_backend`` all read from it. Phase 2 adds "rust" here only.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import pytest


class BackendSpec(NamedTuple):
    evaluator_name: str  # class name in chunkhound.utils.ignore_engine
    verify: Callable[[Any], None] | None = None  # extra per-backend check


def _verify_libgit2_repos_open(eng: Any) -> None:
    """libgit2 can silently degrade: a repo that fails to open is dropped.

    Nothing falls back to python there, so the open-repo check catches it.
    """
    opened = set(eng._repos)  # private: which pygit2 repos actually opened
    assert opened == set(eng.repo_roots), (
        f"libgit2 opened {len(opened)} of {len(eng.repo_roots)} repo(s); "
        "the engine would silently ignore nothing for the rest"
    )


# Single source of truth for backend names.
# "rust" / "rust-libgit2" build the native IgnoreMatcher (Phase 2, dead at
# runtime) in python / libgit2 mode. Their evaluator_name is "RustIgnoreMatcher"
# (the wrapper in chunkhound.utils.rust_ignore_matcher), not an ignore_engine class.
BACKEND_SPECS: dict[str, BackendSpec] = {
    "python": BackendSpec("RepoAwareIgnoreEvaluator"),
    "libgit2": BackendSpec("RepoAwareLibgit2Evaluator", _verify_libgit2_repos_open),
    "rust": BackendSpec("RustIgnoreMatcher"),
    "rust-libgit2": BackendSpec("RustIgnoreMatcher"),
}

RUST_BACKENDS: tuple[str, ...] = ("rust", "rust-libgit2")

# Fixture parameter list, derived from the mapping.
IGNORE_BACKENDS: tuple[str, ...] = tuple(BACKEND_SPECS)


def require_known_backend(name: str) -> str:
    """Return ``name`` if it is a known backend; raise otherwise.

    Production ``build_repo_aware_ignore_engine`` only special-cases "libgit2"
    and silently builds the python engine for any other string, so tests must
    never pass an unchecked name through.
    """
    if name not in BACKEND_SPECS:
        raise ValueError(
            f"unknown ignore backend {name!r}; expected one of {IGNORE_BACKENDS}"
        )
    return name


def expected_evaluator_class(name: str) -> type:
    """Resolve the evaluator class a backend must build (lazy import)."""
    spec_name = BACKEND_SPECS[require_known_backend(name)].evaluator_name
    if name in RUST_BACKENDS:
        from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher

        return RustIgnoreMatcher
    from chunkhound.utils import ignore_engine

    cls: type = getattr(ignore_engine, spec_name)
    return cls


# Phase that wires the Rust matcher into the remaining pipelines. Phase 4 put
# the realtime path on the matcher; the batch walk discovers through the same
# factory, but the batch pipeline tests below also compare against
# ``scan_files``/discovery output that Phase 5 rebuilds on the matcher, so they
# stay skipped until then. Rust values skip only the tests listed below.
RUST_PIPELINE_PHASE = "Phase 5 (batch pipeline)"

# Test-function names that still run a batch pipeline whose output Phase 5
# changes. Keep this list explicit so a new pipeline test cannot be silently
# skipped.
RUST_PIPELINE_SKIP_TESTS: frozenset[str] = frozenset(
    {
        "test_batch_and_realtime_agree_on_every_file",
        "test_info_exclude_per_side_behavior",
        "test_batch_in_plain_dir_does_not_apply_core_excludes",
        "test_user_exclude_subtree_pattern_walk_uses_requested_backend",
    }
)


def skip_unless_production_backend(backend: str, test_name: str) -> None:
    """Skip a Rust value only for a batch-pipeline test on the tracked list.

    Any other test that reaches this with a Rust value fails loudly.
    """
    if backend not in RUST_BACKENDS:
        return
    if test_name not in RUST_PIPELINE_SKIP_TESTS:
        raise AssertionError(
            f"{test_name} runs a pipeline with backend {backend!r} but is not in "
            "RUST_PIPELINE_SKIP_TESTS (tests/ignore/_backends.py)"
        )
    pytest.skip(
        f"Rust matcher is not wired into the batch pipeline until "
        f"{RUST_PIPELINE_PHASE}; matcher-level and realtime tests cover it"
    )


def skip_if_backend_unavailable(name: str) -> None:
    require_known_backend(name)
    if name == "libgit2":
        try:
            import pygit2  # noqa: F401
        except Exception:
            pytest.skip("pygit2 not available (libgit2 backend)")


@pytest.fixture(params=IGNORE_BACKENDS)
def backend(request: pytest.FixtureRequest) -> str:
    name: str = require_known_backend(request.param)
    skip_if_backend_unavailable(name)
    return name
