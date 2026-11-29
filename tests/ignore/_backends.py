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


# Single source of truth for backend names. Phase 2: add "rust" here.
BACKEND_SPECS: dict[str, BackendSpec] = {
    "python": BackendSpec("RepoAwareIgnoreEvaluator"),
    "libgit2": BackendSpec("RepoAwareLibgit2Evaluator", _verify_libgit2_repos_open),
}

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
    from chunkhound.utils import ignore_engine

    return getattr(
        ignore_engine, BACKEND_SPECS[require_known_backend(name)].evaluator_name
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
