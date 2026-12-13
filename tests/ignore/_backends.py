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


# Single source of truth for backend names. After the Phase 6 cutover both
# names build the one native matcher: the name selects the matcher's *mode*
# (python-mode or libgit2-mode rules), not an implementation. ``libgit2`` no
# longer needs pygit2 -- the matcher reimplements libgit2's rule set in Rust.
BACKEND_SPECS: dict[str, BackendSpec] = {
    "python": BackendSpec("RustIgnoreMatcher"),
    "libgit2": BackendSpec("RustIgnoreMatcher"),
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
    require_known_backend(name)
    from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher

    return RustIgnoreMatcher


def skip_if_backend_unavailable(name: str) -> None:
    """No backend has an external runtime dependency after the Phase 6 cutover.

    ``libgit2`` used to skip without pygit2; the native matcher reimplements the
    libgit2 rule set in Rust, so the backend is always available.
    """
    require_known_backend(name)


@pytest.fixture(params=IGNORE_BACKENDS)
def backend(request: pytest.FixtureRequest) -> str:
    name: str = require_known_backend(request.param)
    skip_if_backend_unavailable(name)
    return name
