"""Shared ``backend`` fixture for ignore-engine tests.

Imported by tests/ignore/conftest.py and by tests/contracts/ so every
suite that parametrizes over gitignore backends uses the same list and the
same libgit2 skip rule.

``backend`` parametrizes over the gitignore backends. Phase 2 adds "rust"
to ``IGNORE_BACKENDS``; nothing else should change.
"""

from __future__ import annotations

import pytest

# Single source of truth for backend names used by the ``backend`` fixture.
# Phase 2: append "rust" here once the Rust matcher exists.
IGNORE_BACKENDS = ("python", "libgit2")


def require_known_backend(name: str) -> str:
    """Return ``name`` if it is a known backend; raise otherwise.

    Production ``build_repo_aware_ignore_engine`` only special-cases "libgit2"
    and silently builds the python engine for any other string, so tests must
    never pass an unchecked name through.
    """
    if name not in IGNORE_BACKENDS:
        raise ValueError(
            f"unknown ignore backend {name!r}; expected one of {IGNORE_BACKENDS}"
        )
    return name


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
