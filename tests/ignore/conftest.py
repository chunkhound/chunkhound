"""Ignore-engine test prerequisites.

This conftest is scoped to the tests/ignore/ package to enforce that
the development environment has a working Git executable available.
We do NOT skip these tests silently: if git is missing, fail fast.

The ``backend`` fixture lives in ``tests/ignore/_backends.py`` so that
tests/contracts/ can reuse the same parametrization and libgit2 skip rule.
"""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.ignore._backends import backend  # noqa: F401  (re-exported fixture)
from tests.ignore._git_isolation import git_config_home


@pytest.fixture(scope="session", autouse=True)
def _require_git_available() -> None:
    git = shutil.which("git")
    assert git is not None, (
        "git is required for ignore-engine tests; please install git"
    )


@pytest.fixture(autouse=True)
def _no_host_git_config(tmp_path: Path) -> Iterator[None]:
    """Every ignore test sees no global or system Git config.

    Tests that need a real core.excludesFile set one up explicitly
    (test_global_excludes_end_to_end.py), which nests inside this one.
    """
    with git_config_home(tmp_path / "isolated-git-home"):
        yield
