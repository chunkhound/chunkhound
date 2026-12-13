"""Isolate Git configuration for ignore tests from the developer's machine.

Two readers need pinning:
- the git CLI (used as the oracle and by git ls-files), via GIT_CONFIG_GLOBAL
  and GIT_CONFIG_NOSYSTEM;
- pygit2/libgit2, which reads the global and system config once per process and
  caches it. Changing environment variables later has no effect, so the search
  path is set through pygit2.option and restored on exit.

Command-scope config (GIT_CONFIG_COUNT / GIT_CONFIG_KEY_* / GIT_CONFIG_VALUE_*,
GIT_CONFIG_PARAMETERS, and the legacy GIT_CONFIG) outranks GIT_CONFIG_GLOBAL,
so it is cleared for the duration and restored afterwards.

``isolated_git_config`` is the shared fixture. Tests that need a real
core.excludesFile (test_global_excludes_end_to_end.py) nest
``git_config_home`` with their own directory.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

_COMMAND_SCOPE_EXACT = frozenset(
    {"GIT_CONFIG", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT"}
)
_COMMAND_SCOPE_PREFIXES = ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")


def _command_scope_keys() -> list[str]:
    return [
        key
        for key in os.environ
        if key in _COMMAND_SCOPE_EXACT or key.startswith(_COMMAND_SCOPE_PREFIXES)
    ]


@contextlib.contextmanager
def git_config_home(home: Path) -> Iterator[None]:
    """Make ``home`` the only global Git config source; restore everything on exit.

    Global config is ``home/.gitconfig`` (CLI and libgit2) and XDG config is
    ``home/.config/git``. System config is disabled. The directory is created if
    missing and may be empty.
    """
    home.mkdir(parents=True, exist_ok=True)
    # HOME/USERPROFILE/XDG_CONFIG_HOME are redirected too: production falls back
    # to Path.home() and $XDG_CONFIG_HOME/git/ignore when git reports no
    # core.excludesFile (chunkhound/utils/git_safe.py get_global_excludes_file).
    env = {
        "GIT_CONFIG_GLOBAL": str(home / ".gitconfig"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
    }
    command_scope = _command_scope_keys()
    saved_env = {key: os.environ.get(key) for key in [*env, *command_scope]}

    pygit2: Any
    try:
        import pygit2
    except Exception:
        pygit2 = None

    levels: dict[int, str] = {}
    saved_paths: dict[int, str] = {}
    if pygit2 is not None:
        levels = {
            pygit2.GIT_CONFIG_LEVEL_GLOBAL: str(home),
            pygit2.GIT_CONFIG_LEVEL_XDG: str(home / ".config" / "git"),
            pygit2.GIT_CONFIG_LEVEL_SYSTEM: "",
            pygit2.GIT_CONFIG_LEVEL_PROGRAMDATA: "",
        }
        saved_paths = {
            level: pygit2.option(pygit2.GIT_OPT_GET_SEARCH_PATH, level)
            for level in levels
        }

    for key in command_scope:
        os.environ.pop(key, None)
    os.environ.update(env)
    try:
        if pygit2 is not None:
            for level, path in levels.items():
                pygit2.option(pygit2.GIT_OPT_SET_SEARCH_PATH, level, path)
        yield
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if pygit2 is not None:
            for level, path in saved_paths.items():
                pygit2.option(pygit2.GIT_OPT_SET_SEARCH_PATH, level, path)


@pytest.fixture
def isolated_git_config(tmp_path: Path) -> Iterator[None]:
    """Empty global Git config for the duration of one test."""
    with git_config_home(tmp_path / "isolated-git-home"):
        yield
