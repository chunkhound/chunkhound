"""Phase 4: the realtime path runs on the shared Rust ignore matcher.

The Rust ignore-matcher migration (wiki "Rust Ignore-Matcher Migration —
Design") replaces the ~840-line Python ``ignore_engine.py`` with one native
matcher. Phase 4 wires that matcher into the realtime path: when the configured
``gitignore_backend`` names a native backend, ``RealtimePathFilter`` builds the
native ``IgnoreMatcher`` (through ``build_repo_aware_ignore_engine``) instead of
the Python engine, guarded by the realtime parity tests.

The production names ``python`` / ``libgit2`` still build the Python engine in
this phase, so merging it alone changes nothing for users; the native names
``rust`` / ``rust-libgit2`` select the matcher's python / libgit2 mode. Phases
5-6 rebuild batch discovery on the matcher and delete the Python engine.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from chunkhound.services.realtime_path_filter import (
    RealtimePathFilter,
    RealtimePathFilterSettings,
)
from chunkhound.utils.ignore_engine import (
    RepoAwareIgnoreEvaluator,
    build_repo_aware_ignore_engine,
)
from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher
from tests.ignore._backends import RUST_BACKENDS
from tests.ignore._git_isolation import git_config_home
from tests.ignore._git_oracle import git_ignored, run_git, write_file

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git required")

_NATIVE_MODES = {"rust": "python", "rust-libgit2": "libgit2"}


@pytest.fixture(autouse=True)
def _isolated_host_git_config(tmp_path: Path) -> Iterator[None]:
    """Hide the developer's global git config from the oracle and the matcher."""
    with git_config_home(tmp_path / "isolated-git-home"):
        yield


def _init_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    assert run_git(["init"], root).returncode == 0
    return root


def _settings(backend: str) -> RealtimePathFilterSettings:
    return RealtimePathFilterSettings(
        include_patterns=("**/*",),
        ignore_sources=("gitignore",),
        gitignore_backend=backend,
        index_unknown_files=True,
    )


def _filter(root: Path, backend: str) -> RealtimePathFilter:
    return RealtimePathFilter(config=None, root_path=root, settings=_settings(backend))


def test_factory_builds_native_matcher_for_native_backends(tmp_path: Path) -> None:
    """``build_repo_aware_ignore_engine`` dispatches native names to the matcher."""
    root = _init_repo(tmp_path / "repo")
    write_file(root, ".gitignore", "*.log\n")

    for backend, mode in _NATIVE_MODES.items():
        eng = build_repo_aware_ignore_engine(
            root, sources=["gitignore"], backend=backend
        )
        assert type(eng) is RustIgnoreMatcher, backend
        assert eng.backend == mode, backend

    # The production names still build the Python engine in this phase.
    assert (
        type(
            build_repo_aware_ignore_engine(
                root, sources=["gitignore"], backend="python"
            )
        )
        is RepoAwareIgnoreEvaluator
    )


@pytest.mark.parametrize("backend", RUST_BACKENDS)
def test_realtime_filter_builds_and_uses_the_native_matcher(
    tmp_path: Path, backend: str
) -> None:
    """The realtime filter's ignore engine is the native matcher, not Python."""
    root = _init_repo(tmp_path / "repo")
    write_file(root, ".gitignore", "build/\n")

    path_filter = _filter(root, backend)
    assert path_filter.should_index(root / "keep.py") is True

    assert type(path_filter._engine) is RustIgnoreMatcher
    assert path_filter._engine.backend == _NATIVE_MODES[backend]  # type: ignore[union-attr]


@pytest.mark.parametrize("backend", RUST_BACKENDS)
def test_realtime_matcher_admission_matches_git_and_python(
    tmp_path: Path, backend: str
) -> None:
    """On layouts the Python engine already handles, Rust agrees with it and git.

    A re-included file, a directory pattern and a nested ``.gitignore`` — the
    behavior the realtime parity tests guard. Rust (both modes) and Python must
    classify every path the same way, and both must match ``git check-ignore``.
    """
    root = _init_repo(tmp_path / "repo")
    write_file(root, ".gitignore", "*.log\n!keep.log\nbuild/\n")
    write_file(root, "src/.gitignore", "gen/\n")
    rels = [
        "a.log",
        "keep.log",
        "build/x.py",
        "src/keep.log",
        "src/gen/g.py",
        "src/a.py",
    ]
    for rel in rels:
        write_file(root, rel)

    oracle = git_ignored(rels, root)
    rust = _filter(root, backend)
    python = _filter(root, "python")

    mismatches: dict[str, tuple[bool, bool, bool]] = {}
    for rel in rels:
        admitted = rust.should_index(root / rel)
        py_admitted = python.should_index(root / rel)
        if admitted != (not oracle[rel]) or admitted != py_admitted:
            mismatches[rel] = (admitted, py_admitted, oracle[rel])
    assert mismatches == {}
