"""Batch discovery and realtime admission must agree on the same tree.

For each shared layout, every file is classified by:
- batch: IndexingCoordinator._discover_files (walk / git discovery path)
- realtime: RealtimePathFilter.should_index (per-event path)

Git layouts resolve to ``git_only`` and enumerate with ``git ls-files``
(indexing_coordinator.py, _discover_files_via_git), which does not build a
gitignore engine, so the backend cannot change their batch output. The non-repo
layout takes the walk path, which does read the backend; it is a strict xfail in
test_batch_is_backend_independent_per_layout. Therefore:
- batch is computed with the same backend as realtime, so each backend is
  compared against its own batch result (test_batch_and_realtime_agree_on_every_file);
- batch backend-independence is checked separately, per layout
  (test_batch_is_backend_independent_per_layout).

Layout-specific gaps are strict xfails that name the concrete disagreement;
they are the same gaps the ignore matrix records
(see tests/ignore/test_ignore_matrix_new_cases.py).
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.services.realtime_path_filter import RealtimePathFilter
from tests.ignore import _backends
from tests.ignore._batch_harness import batch_relpaths
from tests.ignore._git_isolation import isolated_git_config  # noqa: F401  (fixture)
from tests.ignore._git_oracle import assert_engine_backend, write_file
from tests.realtime.test_filter_consistency_realtime_cleanup import _build_config

pytestmark = [
    pytest.mark.skipif(shutil.which("git") is None, reason="git required"),
    # Discovery and gitignore settings must come from the test, not the developer's env.
    # isolated_git_config hides global/system git config from the git CLI and from
    # pygit2, which caches its config per process.
    pytest.mark.usefixtures("clean_environment", "isolated_git_config"),
]

# Shared ``backend`` fixture: parametrizes over IGNORE_BACKENDS and skips
# libgit2 when pygit2 is missing (tests/ignore/_backends.py).
backend = _backends.backend


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)


def _layout_nested_gitignore(root: Path) -> None:
    _git(root, "init")
    write_file(root, ".gitignore", "*.log\nbuild/\n")
    write_file(root, "src/.gitignore", "gen/\n!keep.log\n")
    write_file(root, "src/a.py")
    write_file(root, "src/gen/g.py")
    write_file(root, "src/keep.log")
    write_file(root, "src/b.log")
    write_file(root, "build/x.py")
    write_file(root, "lib/c.py")


def _layout_char_class(root: Path) -> None:
    _git(root, "init")
    write_file(root, ".gitignore", "[ab].py\n[!c]x.py\nq?.py\n")
    for name in ["a.py", "b.py", "c.py", "ax.py", "cx.py", "q1.py", "qq.py"]:
        write_file(root, name)


def _layout_gitignored_worktree(root: Path) -> None:
    # Same shape as the realtime consistency layout, built locally: .gitignore
    # excludes a dot-subtree that holds a file, and a sibling file must still
    # be admitted. The repo is created at ``root`` so discovery sees it as git.
    _git(root, "init")
    write_file(root, ".gitignore", ".gitignored/\n")
    write_file(
        root,
        ".gitignored/worktrees/feature/tracked.py",
        "def tracked():\n    return 1\n",
    )
    write_file(root, "src/included.py", "def included():\n    return 1\n")


def _layout_info_exclude(root: Path) -> None:
    _git(root, "init")
    (root / ".git" / "info" / "exclude").write_text("sec/\n", encoding="utf-8")
    write_file(root, "sec/a.py")
    write_file(root, "pub/a.py")


def _layout_chignore(root: Path) -> None:
    _git(root, "init")
    write_file(root, ".chignore", "*.gen.py\n")
    write_file(root, "a.py")
    write_file(root, "a.gen.py")


def _layout_nonrepo_gitignore(root: Path) -> None:
    # Plain directory, no .git: only the root .gitignore applies.
    write_file(root, ".gitignore", "secret/\n")
    write_file(root, "secret/a.py")
    write_file(root, "pub/a.py")


# (layout name, builder, gap). gap is None or (backends, reason, paths): the
# named backends disagree with batch on exactly ``paths``. Those paths are
# isolated into their own strict xfail; every other file is compared without any
# xfail. ``backends`` is the exact set, because a pygit2-only divergence does not
# carry to the native ``rust-libgit2`` twin (which matches git here).
LAYOUTS = [
    (
        "nested_gitignore",
        _layout_nested_gitignore,
        (
            frozenset({"libgit2"}),
            "libgit2 realtime drops src/keep.log (re-included by "
            "'!keep.log'); batch admits it",
            {"src/keep.log"},
        ),
    ),
    ("char_class", _layout_char_class, None),
    ("gitignored_worktree", _layout_gitignored_worktree, None),
    (
        "info_exclude",
        _layout_info_exclude,
        (
            frozenset({"python", "rust"}),
            "python-mode realtime admits sec/a.py (python mode does not read "
            ".git/info/exclude; ignore_engine.py), but batch excludes it "
            "(git ls-files --exclude-standard)",
            {"sec/a.py"},
        ),
    ),
    ("chignore", _layout_chignore, None),
    ("nonrepo_gitignore", _layout_nonrepo_gitignore, None),
]


def _is_git_internal(rel: str) -> bool:
    # Exclude only .git; ignored dot-subtrees such as .gitignored/ are compared.
    return ".git" in Path(rel).parts


NON_GIT_LAYOUTS = frozenset({"nonrepo_gitignore"})
NON_GIT_LAYOUT_BATCH_GAP = (
    "libgit2 batch admits secret/a.py in a non-repo dir (walk path; libgit2 "
    "evaluator returns None with empty repo_roots); python batch excludes it"
)


def _mode(backend: str) -> str:
    """Map a backend name to its ignore semantics mode.

    The native ``rust``/``rust-libgit2`` backends emulate the ``python``/``libgit2``
    modes, so a documented batch-vs-realtime gap keyed to a mode applies to both
    the production backend and its native twin.
    """
    return {"rust": "python", "rust-libgit2": "libgit2"}.get(backend, backend)


def _all_visible_files(root: Path) -> list[str]:
    return sorted(
        rel
        for rel in (
            p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
        )
        if not _is_git_internal(rel)
    )


def _scoped_config(root: Path, tmp_path: Path, backend: str) -> Config:
    # Same include scope on both sides so only ignore semantics can differ.
    config = _build_config(root, tmp_path / "db.duckdb")
    config.indexing.include = ["**/*"]
    config.indexing.index_unknown_files = True
    config.indexing.gitignore_backend = backend
    return config


async def _batch_rels(root: Path, tmp_path: Path, backend: str) -> set[str]:
    rels = await batch_relpaths(
        root,
        tmp_path,
        backend,
        config=_scoped_config(root, tmp_path, backend),
        patterns=["**/*"],
        exclude_patterns=[],
        parallel_discovery=None,
    )
    return {r for r in rels if not _is_git_internal(r)}


def _realtime_rels(root: Path, tmp_path: Path, backend: str) -> set[str]:
    config = _scoped_config(root, tmp_path, backend)
    realtime = RealtimePathFilter(config=config, root_path=root)
    admitted = {r for r in _all_visible_files(root) if realtime.should_index(root / r)}
    # The filter can degrade to Python (or to no engine) without failing; check
    # the engine it actually built, so backend coverage is not silently lost.
    assert_engine_backend(realtime._engine, backend)  # type: ignore[arg-type]
    return admitted


@pytest.mark.parametrize(
    "name,builder,gap",
    LAYOUTS,
    ids=[layout[0] for layout in LAYOUTS],
)
@pytest.mark.asyncio
async def test_batch_is_backend_independent_per_layout(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    name: str,
    builder: Callable[[Path], None],
    gap: tuple[str, str, set[str]] | None,
) -> None:
    """Batch output is the same for python and libgit2 in git repos.

    This is the code's current behavior (git ls-files path), not a git-vs-
    ChunkHound check. If batch ever starts reading the gitignore backend, this
    fails and the realtime comparison below must be revisited.
    """
    if name in NON_GIT_LAYOUTS:
        # Only the non-repo layout reads the libgit2 backend in batch; without
        # pygit2 it would silently run python and report a false XPASS.
        _backends.skip_if_backend_unavailable("libgit2")
    root_py = tmp_path / "py" / "repo"
    root_lg = tmp_path / "lg" / "repo"
    for root in (root_py, root_lg):
        root.mkdir(parents=True)
        builder(root)
    batch_py = await _batch_rels(root_py, tmp_path / "py", "python")
    batch_lg = await _batch_rels(root_lg, tmp_path / "lg", "libgit2")
    if name in NON_GIT_LAYOUTS:
        # No .git: batch falls back to the walk path, which does read the
        # gitignore backend, so batch itself differs by backend here.
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=NON_GIT_LAYOUT_BATCH_GAP,
            )
        )
    assert batch_py == batch_lg, {
        "only_python": sorted(batch_py - batch_lg),
        "only_libgit2": sorted(batch_lg - batch_py),
    }


@pytest.mark.parametrize(
    "name,builder,gap",
    LAYOUTS,
    ids=[layout[0] for layout in LAYOUTS],
)
@pytest.mark.asyncio
async def test_batch_and_realtime_agree_on_every_file(
    tmp_path: Path,
    backend: str,
    name: str,
    builder: Callable[[Path], None],
    gap: tuple[str, str, set[str]] | None,
) -> None:
    """Realtime (this backend) must admit exactly the files batch admits.

    Known-gap paths are excluded here so any other disagreement still fails.
    They are checked by test_known_batch_realtime_gap_paths.

    Batch uses the same backend, so each backend is checked against its own
    batch result.
    """
    _backends.skip_unless_production_backend(
        backend, "test_batch_and_realtime_agree_on_every_file"
    )
    root = tmp_path / "repo"
    root.mkdir()
    builder(root)
    known = gap[2] if gap is not None and backend in gap[0] else set()

    batch_rels = await _batch_rels(root, tmp_path, backend) - known
    rt_rels = _realtime_rels(root, tmp_path, backend) - known
    assert batch_rels == rt_rels, {
        "only_batch": sorted(batch_rels - rt_rels),
        "only_realtime": sorted(rt_rels - batch_rels),
    }


@pytest.mark.parametrize(
    "name,builder,gap",
    [layout for layout in LAYOUTS if layout[2] is not None],
    ids=[layout[0] for layout in LAYOUTS if layout[2] is not None],
)
@pytest.mark.asyncio
async def test_known_batch_realtime_gap_paths(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    backend: str,
    name: str,
    builder: Callable[[Path], None],
    gap: tuple[str, str, set[str]],
) -> None:
    """Only the documented disagreeing paths are strict xfail.

    Setup, backend-independent batch, and every non-gap path are unmarked normal
    assertions. The xfail marker is applied only immediately before the gap-path
    comparison, so setup errors and unexpected disagreements still fail.
    """
    gap_backends, reason, known = gap
    if backend not in gap_backends:
        pytest.skip(f"known gap is {sorted(gap_backends)}-only")
    root = tmp_path / "repo"
    root.mkdir()
    builder(root)
    assert known <= set(_all_visible_files(root)), "gap paths missing from layout"

    batch_rels = await _batch_rels(root, tmp_path, backend)
    rt_rels = _realtime_rels(root, tmp_path, backend)
    assert (batch_rels - known) == (rt_rels - known)

    request.applymarker(
        pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)
    )
    assert {p: p in batch_rels for p in known} == {p: p in rt_rels for p in known}


@pytest.mark.asyncio
async def test_info_exclude_per_side_behavior(tmp_path: Path, backend: str) -> None:
    """Records what each side does today for .git/info/exclude 'sec/'.

    Batch in a git repo goes through git ls-files --exclude-standard (git_only),
    so it drops sec/a.py for every backend. Realtime drops sec/a.py in libgit2
    mode (``libgit2`` and its native twin ``rust-libgit2``) because those read
    info/exclude, and admits it in python mode (``python`` and ``rust``), which
    never reads info/exclude.
    """
    _backends.skip_unless_production_backend(
        backend, "test_info_exclude_per_side_behavior"
    )
    root = tmp_path / "repo"
    root.mkdir()
    _layout_info_exclude(root)
    batch_rels = await _batch_rels(root, tmp_path, backend)
    assert batch_rels == {"pub/a.py"}
    expect_rt_sec = _mode(backend) == "python"
    config = _scoped_config(root, tmp_path, backend)
    realtime = RealtimePathFilter(config=config, root_path=root)
    assert realtime.should_index(root / "sec" / "a.py") is expect_rt_sec
    assert realtime.should_index(root / "pub" / "a.py") is True
