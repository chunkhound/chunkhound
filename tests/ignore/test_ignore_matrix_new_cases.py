"""Ignore-semantics cases that were missing from the parity suite.

Each case runs on every ``backend`` (see conftest.py). Expectations come from
``git check-ignore --no-index`` unless the mode's documented behavior differs
(docs: wiki "Rust Ignore-Matcher Migration — Design", Backend modes). Known
disagreements are strict xfails that name the concrete difference, so a fix
flips them to XPASS and forces the marker to be removed.

Setup and backend verification run unmarked. The xfail marker is applied
immediately before the one comparison it covers (``request.applymarker``), never
as a context manager that catches AssertionError. That keeps the expectation
visible under ``--runxfail``: a real mismatch is still reported as a failure.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.services.realtime_path_filter import RealtimePathFilter
from tests.ignore import _backends
from tests.ignore._batch_harness import batch_relpaths
from tests.ignore._git_oracle import (
    build_backend_engine,
    engine_ignored,
    git_ignored,
    run_git,
    write_file,
)


def _known_gap(request: pytest.FixtureRequest, reason: str) -> None:
    """Mark the rest of the test as a strict xfail on AssertionError.

    Call it right before the comparison that is the known gap. A match is a
    failure (XPASS strict), so the marker must be removed once the gap closes.
    """
    request.applymarker(
        pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)
    )


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    assert run_git(["init"], repo).returncode == 0
    return repo


def _assert_matches_git(repo: Path, rels: list[str], backend: str) -> None:
    assert engine_ignored(rels, repo, backend) == git_ignored(rels, repo)


# --- character classes, '?', negation, '**', anchoring -----------------------


def test_character_class_and_question_mark(tmp_path: Path, backend: str) -> None:
    repo = _init_repo(tmp_path)
    write_file(repo, ".gitignore", "[ab].log\n[!c]x\nq?.txt\n")
    rels = ["a.log", "b.log", "c.log", "ax", "cx", "q1.txt", "qq.txt", "q.txt"]
    for rel in rels:
        write_file(repo, rel)
    _assert_matches_git(repo, rels, backend)


def test_negation_and_doublestar(tmp_path: Path, backend: str) -> None:
    repo = _init_repo(tmp_path)
    write_file(
        repo, ".gitignore", "*.log\n!keep.log\nbuild/*\n!build/keep\na/**/z\n**/y/**\n"
    )
    rels = [
        "a.log",
        "keep.log",
        "build/x",
        "build/keep",
        "a/z",
        "a/b/z",
        "a/b/c/z",
        "q/y/x",
    ]
    for rel in rels:
        write_file(repo, rel)
    _assert_matches_git(repo, rels, backend)


def test_anchoring_root_vs_nested(tmp_path: Path, backend: str) -> None:
    repo = _init_repo(tmp_path)
    write_file(repo, ".gitignore", "/root.txt\nsub/x.txt\n")
    rels = ["root.txt", "d/root.txt", "sub/x.txt", "d/sub/x.txt"]
    for rel in rels:
        write_file(repo, rel)
    _assert_matches_git(repo, rels, backend)


# --- .git/info/exclude and .chignore -----------------------------------------


def test_info_exclude_is_honored(tmp_path: Path, backend: str) -> None:
    repo = _init_repo(tmp_path)
    (repo / ".git" / "info" / "exclude").write_text("sec/\n", encoding="utf-8")
    write_file(repo, "sec/a.key")
    write_file(repo, "pub/a.key")
    rels = ["sec/a.key", "pub/a.key"]
    assert git_ignored(rels, repo) == {"sec/a.key": True, "pub/a.key": False}
    if backend in ("python", "rust"):
        # Current code: python engine reads only .gitignore files
        # (ignore_engine.py:_read_transformed_gitignore_patterns), so
        # .git/info/exclude is NOT applied and sec/a.key is not ignored.
        assert engine_ignored(rels, repo, backend) == {
            "sec/a.key": False,
            "pub/a.key": False,
        }
    else:
        # libgit2 asks pygit2 repo ignore rules, which read info/exclude.
        _assert_matches_git(repo, rels, backend)


def test_chignore_file_is_not_applied(tmp_path: Path, backend: str) -> None:
    """Code today: neither backend applies .chignore.

    Follows the code. ignore_engine.py build_ignore_engine has no chignore
    source ("chignore" source is no longer supported), so a.tmp is admitted.
    """
    repo = _init_repo(tmp_path)
    write_file(repo, ".chignore", "*.tmp\n")
    write_file(repo, "a.tmp")
    eng = build_backend_engine(repo, backend)
    assert eng.matches(repo / "a.tmp", is_dir=False) is None


def test_chignore_wiki_claim_python_honors_it(
    tmp_path: Path, request: pytest.FixtureRequest, clean_environment: None
) -> None:
    """Doc-vs-code gap, recorded as an xfail (not decided here).

    The wiki says python mode honors .chignore. The code does not: the
    'chignore' source was removed (ignore_engine.py build_ignore_engine, the
    "chignore source is no longer supported" comment). The xfail asserts the
    wiki claim so that it flips to XPASS if the code is changed to match.

    Built through the production realtime path: RealtimePathFilterSettings
    .from_config resolves the default ignore sources. Restoring a 'chignore'
    source there flips this test to XPASS.
    """
    repo = _init_repo(tmp_path)
    write_file(repo, ".chignore", "*.tmp\n")
    write_file(repo, "a.tmp")
    cfg = Config(
        target_dir=repo,
        database={"path": str(tmp_path / "d.duckdb"), "provider": "duckdb"},
        indexing={"include": ["**/*"], "gitignore_backend": "python"},
    )
    admitted = RealtimePathFilter(config=cfg, root_path=repo).should_index(
        repo / "a.tmp"
    )
    _known_gap(
        request,
        "doc-vs-code gap: wiki says python mode honors .chignore, but the "
        "'chignore' source was removed (ignore_engine.py build_ignore_engine); "
        "a.tmp is admitted",
    )
    assert admitted is False


# --- tracked-but-ignored ------------------------------------------------------


def test_tracked_but_ignored_file_counts_as_ignored(
    tmp_path: Path, backend: str
) -> None:
    """A file in the git index that .gitignore matches is treated as ignored.

    Documented for libgit2 (index is not consulted). Git itself with --no-index
    agrees; plain `git check-ignore` (with index) would say not ignored.
    """
    repo = _init_repo(tmp_path)
    write_file(repo, ".gitignore", "*.log\n")
    write_file(repo, "t.log")
    write_file(repo, "u.log")
    assert run_git(["add", "-f", "t.log"], repo).returncode == 0
    rels = ["t.log", "u.log"]
    assert git_ignored(rels, repo) == {"t.log": True, "u.log": True}
    _assert_matches_git(repo, rels, backend)


@pytest.mark.asyncio
async def test_tracked_but_ignored_batch_discovery_drops_it(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    backend: str,
    clean_environment: None,
) -> None:
    """Batch-level gap: git_only discovery keeps a tracked file that .gitignore matches.

    The same file is ignored by the realtime path, so batch and realtime
    disagree. Setup is unmarked; only the batch assertion is the known gap.
    """
    repo = _init_repo(tmp_path)
    write_file(repo, ".gitignore", "pkg/tracked.py\n")
    write_file(repo, "pkg/tracked.py")
    assert run_git(["add", "-f", "pkg/tracked.py"], repo).returncode == 0
    rels = await _batch_files(tmp_path, repo, backend)
    _known_gap(
        request,
        "batch-vs-realtime gap: indexing_coordinator._discover_files_via_git "
        "returns a tracked file that .gitignore matches (git ls-files --cached); "
        "realtime and git --no-index treat it as ignored",
    )
    assert "pkg/tracked.py" not in rels


# --- Windows-style separators -------------------------------------------------


@pytest.mark.skipif(
    os.name != "nt",
    reason="Backslash separators only exist as path separators on Windows",
)
def test_windows_separators_match_on_backend(tmp_path: Path, backend: str) -> None:
    repo = _init_repo(tmp_path)
    write_file(repo, ".gitignore", "build/\n")
    write_file(repo, "build/x.txt")
    eng = build_backend_engine(repo, backend)
    win_style = str(repo / "build" / "x.txt").replace("/", "\\")
    assert eng.matches(Path(win_style), is_dir=False) is not None


# --- submodule -----------------------------------------------------------------


def _make_submodule_repo(tmp_path: Path) -> Path:
    lib = tmp_path / "lib"
    lib.mkdir()
    assert run_git(["init"], lib).returncode == 0
    write_file(lib, "s.py")
    add = run_git(["add", "."], lib)
    assert add.returncode == 0, f"git add (lib) failed: {add.stderr}"
    commit = run_git(
        [
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-qm",
            "i",
        ],
        lib,
    )
    assert commit.returncode == 0, f"git commit (lib) failed: {commit.stderr}"

    top = tmp_path / "top"
    top.mkdir()
    assert run_git(["init"], top).returncode == 0
    write_file(top, ".gitignore", "*.txt\n")
    sub = run_git(
        [
            "-c",
            "protocol.file.allow=always",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "submodule",
            "add",
            "-q",
            str(lib),
            "vendor/lib",
        ],
        top,
    )
    assert sub.returncode == 0, f"git submodule add failed: {sub.stderr}"
    return top


def test_submodule_contents_follow_nested_repo_boundary(
    tmp_path: Path, backend: str
) -> None:
    """Code today: a submodule's files are not ignored by the parent's rules.

    The parent has '*.txt' and vendor/lib/s.txt matches it. Python and libgit2
    treat vendor/lib as its own repo root (_detect_repo_roots), so the
    parent's rule does not reach inside it and s.txt is admitted on both.
    """
    top = _make_submodule_repo(tmp_path)
    write_file(top, "vendor/lib/s.txt")
    assert engine_ignored(["vendor/lib/s.txt"], top, backend) == {
        "vendor/lib/s.txt": False
    }


def test_submodule_contents_match_nested_repo_git(tmp_path: Path, backend: str) -> None:
    """Oracle is git run inside the submodule, which owns vendor/lib/s.txt.

    The parent's '*.txt' does not reach inside the nested repo: parent-level
    ``git check-ignore --no-index`` would report it, but that bypasses the
    submodule boundary, so the nested repo is the valid oracle.
    """
    top = _make_submodule_repo(tmp_path)
    write_file(top, "vendor/lib/s.txt")
    expected = git_ignored(["s.txt"], top / "vendor" / "lib")
    assert engine_ignored(["vendor/lib/s.txt"], top, backend) == {
        "vendor/lib/s.txt": expected["s.txt"]
    }


def test_submodule_directory_is_not_ignored_by_parent(
    tmp_path: Path, request: pytest.FixtureRequest, backend: str
) -> None:
    top = _make_submodule_repo(tmp_path)
    eng = build_backend_engine(top, backend)
    got = {"vendor/lib": eng.matches(top / "vendor/lib", is_dir=True) is not None}
    expected = git_ignored(["vendor/lib"], top)
    if backend == "libgit2":
        _known_gap(
            request,
            "libgit2 reports the submodule directory vendor/lib as ignored; "
            "git and python do not",
        )
    assert got == expected


# --- user exclude patterns through batch discovery ----------------------------


async def _batch_files(
    tmp_path: Path, repo: Path, backend: str, exclude: tuple[str, ...] = ()
) -> list[str]:
    """Batch-discover ``**/*.py`` under ``repo`` via the normal discovery path.

    Config excludes reach discovery through ``Config.indexing.exclude``. This
    is the same path ``process_directory`` uses, not a direct ``exclude_patterns``
    argument. Returns the sorted repo-relative posix paths.
    """
    write_file(repo, "pkg/vendored/v.py")
    write_file(repo, "pkg/own.py")
    return await batch_relpaths(
        repo,
        tmp_path,
        backend,
        include=("**/*.py",),
        exclude=exclude,
        patterns=("**/*.py",),
        exclude_patterns=None,
    )


@pytest.mark.asyncio
async def test_user_exclude_subtree_pattern_walk_uses_requested_backend(
    tmp_path: Path, backend: str, clean_environment: None
) -> None:
    """Plain-directory walk applies the user exclude and builds the asked backend."""
    _backends.skip_unless_production_backend(
        backend, "test_user_exclude_subtree_pattern_walk_uses_requested_backend"
    )
    repo = tmp_path / "plain"
    repo.mkdir()
    rels = await _batch_files(tmp_path, repo, backend, exclude=("**/vendored/**",))
    assert rels == ["pkg/own.py"]


@pytest.mark.asyncio
async def test_parallel_walk_uses_requested_backend(tmp_path: Path) -> None:
    """Parallel discovery builds the configured backend inside its workers.

    A non-repo root ``.gitignore`` is applied by python mode (the root-only
    overlay) and ignored by libgit2 mode, so the two native backends MUST
    disagree on ``secret/a.py`` here. Before Phase 5 the parallel worker args
    carried no ``backend``, so every worker silently built the Python engine and
    both native backends returned the same list -- a builder path no other test
    observes, because the workers run in a separate process.

    Enough top-level dirs are created to clear ``min_dirs_for_parallel`` (4), so
    this actually exercises the parallel path rather than the sequential walk.
    """
    out: dict[str, list[str]] = {}
    for name in ("rust", "rust-libgit2"):
        root = tmp_path / name
        root.mkdir()
        write_file(root, ".gitignore", "secret/\n")
        write_file(root, "secret/a.py")
        write_file(root, "pub/b.py")
        for i in range(6):
            write_file(root, f"d{i}/f.py")
        out[name] = await batch_relpaths(
            root,
            tmp_path,
            name,
            include=("**/*.py",),
            parallel_discovery=True,
        )

    assert "secret/a.py" not in out["rust"], (
        "python-mode parallel walk must apply the non-repo root-only overlay; "
        "if it does not, the worker fell back to the wrong backend"
    )
    assert "secret/a.py" in out["rust-libgit2"], (
        "libgit2-mode parallel walk must not apply the root-only overlay"
    )


@pytest.mark.asyncio
async def test_parallel_and_serial_discovery_agree(
    tmp_path: Path, backend: str
) -> None:
    """Parallel discovery makes the same decisions as the serial walk.

    Phase 5 hands the parallel workers the configured backend and the non-repo
    overlay flag. Before it, ``walk_subtree_worker`` hard-coded ``"python"`` and
    overlay ``False``, so on a non-repo root ``.gitignore`` the serial walk
    dropped ``secret/a.py`` and the parallel walk kept it -- a real
    parallel-vs-serial disagreement for the python-mode backends. This test is
    the guard for that behavior change: it fails on the pre-Phase-5 wiring for
    ``python`` and ``rust``.
    """
    root = tmp_path / backend
    root.mkdir()
    write_file(root, ".gitignore", "secret/\n")
    write_file(root, "secret/a.py")
    write_file(root, "pub/b.py")
    for i in range(6):
        write_file(root, f"d{i}/f.py")

    serial = await batch_relpaths(
        root, tmp_path, backend, include=("**/*.py",), parallel_discovery=False
    )
    parallel = await batch_relpaths(
        root, tmp_path, backend, include=("**/*.py",), parallel_discovery=True
    )

    assert parallel == serial, {
        "only_serial": sorted(set(serial) - set(parallel)),
        "only_parallel": sorted(set(parallel) - set(serial)),
    }
    if backend in ("python", "rust"):
        # Python mode applies the workspace-root-only overlay on both paths.
        assert "secret/a.py" not in serial


@pytest.mark.parametrize("backend", _backends.RUST_BACKENDS)
def test_repo_aware_engine_from_roots_builds_native_matcher(
    tmp_path: Path, backend: str
) -> None:
    """The parallel worker's factory returns the matcher, not the Python engine.

    ``build_repo_aware_ignore_engine_from_roots`` is what ``walk_subtree_worker``
    calls when it has precomputed repo roots. If it fell back to the Python
    engine, a parallel walk with a native backend would silently use the other
    implementation while its serial counterpart used the matcher.
    """
    from chunkhound.utils.ignore_engine import (
        build_repo_aware_ignore_engine_from_roots,
    )
    from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher

    repo = _init_repo(tmp_path)
    write_file(repo, ".gitignore", "*.log\n")
    write_file(repo, "a.log")
    write_file(repo, "keep.py")

    eng = build_repo_aware_ignore_engine_from_roots(
        root=repo,
        repo_roots=[repo],
        sources=["gitignore"],
        chignore_file=".chignore",
        config_exclude=[],
        backend=backend,
    )

    assert isinstance(eng, RustIgnoreMatcher), (
        f"from_roots returned {type(eng).__name__} for backend {backend!r}"
    )
    ignored = eng.matches(repo / "a.log", is_dir=False)
    assert ignored is not None and ignored.matched
    assert eng.matches(repo / "keep.py", is_dir=False) is None


@pytest.mark.asyncio
async def test_git_repo_batch_enumerates_with_git_ls_files(
    tmp_path: Path, backend: str, clean_environment: None
) -> None:
    """Inside a git repo, batch uses `git ls-files`; no ignore engine is built.

    So the gitignore backend cannot change batch output here. This is the
    reason batch results are backend-independent in git layouts.
    """
    repo = _init_repo(tmp_path)
    write_file(repo, "pkg/vendored/v.py")
    write_file(repo, "pkg/own.py")
    rels = await _batch_files(tmp_path, repo, backend)
    assert rels == ["pkg/own.py", "pkg/vendored/v.py"]


@pytest.mark.asyncio
async def test_git_repo_batch_honors_configured_user_exclude(
    tmp_path: Path, backend: str, clean_environment: None
) -> None:
    """Regression: git discovery applies Config.indexing.exclude '**/vendored/**'.

    The configured exclude is honored in a git repo, matching the plain-walk
    result. Observed: git_only already drops pkg/vendored/v.py.
    """
    repo = _init_repo(tmp_path)
    rels = await _batch_files(tmp_path, repo, backend, exclude=("**/vendored/**",))
    assert rels == ["pkg/own.py"]


@pytest.mark.asyncio
async def test_git_repo_batch_honors_runtime_exclude_patterns(
    tmp_path: Path, backend: str, clean_environment: None
) -> None:
    """The call-time ``exclude_patterns`` argument applies to git-listed files too.

    Regression: git-backed discovery filtered the ``git ls-files`` listing with
    the config-derived excludes only, so an exclude passed at call time and
    absent from config was honored by the plain walk but silently dropped inside
    a git repo. Both portions of the tree must apply the same list.
    """
    repo = _init_repo(tmp_path)
    write_file(repo, "pkg/vendored/v.py")
    write_file(repo, "pkg/own.py")
    rels = await batch_relpaths(
        repo,
        tmp_path,
        backend,
        include=("**/*.py",),
        patterns=("**/*.py",),
        exclude_patterns=("**/vendored/**",),
    )
    assert rels == ["pkg/own.py"]
