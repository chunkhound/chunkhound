from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.services.realtime.events import SimpleEventHandler
from chunkhound.services.realtime_path_filter import RealtimePathFilter
from tests.ignore import _backends
from tests.ignore._git_isolation import git_config_home
from tests.ignore._git_oracle import git_ignored

# Shared ``backend`` fixture (python / libgit2), same as tests/ignore/conftest.py.
backend = _backends.backend


@pytest.fixture(autouse=True)
def _isolated_host_git_config(tmp_path: Path) -> Iterator[None]:
    """Every test here runs the git oracle or libgit2; hide host git config."""
    with git_config_home(tmp_path / "isolated-git-home"):
        yield


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
    )


def _git_init_and_commit(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init"],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "init")


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_realtime_nested_subrepo_boundary_respected(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    sub = root / "subrepo"

    # Parent repo ignoring folder name 'subrepo/'
    (root / ".gitignore").parent.mkdir(parents=True, exist_ok=True)
    (root / ".gitignore").write_text("subrepo/\n", encoding="utf-8")
    _git_init_and_commit(root)

    # Nested subrepo with a file
    (sub / "pkg").mkdir(parents=True, exist_ok=True)
    (sub / "pkg" / "mod.py").write_text("print('ok')\n", encoding="utf-8")
    _git_init_and_commit(sub)

    cfg = Config(
        **{
            "database": {"provider": "duckdb", "path": str(tmp_path / "db.duckdb")},
            "indexing": {
                "include": ["**/*.py"],
                "exclude": [],
                "exclude_sentinel": ".gitignore",
            },
            "target_dir": root,
        }
    )

    handler = SimpleEventHandler(event_queue=None, config=cfg, loop=None)
    path_filter = RealtimePathFilter(config=cfg, root_path=root)

    # Path inside nested repo should be included despite parent ignore of folder name
    p = sub / "pkg" / "mod.py"
    assert handler._should_index(p) is True
    assert path_filter.should_index(p) is True


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_realtime_nonrepo_workspace_gitignore_overlay(
    tmp_path: Path, request: pytest.FixtureRequest, backend: str
) -> None:
    ws = tmp_path / "ws"
    # Workspace-level .gitignore (not a repo) excludes datasets/
    (ws / ".gitignore").parent.mkdir(parents=True, exist_ok=True)
    (ws / ".gitignore").write_text("datasets/\n", encoding="utf-8")

    # Non-repo datasets file
    (ws / "datasets").mkdir(parents=True, exist_ok=True)
    nonrepo_file = ws / "datasets" / "data.json"
    nonrepo_file.write_text("{}\n", encoding="utf-8")

    # Repo subtree with a python file
    repo = ws / "repo"
    (repo / "src").mkdir(parents=True, exist_ok=True)
    tracked = repo / "src" / "a.py"
    tracked.write_text("print('ok')\n", encoding="utf-8")
    _git_init_and_commit(repo)

    # Build config with overlay flag on; engine currently reads env for this behavior
    cfg = Config(
        **{
            "database": {"provider": "duckdb", "path": str(tmp_path / "db.duckdb")},
            "indexing": {
                "include": ["**/*.py", "**/*.json"],
                "exclude": [],
                "exclude_sentinel": ".gitignore",
                "workspace_gitignore_nonrepo": True,
                "gitignore_backend": backend,
            },
            "target_dir": ws,
        }
    )

    handler = SimpleEventHandler(event_queue=None, config=cfg, loop=None)
    path_filter = RealtimePathFilter(config=cfg, root_path=ws)

    # Repo file is admitted on every backend.
    assert handler._should_index(tracked) is True
    assert path_filter.should_index(tracked) is True

    # Non-repo datasets file must be excluded. libgit2 does not apply the
    # workspace overlay here: its evaluator returns None when repo_roots is empty
    # and no overlay runs, so the file is admitted. The native libgit2 mode
    # (rust-libgit2) behaves the same way.
    if backend in ("libgit2", "rust-libgit2"):
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="libgit2 admits non-repo datasets/data.json: evaluator "
                "returns None with empty repo_roots and no workspace overlay runs",
            )
        )
    assert handler._should_index(nonrepo_file) is False
    assert path_filter.should_index(nonrepo_file) is False


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_realtime_path_filter_honors_libgit2_backend(tmp_path: Path) -> None:
    pytest.importorskip("pygit2")

    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init"],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )
    (repo / ".gitignore").write_text("foo/\n", encoding="utf-8")
    (repo / "foo").mkdir(parents=True, exist_ok=True)
    ignored_file = repo / "foo" / "x.py"
    ignored_file.write_text("print('ignored')\n", encoding="utf-8")
    (repo / "bar").mkdir(parents=True, exist_ok=True)
    included_file = repo / "bar" / "y.py"
    included_file.write_text("print('included')\n", encoding="utf-8")

    cfg = Config(
        **{
            "database": {"provider": "duckdb", "path": str(tmp_path / "db.duckdb")},
            "indexing": {
                "include": ["**/*.py"],
                "exclude": [],
                "exclude_sentinel": ".gitignore",
                "gitignore_backend": "libgit2",
            },
            "target_dir": repo,
        }
    )

    handler = SimpleEventHandler(event_queue=None, config=cfg, loop=None)
    path_filter = RealtimePathFilter(config=cfg, root_path=repo)

    oracle = git_ignored(["foo/x.py", "bar/y.py"], repo)
    assert oracle == {"foo/x.py": True, "bar/y.py": False}
    assert handler._should_index(ignored_file) is False
    assert path_filter.should_index(ignored_file) is False
    assert handler._should_index(included_file) is True
    assert path_filter.should_index(included_file) is True


def test_realtime_path_filter_logs_ignore_engine_failure_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir(parents=True, exist_ok=True)
    target_file = root / "src" / "mod.py"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text("print('ok')\n", encoding="utf-8")

    cfg = Config(
        **{
            "database": {"provider": "duckdb", "path": str(tmp_path / "db.duckdb")},
            "indexing": {
                "include": ["**/*.py"],
                "exclude": [],
                "exclude_sentinel": ".gitignore",
            },
            "target_dir": root,
        }
    )

    build_calls = {"count": 0}
    warning_messages: list[str] = []

    def _broken_ignore_engine(*args, **kwargs):
        del args, kwargs
        build_calls["count"] += 1
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "chunkhound.utils.ignore_engine.build_repo_aware_ignore_engine",
        _broken_ignore_engine,
    )
    monkeypatch.setattr(
        "chunkhound.services.realtime_path_filter.logger.warning",
        lambda message: warning_messages.append(message),
    )

    path_filter = RealtimePathFilter(config=cfg, root_path=root)

    assert path_filter.should_index(target_file) is False
    assert path_filter.should_index(target_file) is False
    assert build_calls["count"] == 1
    assert warning_messages == [
        "RealtimePathFilter failed to build repo-aware ignore engine "
        f"for {root}: boom; rejecting realtime events because ignore policy "
        "could not be evaluated"
    ]


def test_realtime_path_filter_logs_ignore_match_failure_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir(parents=True, exist_ok=True)
    target_file = root / "blocked" / "mod.py"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text("print('ok')\n", encoding="utf-8")

    cfg = Config(
        **{
            "database": {"provider": "duckdb", "path": str(tmp_path / "db.duckdb")},
            "indexing": {
                "include": ["allowed/**/*.py"],
                "exclude": [],
                "exclude_sentinel": ".gitignore",
            },
            "target_dir": root,
        }
    )

    class _BrokenEngine:
        def matches(self, file_path: Path, *, is_dir: bool) -> bool:
            del file_path, is_dir
            raise RuntimeError("match boom")

        def decides_subtree(self, directory: Path) -> bool:
            del directory
            return False

    warning_messages: list[str] = []
    monkeypatch.setattr(
        "chunkhound.services.realtime_path_filter.logger.warning",
        lambda message: warning_messages.append(message),
    )

    path_filter = RealtimePathFilter(config=cfg, root_path=root)
    path_filter._engine = _BrokenEngine()
    path_filter._engine_initialized = True

    assert path_filter.should_index(target_file) is False
    assert path_filter.should_index(target_file) is False
    assert warning_messages == [
        "RealtimePathFilter ignore-engine evaluation failed "
        f"for {root}: match boom; ignore-based exclusion could not be applied, "
        "rejecting affected realtime events"
    ]


def test_realtime_path_filter_logs_include_failure_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir(parents=True, exist_ok=True)
    target_file = root / "src" / "mod.py"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text("print('ok')\n", encoding="utf-8")

    cfg = Config(
        **{
            "database": {"provider": "duckdb", "path": str(tmp_path / "db.duckdb")},
            "indexing": {
                "include": ["**/*.py"],
                "exclude": [],
                "exclude_sentinel": ".gitignore",
            },
            "target_dir": root,
        }
    )

    warning_messages: list[str] = []

    def _broken_normalize(patterns: list[str]) -> list[str]:
        del patterns
        raise RuntimeError("include boom")

    monkeypatch.setattr(
        "chunkhound.utils.file_patterns.normalize_include_patterns",
        _broken_normalize,
    )
    monkeypatch.setattr(
        "chunkhound.services.realtime_path_filter.logger.warning",
        lambda message: warning_messages.append(message),
    )

    path_filter = RealtimePathFilter(config=cfg, root_path=root)
    path_filter._engine_initialized = True

    assert path_filter.should_index(target_file) is False
    assert path_filter.should_index(target_file) is False
    assert warning_messages == [
        "RealtimePathFilter include-pattern evaluation failed "
        f"for {root}: include boom; include filtering could not be applied, "
        "rejecting affected realtime events"
    ]
