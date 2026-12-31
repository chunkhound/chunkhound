from __future__ import annotations

import asyncio
import contextlib
import shutil
import subprocess
import sys
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from watchdog.events import (
    DirCreatedEvent,
    DirDeletedEvent,
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
    FileMovedEvent,
)

import chunkhound.core.utils.path_utils as path_utils_module
from chunkhound.core.config.config import Config
from chunkhound.core.models import File
from chunkhound.core.types.common import Language
from chunkhound.database_factory import create_services
from chunkhound.providers.database.duckdb_provider import (
    DuckDBIndexedRootMismatchError,
    _indexed_root_sidecar_path,
    _normalize_indexed_root,
)
from chunkhound.providers.database.serial_executor import (
    DatabaseTemporarilyUnavailableError,
)
from chunkhound.services.indexing_coordinator import IndexingCoordinator
from chunkhound.services.realtime import events as events_module
from chunkhound.services.realtime import pipeline as pipeline_module
from chunkhound.services.realtime.adapters import WatchmanRealtimeAdapter
from chunkhound.services.realtime.events import SimpleEventHandler
from chunkhound.services.realtime.service import RealtimeIndexingService
from chunkhound.services.realtime_path_filter import (
    RealtimePathFilter,
    RealtimePathFilterSettings,
)
from chunkhound.utils.ignore_engine import build_repo_aware_ignore_engine_from_roots
from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher
from chunkhound.watchman import WatchmanSubscriptionScope


def _git_init(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init"],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )


def _build_gitignored_worktree_layout(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "repo"
    _git_init(root)
    (root / ".gitignore").write_text(".gitignored/\n", encoding="utf-8")

    ignored_file = root / ".gitignored" / "worktrees" / "feature" / "tracked.py"
    ignored_file.parent.mkdir(parents=True, exist_ok=True)
    ignored_file.write_text("def tracked():\n    return 1\n", encoding="utf-8")

    included_file = root / "src" / "included.py"
    included_file.parent.mkdir(parents=True, exist_ok=True)
    included_file.write_text("def included():\n    return 1\n", encoding="utf-8")

    return root, ignored_file, included_file


def _build_config(
    root: Path,
    db_path: Path,
    *,
    realtime_backend: str = "watchdog",
) -> Config:
    return Config(
        target_dir=root,
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={
            "include": ["**/*.py"],
            "exclude": [],
            "exclude_sentinel": ".gitignore",
            "realtime_backend": realtime_backend,
        },
    )


def _collecting_submit(submitted: list[tuple[str, Path]]):
    """A submit_callback recording admitted events (the handler's consumer)."""

    def submit(event_type: str, file_path: Path) -> tuple[bool, None]:
        submitted.append((event_type, file_path))
        return True, None

    return submit


def _counting_submit(service: RealtimeIndexingService, submitted: list) -> None:
    """Wrap a service's producer hand-off, recording every submitted event."""
    original = service.submit_producer_event

    def counting(event_type: str, file_path: Path) -> bool:
        submitted.append((event_type, file_path))
        return original(event_type, file_path)

    service.submit_producer_event = counting  # type: ignore[method-assign]


@contextlib.asynccontextmanager
async def _consuming(service: RealtimeIndexingService) -> AsyncIterator[None]:
    """Run the service's Rust consumer without a filesystem watcher."""
    service._realtime_loop = asyncio.get_running_loop()
    service.start_rust_consumer()
    try:
        yield
    finally:
        await service.stop()


def _seed_indexed_file(provider: object, root: Path, file_path: Path) -> None:
    provider.insert_file(
        File(
            path=file_path.relative_to(root).as_posix(),
            mtime=1.0,
            language=Language.PYTHON,
            size_bytes=1,
        )
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
@pytest.mark.asyncio
async def test_watchdog_event_filter_blocks_gitignored_worktree_file(
    tmp_path: Path,
) -> None:
    root, ignored_file, included_file = _build_gitignored_worktree_layout(tmp_path)
    config = _build_config(root, tmp_path / "watchdog.duckdb")
    submitted: list[tuple[str, Path]] = []
    filtered_events: list[tuple[str, Path]] = []

    handler = SimpleEventHandler(
        config=config,
        loop=asyncio.get_running_loop(),
        root_path=root,
        filtered_event_callback=lambda event_type, file_path: filtered_events.append(
            (event_type, file_path)
        ),
        submit_callback=_collecting_submit(submitted),
    )

    handler.on_any_event(
        SimpleNamespace(
            event_type="created",
            is_directory=False,
            src_path=str(ignored_file),
        )
    )
    handler.on_any_event(
        SimpleNamespace(
            event_type="created",
            is_directory=False,
            src_path=str(included_file),
        )
    )

    await asyncio.sleep(0)

    assert filtered_events == [("created", ignored_file.resolve())]
    assert submitted == [("created", included_file.resolve())]


@pytest.mark.asyncio
async def test_watchdog_delete_admits_previously_indexed_excluded_file(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    # The stale row uses an unsupported extension: custom includes now MERGE
    # with the defaults, so a .py file would match the built-in **/*.py
    # default and be considered indexable. .xyzunk stays outside the policy,
    # preserving the "previously indexed, currently excluded" cleanup story.
    deleted_file = root / "src" / "stale.xyzunk"
    db_path = tmp_path / "watchdog-delete.duckdb"
    config = Config(
        target_dir=root,
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={
            "include": ["**/*.keep"],
            "exclude": [],
            "realtime_backend": "watchdog",
        },
    )
    services = create_services(db_path, config)
    services.provider.connect()

    try:
        _seed_indexed_file(services.provider, root, deleted_file)
        service = RealtimeIndexingService(services, config)
        submitted: list[tuple[str, Path]] = []
        filtered_events: list[tuple[str, Path]] = []

        handler = SimpleEventHandler(
            config=config,
            loop=asyncio.get_running_loop(),
            root_path=root,
            filtered_event_callback=lambda event_type,
            file_path: filtered_events.append((event_type, file_path)),
            admission_callback=service._should_admit_realtime_event,
            submit_callback=_collecting_submit(submitted),
        )

        assert handler._path_filter.should_index(deleted_file) is False

        handler.on_any_event(
            SimpleNamespace(
                event_type="deleted",
                is_directory=False,
                src_path=str(deleted_file),
            )
        )

        await asyncio.sleep(0)

        assert filtered_events == []
        assert submitted == [("deleted", deleted_file.resolve())]
    finally:
        services.provider.disconnect()


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
@pytest.mark.asyncio
async def test_watchman_translation_filters_gitignored_worktree_file(
    tmp_path: Path,
) -> None:
    root, ignored_file, _ = _build_gitignored_worktree_layout(tmp_path)
    db_path = tmp_path / "watchman.duckdb"
    config = _build_config(root, db_path, realtime_backend="watchman")
    services = create_services(db_path, config)
    services.provider.connect()

    try:
        service = RealtimeIndexingService(services, config)
        submitted: list[tuple[str, Path]] = []
        _counting_submit(service, submitted)
        adapter = WatchmanRealtimeAdapter(service)
        adapter._path_filter = RealtimePathFilter(config=config, root_path=root)

        adapter._translate_subscription_pdu(
            {
                "subscription": "chunkhound-live-indexing",
                "clock": "c:0:1",
                "files": [
                    {
                        "name": ".gitignored/worktrees/feature/tracked.py",
                        "exists": True,
                        "new": True,
                        "type": "f",
                    }
                ],
            },
            WatchmanSubscriptionScope(
                requested_path=root,
                watch_root=root.resolve(),
                relative_root=None,
                scope_kind="primary",
            ),
        )

        stats = await service.get_health()
        assert submitted == []
        assert stats["pipeline"]["filtered_event_count"] == 1
        assert stats["pipeline"]["last_source_event_path"] == str(ignored_file)
        assert stats["pipeline"]["last_accepted_event_path"] is None
    finally:
        services.provider.disconnect()


@pytest.mark.asyncio
async def test_watchman_delete_admits_previously_indexed_excluded_file(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    # Same extension choice as the watchdog twin: under include-merge a .py
    # stale row would match the built-in defaults, so use an unsupported
    # extension to keep the row outside current policy.
    deleted_file = root / "src" / "stale.xyzunk"
    db_path = tmp_path / "watchman-delete.duckdb"
    config = Config(
        target_dir=root,
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={
            "include": ["**/*.keep"],
            "exclude": [],
            "realtime_backend": "watchman",
        },
    )
    services = create_services(db_path, config)
    services.provider.connect()

    try:
        _seed_indexed_file(services.provider, root, deleted_file)
        service = RealtimeIndexingService(services, config)
        submitted: list[tuple[str, Path]] = []
        _counting_submit(service, submitted)
        adapter = WatchmanRealtimeAdapter(service)
        adapter._path_filter = RealtimePathFilter(config=config, root_path=root)
        adapter._scope_path_filters = {str(root): adapter._path_filter}

        adapter._translate_subscription_pdu(
            {
                "subscription": "chunkhound-live-indexing",
                "clock": "c:0:11",
                "files": [
                    {
                        "name": "src/stale.xyzunk",
                        "exists": False,
                        "new": False,
                        "type": "f",
                    }
                ],
            },
            WatchmanSubscriptionScope(
                requested_path=root,
                watch_root=root.resolve(),
                relative_root=None,
                scope_kind="primary",
            ),
        )

        assert services.provider.get_file_by_path(str(deleted_file)) is not None
        assert service._filtered_event_count == 0
        assert [(t, Path(p).resolve()) for t, p in submitted] == [
            ("deleted", deleted_file.resolve())
        ]
    finally:
        services.provider.disconnect()


@pytest.mark.asyncio
async def test_watchman_new_directory_inside_excluded_path_is_not_queued(
    tmp_path: Path,
) -> None:
    """A directory created under node_modules/ never becomes dir_index work."""
    root = tmp_path / "repo"
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / "src" / "pkg").mkdir(parents=True)
    db_path = tmp_path / "watchman-dir.duckdb"
    config = Config(
        target_dir=root,
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={"include": ["**/*.py"], "realtime_backend": "watchman"},
    )
    services = create_services(db_path, config)
    services.provider.connect()

    try:
        service = RealtimeIndexingService(services, config)
        submitted: list[tuple[str, Path]] = []
        _counting_submit(service, submitted)
        adapter = WatchmanRealtimeAdapter(service)
        adapter._path_filter = RealtimePathFilter(config=config, root_path=root)

        adapter._translate_subscription_pdu(
            {
                "subscription": "chunkhound-live-indexing",
                "clock": "c:0:21",
                "files": [
                    {"name": name, "exists": True, "new": True, "type": "d"}
                    for name in ("node_modules/pkg", "src/pkg")
                ],
            },
            WatchmanSubscriptionScope(
                requested_path=root,
                watch_root=root.resolve(),
                relative_root=None,
                scope_kind="primary",
            ),
        )

        assert [(t, Path(p).resolve()) for t, p in submitted] == [
            ("dir_created", (root / "src" / "pkg").resolve())
        ]
        assert service._filtered_event_count == 1
    finally:
        services.provider.disconnect()


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.asyncio
async def test_dir_expansion_queues_only_included_children(
    tmp_path: Path, linked: bool
) -> None:
    root, ignored, included = _build_gitignored_worktree_layout(tmp_path)
    watched = root
    if linked:
        watched = tmp_path / "linked"
        _link_directory(watched, root)
    db = tmp_path / "dir-index.duckdb"
    config = _build_config(watched, db)
    service = RealtimeIndexingService(create_services(db, config), config)
    service.watch_path = watched
    # The Rust consumer indexes exactly what folder discovery returns.
    ignored_dir = watched / ignored.parent.relative_to(root)
    assert service._collect_supported_files(ignored_dir) == []
    assert service._collect_supported_files(watched / "src") == [
        watched / included.relative_to(root)
    ]


def _link_directory(link: Path, target: Path) -> None:
    """A directory link as package managers make them: a junction on Windows."""
    if sys.platform == "win32":
        # _winapi is private, but it is the standard library's only way to make
        # a junction, which (unlike a symlink) needs no admin rights or
        # Developer Mode.
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize("spelling", ["link", "case"])
@pytest.mark.asyncio
async def test_excluded_indexed_file_is_cleaned_when_the_root_is_spelled_differently(
    tmp_path: Path,
    spelling: str,
) -> None:
    """Watchman reports paths under the root as it was requested, not resolved.
    When that spelling goes through a link, or differs in case on Windows, a
    delete of an excluded file the index still holds is admitted and its row
    removed: the lookup resolves both the path and the base before comparing."""
    if spelling == "case" and sys.platform != "win32":
        pytest.skip("a case-variant spelling names the same path only on Windows")
    real_root = tmp_path / "real" / "repo"
    stale = real_root / "vendor" / "stale.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("S = 1\n", encoding="utf-8")
    if spelling == "link":
        root = tmp_path / "repo-link"
        _link_directory(root, real_root)
    else:
        root = Path(str(real_root).upper())
    db_path = tmp_path / "spelled-delete.duckdb"
    config = Config(
        target_dir=root,
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={
            "include": ["**/*.py"],
            "exclude": ["vendor/**"],
            "realtime_backend": "watchman",
        },
    )
    services = create_services(db_path, config)
    services.provider.connect()

    try:
        _seed_indexed_file(services.provider, real_root, stale)
        stale.unlink()
        service = RealtimeIndexingService(services, config)
        adapter = WatchmanRealtimeAdapter(service)
        adapter._path_filter = RealtimePathFilter(config=config, root_path=root)

        async with _consuming(service):
            adapter._translate_subscription_pdu(
                {
                    "subscription": "chunkhound-live-indexing",
                    "clock": "c:0:31",
                    "files": [
                        {"name": "vendor/stale.py", "exists": False, "type": "f"}
                    ],
                },
                WatchmanSubscriptionScope(
                    requested_path=root,
                    watch_root=real_root.resolve(),
                    relative_root=None,
                    scope_kind="primary",
                ),
            )
            assert await service.wait_for_file_removed(stale, timeout=15)
            assert services.provider.get_file_by_path(str(stale)) is None
    finally:
        services.provider.disconnect()


def _deleted_name(path: Path) -> Path:
    """What a file delete removes on every backend: links in the parent are
    followed, but the deleted name itself is kept."""
    return path.parent.resolve() / path.name


@pytest.mark.asyncio
async def test_delete_through_a_linked_directory_is_admitted_alike_by_both_backends(
    tmp_path: Path,
) -> None:
    """A delete is judged where the path sits on both backends, so a linked
    directory whose target is excluded does not decide it. Both then remove the
    same row. The row is added after the events are admitted, so only the
    policy, not the index lookup, can admit them."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "node_modules" / "pkg").mkdir(parents=True)
    _link_directory(root / "src" / "lib", root / "node_modules" / "pkg")
    deleted = root / "src" / "lib" / "gone.py"
    db_path = tmp_path / "linked-delete.duckdb"
    config = Config(
        target_dir=root,
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={"include": ["**/*.py"], "realtime_backend": "watchman"},
    )
    services = create_services(db_path, config)
    services.provider.connect()

    try:
        service = RealtimeIndexingService(services, config)
        submitted: list[tuple[str, Path]] = []
        handler = SimpleEventHandler(
            config=config,
            loop=asyncio.get_running_loop(),
            root_path=root,
            admission_callback=service._should_admit_realtime_event,
            submit_callback=_collecting_submit(submitted),
        )
        handler.dispatch(FileDeletedEvent(str(deleted)))
        await asyncio.sleep(0)

        submit = service.submit_producer_event
        _counting_submit(service, submitted)
        adapter = WatchmanRealtimeAdapter(service)
        adapter._path_filter = RealtimePathFilter(config=config, root_path=root)
        adapter._translate_subscription_pdu(
            {
                "subscription": "chunkhound-live-indexing",
                "clock": "c:0:41",
                "files": [{"name": "src/lib/gone.py", "exists": False, "type": "f"}],
            },
            WatchmanSubscriptionScope(
                requested_path=root,
                watch_root=root.resolve(),
                relative_root=None,
                scope_kind="primary",
            ),
        )

        assert [event_type for event_type, _ in submitted] == ["deleted"] * 2
        async with _consuming(service):
            for event_type, queued in submitted:
                service.reset_file_tracking(queued)
                _seed_indexed_file(
                    services.provider, root.resolve(), _deleted_name(deleted)
                )
                assert services.provider.get_file_by_path("node_modules/pkg/gone.py")
                assert submit(event_type, queued)
                assert await service.wait_for_file_removed(queued, timeout=15)
                assert not services.provider.get_file_by_path(
                    "node_modules/pkg/gone.py"
                )
    finally:
        services.provider.disconnect()


@pytest.mark.asyncio
async def test_linked_package_under_node_modules_is_never_indexed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`npm install` links a local `file:` dependency into node_modules/. Its files
    live outside the root, but the default node_modules exclude still applies to
    them: realtime neither queues the link's directory event nor, when it walks a
    new directory above the link, any file behind it."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    package = tmp_path / "outside" / "pkg"
    package.mkdir(parents=True)
    (package / "build.py").write_text("def build():\n    return 1\n", encoding="utf-8")
    scope = root / "node_modules" / "@scope"
    scope.mkdir(parents=True)
    _link_directory(scope / "pkg", package)

    db_path = tmp_path / "linked.duckdb"
    config = Config(
        target_dir=root,
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={"include": ["**/*.py"], "realtime_backend": "watchdog"},
    )

    submitted: list[tuple[str, Path]] = []
    handler = SimpleEventHandler(
        config=config,
        loop=asyncio.get_running_loop(),
        root_path=root,
        submit_callback=_collecting_submit(submitted),
    )
    handler.on_any_event(
        SimpleNamespace(
            event_type="created", is_directory=True, src_path=str(scope / "pkg")
        )
    )
    await asyncio.sleep(0)
    assert submitted == []

    services = create_services(db_path, config)
    services.provider.connect()
    try:
        service = RealtimeIndexingService(services, config)
        service.watch_path = root
        # The walk still descends the link, which is wasted work; this passes
        # because should_index rejects each file found behind it, so folder
        # discovery (what the Rust consumer expands) returns nothing.
        discovered = service._collect_supported_files(scope)
        assert list(discovered) == []
    finally:
        services.provider.disconnect()


def test_linked_package_is_excluded_when_the_root_is_spelled_through_a_link(
    tmp_path: Path,
) -> None:
    """Watchman reports paths under the root as it was requested. When that
    spelling goes through a link (`/var` is `/private/var` on macOS), a package
    linked into node_modules/ is still excluded where it sits."""
    real_root = tmp_path / "real" / "repo"
    scope = real_root / "node_modules" / "@scope"
    scope.mkdir(parents=True)
    package = tmp_path / "outside" / "pkg"
    package.mkdir(parents=True)
    (package / "build.py").write_text("def build():\n    return 1\n", encoding="utf-8")
    _link_directory(scope / "pkg", package)
    root = tmp_path / "repo-link"
    _link_directory(root, real_root)

    config = Config(
        target_dir=root,
        database={"path": str(tmp_path / "spelled.duckdb"), "provider": "duckdb"},
        indexing={"include": ["**/*.py"], "realtime_backend": "watchman"},
    )
    path_filter = RealtimePathFilter(config=config, root_path=root)

    linked = root / "node_modules" / "@scope" / "pkg"
    assert path_filter.excludes_directory(linked)
    assert not path_filter.should_index(linked / "build.py")


@pytest.mark.asyncio
async def test_handler_without_a_root_admits_events_under_a_linked_target_dir(
    tmp_path: Path,
) -> None:
    """Without a root_path, the handler falls back to target_dir as spelled."""
    real = tmp_path / "real"
    (real / "src").mkdir(parents=True)
    (real / "src" / "app.xyzunk").write_text("X = 1\n", encoding="utf-8")
    linked = tmp_path / "linked"
    _link_directory(linked, real)
    config = Config(
        target_dir=linked,
        database={"path": str(tmp_path / "unused.duckdb"), "provider": "duckdb"},
        indexing={"include": ["src/*.xyzunk"], "realtime_backend": "watchdog"},
    )
    # Config resolves target_dir when it validates; keep the link spelling.
    object.__setattr__(config, "target_dir", linked)
    submitted: list[tuple[str, Path]] = []
    handler = SimpleEventHandler(
        config=config,
        loop=asyncio.get_running_loop(),
        submit_callback=_collecting_submit(submitted),
    )
    handler.dispatch(FileCreatedEvent(str(linked / "src" / "app.xyzunk")))
    await asyncio.sleep(0)
    expected = (real / "src" / "app.xyzunk").resolve()
    assert submitted == [("created", expected)]


def test_linked_nested_repository_keeps_its_own_ignore_rules(tmp_path: Path) -> None:
    """A repository linked into the workspace (`linked/` to a checkout outside
    it) still holds the paths spelled through the link, so its own .gitignore
    applies to them."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    external = tmp_path / "external-repo"
    external.mkdir()
    (external / ".gitignore").write_text("*.secret.py\n", encoding="utf-8")
    (external / "private.secret.py").write_text("X = 1\n", encoding="utf-8")
    (external / "public.py").write_text("X = 1\n", encoding="utf-8")
    linked = workspace / "linked"
    _link_directory(linked, external)

    engine = build_repo_aware_ignore_engine_from_roots(
        workspace, [linked], ["gitignore"]
    )

    assert engine.matches(linked / "private.secret.py", is_dir=False) is not None
    assert engine.matches(linked / "public.py", is_dir=False) is None


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_file_link_to_an_ignored_file_is_not_indexed(tmp_path: Path) -> None:
    """A file link is judged by its target too: src/a.py -> vendor/x.py with
    vendor/ gitignored is not indexed, just as the startup scan never indexes
    a symlinked file."""
    root = tmp_path / "repo"
    _git_init(root)
    (root / ".gitignore").write_text("vendor/\n", encoding="utf-8")
    (root / "vendor").mkdir()
    (root / "vendor" / "x.py").write_text("X = 1\n", encoding="utf-8")
    (root / "src").mkdir()
    try:
        (root / "src" / "a.py").symlink_to(root / "vendor" / "x.py")
    except OSError:
        pytest.skip("this system does not allow creating a file symlink")
    path_filter = RealtimePathFilter(
        config=_build_config(root, tmp_path / "unused.duckdb"), root_path=root
    )

    assert path_filter.watchdog_path(root / "src" / "a.py", "created") is None


def test_filter_without_a_config_applies_only_language_filtering(
    tmp_path: Path,
) -> None:
    """Without a config there are no ignore rules, not even the default excludes.
    A file and the target of a link must still be in a supported language."""
    root = tmp_path / "repo"
    _git_init(root)
    (root / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (root / "node_modules").mkdir()
    for name in ("app.py", "ignored.py", "node_modules/module.py", "data.xyzunk"):
        (root / name).write_text("X = 1\n", encoding="utf-8")
    path_filter = RealtimePathFilter(config=None, root_path=root)

    assert path_filter.should_index(root / "app.py")
    assert path_filter.should_index(root / "ignored.py")
    assert path_filter.should_index(root / "node_modules" / "module.py")
    assert not path_filter.should_index(root / "data.xyzunk")

    try:
        (root / "alias.py").symlink_to(root / "data.xyzunk")
    except OSError:
        pytest.skip("this system does not allow creating a file symlink")
    assert path_filter.watchdog_path(root / "alias.py", "created") is None


def test_ignore_engine_error_on_a_new_directory_marks_the_filter_degraded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ignore-engine error while judging a new directory is not swallowed:
    the filter reports itself degraded, as it does for a file, so cleanup keeps
    rows it can no longer prove are excluded."""
    import chunkhound.utils.ignore_engine as ignore_engine_module

    class _FailingEngine:
        def matches(self, path: Path, is_dir: bool) -> None:
            raise RuntimeError("simulated ignore-engine evaluation failure")

    monkeypatch.setattr(
        ignore_engine_module,
        "build_repo_aware_ignore_engine",
        lambda *args, **kwargs: _FailingEngine(),
    )
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    path_filter = RealtimePathFilter(
        config=_build_config(root, tmp_path / "unused.duckdb"), root_path=root
    )

    assert not path_filter.excludes_directory(root / "src")
    assert path_filter.is_degraded


@pytest.mark.asyncio
async def test_native_target_failure_rejects_the_event_and_marks_the_filter_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A native error while resolving a target must not escape into the watcher
    thread. The event is rejected and the filter reports itself degraded, so a
    walk with it raises instead of returning a partial snapshot."""
    root, _, config = _linked_package_layout(tmp_path)
    app = root / "src" / "app.py"
    monkeypatch.setattr(RustIgnoreMatcher, "realtime_target", _filter_unavailable)

    submitted: list[tuple[str, Path]] = []
    handler = SimpleEventHandler(
        config=config,
        loop=asyncio.get_running_loop(),
        root_path=root,
        submit_callback=_collecting_submit(submitted),
    )
    handler.dispatch(FileModifiedEvent(str(app)))
    await asyncio.sleep(0)
    assert submitted == []

    for check in (
        lambda path_filter: path_filter.should_index(app),
        lambda path_filter: path_filter.watchdog_path(app, "modified"),
    ):
        path_filter = RealtimePathFilter(config=config, root_path=root)
        assert not check(path_filter)
        assert path_filter.is_degraded
        with pytest.raises(RuntimeError):
            path_filter.walk_files(root)


@pytest.mark.asyncio
async def test_admission_error_drops_only_that_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception in the handler would end watchdog's dispatch thread."""

    def unresolvable(_path: str) -> str:
        raise OSError("symlink loop")

    def admit(event_type: str, _path: Path, allowed: bool) -> bool:
        if event_type == "deleted":
            raise RuntimeError("database unavailable")
        return allowed

    root = tmp_path.resolve()
    lost: list[bool] = []
    submitted: list[tuple[str, Path]] = []
    handler = SimpleEventHandler(
        loop=asyncio.get_running_loop(),
        root_path=root,
        admission_callback=admit,
        submit_callback=_collecting_submit(submitted),
        events_lost_callback=lambda dropped=False: lost.append(dropped),
    )
    old, new = root / "old.py", root / "new.py"
    new.write_text("X = 1\n", encoding="utf-8")
    handler.dispatch(FileMovedEvent(str(old), str(new)))
    monkeypatch.setattr(events_module, "normalize_file_path", unresolvable)
    handler.dispatch(DirDeletedEvent(str(root / "gone")))
    await asyncio.sleep(0)
    assert submitted == [("created", new)]
    assert lost == [True, True]


@pytest.mark.asyncio
async def test_delete_whose_parents_are_gone_is_queued(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    submitted: list[tuple[str, Path]] = []
    handler = SimpleEventHandler(
        loop=asyncio.get_running_loop(),
        root_path=root,
        submit_callback=_collecting_submit(submitted),
    )
    deleted = root / "gone" / "deeper" / "app.py"
    handler.dispatch(FileDeletedEvent(str(deleted)))
    await asyncio.sleep(0)
    assert submitted == [("deleted", deleted)]


def _linked_package_layout(tmp_path: Path) -> tuple[Path, Path, Config]:
    """A root whose node_modules/@scope/pkg (excluded) and vendor/pkg (included)
    link to packages outside it."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("def app():\n    return 1\n", encoding="utf-8")
    package = tmp_path / "outside" / "pkg"
    package.mkdir(parents=True)
    (package / "build.py").write_text("def build():\n    return 1\n", encoding="utf-8")
    scope = root / "node_modules" / "@scope"
    scope.mkdir(parents=True)
    _link_directory(scope / "pkg", package)
    vendored = tmp_path / "outside" / "vendored"
    vendored.mkdir()
    (vendored / "lib.py").write_text("def lib():\n    return 1\n", encoding="utf-8")
    (root / "vendor").mkdir()
    _link_directory(root / "vendor" / "pkg", vendored)
    _link_directory(root / "node_modules" / "own", root / "src")
    config = Config(
        target_dir=root,
        database={"path": str(tmp_path / "linked.duckdb"), "provider": "duckdb"},
        indexing={"include": ["**/*.py"], "realtime_backend": "watchdog"},
    )
    return root, scope / "pkg", config


@pytest.mark.parametrize(
    "path",
    [
        "node_modules/@scope/pkg/build.py",
        "vendor/pkg/lib.py",
        "node_modules/own/app.py",
    ],
)
@pytest.mark.asyncio
async def test_file_event_behind_excluded_or_external_link_is_not_queued(
    tmp_path: Path, path: str
) -> None:
    """An excluded link is rejected by its name in the tree, even if its target
    is an included file. An included link cannot store an external target."""
    root, _linked_pkg, config = _linked_package_layout(tmp_path)
    submitted: list[tuple[str, Path]] = []
    handler = SimpleEventHandler(
        config=config,
        loop=asyncio.get_running_loop(),
        root_path=root,
        submit_callback=_collecting_submit(submitted),
    )

    handler.dispatch(FileCreatedEvent(str(root / path)))
    direct = root / "src" / "app.py"
    handler.dispatch(FileCreatedEvent(str(direct)))
    await asyncio.sleep(0)

    assert submitted == [("created", direct.resolve())]


@pytest.mark.parametrize("failing_call", ["__init__", "matches"])
@pytest.mark.asyncio
async def test_polling_keeps_indexed_rows_until_filter_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_call: str
) -> None:
    root, _, config = _linked_package_layout(tmp_path)
    config.indexing.realtime_backend = "polling"
    services = create_services(tmp_path / "linked.duckdb", config)
    services.provider.connect()
    failed = asyncio.Event()

    def status(health: dict) -> None:
        if health["last_error"]:
            failed.set()

    service = RealtimeIndexingService(services, config, status_callback=status)
    app = root / "src" / "app.py"
    try:
        await service.start(root)
        assert await service.wait_for_file_indexed(app)
        assert (await service.get_health())["polling"]["last_files_checked"] == 1
        with monkeypatch.context() as patch:
            patch.setattr(RustIgnoreMatcher, failing_call, _filter_unavailable)
            await asyncio.wait_for(failed.wait(), timeout=10)
            assert services.provider.get_file_by_path("src/app.py") is not None
        app.unlink()
        assert await service.wait_for_file_removed(app, timeout=15)
    finally:
        await service.stop()
        services.provider.disconnect()


def _filter_unavailable(*args, **kwargs):
    raise RuntimeError("filter unavailable")


@pytest.mark.asyncio
async def test_status_keeps_the_event_spelling_under_a_filesystem_root(
    tmp_path: Path,
) -> None:
    config = _build_config(tmp_path, tmp_path / "index.duckdb")
    services = create_services(tmp_path / "index.duckdb", config)
    service = RealtimeIndexingService(services, config)
    service.watch_path = Path(tmp_path.anchor)
    target = tmp_path / "target"
    (target / "sub").mkdir(parents=True)
    link = tmp_path / "link"
    _link_directory(link, target / "sub")

    # Windows removes ".." before following a link; POSIX follows the link first.
    parent = tmp_path if sys.platform == "win32" else target
    for reported, recorded in [
        (link / "app.py", link / "app.py"),
        (link / ".." / "app.py", (parent / "app.py").resolve()),
    ]:
        service._record_source_event("modified", reported)
        health = await service.get_health()
        assert health["pipeline"]["last_source_event_path"] == str(recorded)


@pytest.mark.asyncio
async def test_created_directory_link_is_not_expanded_at_its_target(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    real = root / "src"
    real.mkdir(parents=True)
    _link_directory(root / "alias", real)
    config = _build_config(root, tmp_path / "index.duckdb")
    submitted: list[tuple[str, Path]] = []
    handler = SimpleEventHandler(
        config=config,
        loop=asyncio.get_running_loop(),
        root_path=root,
        submit_callback=_collecting_submit(submitted),
    )
    handler.dispatch(DirCreatedEvent(str(root / "alias")))
    handler.dispatch(DirCreatedEvent(str(real)))
    await asyncio.sleep(0)

    assert submitted == [("dir_created", real.resolve())]


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX permissions")
@pytest.mark.asyncio
async def test_polling_keeps_indexed_rows_in_an_unreadable_subtree(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    locked = root / "private"
    locked.mkdir(parents=True)
    app = locked / "app.py"
    app.write_text("X = 1\n", encoding="utf-8")
    db = tmp_path / "partial.duckdb"
    config = _build_config(root, db, realtime_backend="polling")
    services = create_services(db, config)
    services.provider.connect()
    service = RealtimeIndexingService(services, config)
    try:
        await service.start(root)
        assert await service.wait_for_file_indexed(app)
        locked.chmod(0)
        try:
            list(locked.iterdir())
        except PermissionError:
            pass
        else:
            pytest.skip("directory is still readable")
        sibling = root / "new.py"
        sibling.write_text("X = 2\n", encoding="utf-8")
        assert await service.wait_for_file_indexed(sibling)
        assert services.provider.get_file_by_path("private/app.py") is not None
        health = await service.get_health()
        assert health["last_error"] is None
        assert str(locked) in health["last_warning"]
        locked.chmod(0o755)
        app.unlink()
        assert await service.wait_for_file_removed(app)
        health = await service.get_health()
        assert health["last_error"] is None
        assert health["last_warning"] is None
    finally:
        locked.chmod(0o755)
        await service.stop()
        services.provider.disconnect()


@pytest.mark.asyncio
async def test_unreadable_and_truncated_poll_warnings_do_not_hide_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each warning is shown while its cause lasts and is reported once."""
    locked = tmp_path / "private"
    passes = [(True, [locked]), (True, [locked]), (False, [locked]), (False, [])]
    seen: list[tuple[str | None, str | None]] = []
    done = asyncio.Event()

    def snapshot(*_args: object) -> pipeline_module.PollingSnapshot:
        truncated, unreadable = passes[min(polls, len(passes) - 1)]
        return pipeline_module.PollingSnapshot({}, 0, truncated, unreadable)

    async def next_poll(_delay: float) -> None:
        nonlocal polls
        polls += 1
        seen.append((service._last_warning, service._last_warning_at))
        if polls == len(passes):
            done.set()
            await asyncio.Event().wait()

    polls = 0
    db = tmp_path / "index.duckdb"
    config = _build_config(tmp_path, db)
    service = RealtimeIndexingService(create_services(db, config), config)
    monkeypatch.setattr(service, "_polling_snapshot", snapshot)
    # A one-time warning gives way to a condition that polling reports.
    service._set_warning("kernel inotify queue overflowed; resyncing")
    with monkeypatch.context() as patch:
        patch.setattr(pipeline_module.asyncio, "sleep", next_poll)
        monitor = asyncio.create_task(service._polling_monitor(tmp_path))
        await asyncio.wait_for(done.wait(), timeout=10)
        monitor.cancel()
        with pytest.raises(asyncio.CancelledError):
            await monitor

    both, repeated, unreadable_only, clean = seen
    assert both[0] and str(locked) in both[0] and "snapshot truncated" in both[0]
    assert "inotify" not in both[0]
    assert repeated == both
    assert unreadable_only[0] and str(locked) in unreadable_only[0]
    assert "snapshot truncated" not in unreadable_only[0]
    assert clean == (None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("restarted", [False, True])
async def test_truncated_polls_remove_deleted_files_and_requeue_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restarted: bool
) -> None:
    """A row goes away within a few polls of its file even if no walk reaches
    the file any more, or none did since a restart. A row whose file exists
    stays, even if polling would reject the file: the scan indexes tracked files
    that match .gitignore. When the walk is complete again, a file that is not
    indexed is queued, however old it is. An unchanged indexed file is not."""
    monkeypatch.setattr(pipeline_module, "_POLLING_FILE_LIMIT", 10)
    # Small enough that one round takes several polls.
    monkeypatch.setattr(pipeline_module, "_POLLING_RECHECK_LIMIT", 2)
    root = tmp_path / "repo"
    package = root / "package"
    package.mkdir(parents=True)
    kept, gone, ignored = (package / f"{n}.py" for n in ("kept", "gone", "ignored"))
    late = package / "late.py"
    for path in (kept, gone, ignored, late):
        path.write_text("X = 1\n", encoding="utf-8")
    ignore_file = root / ".gitignore"
    ignore_file.write_text("late.py\n", encoding="utf-8")
    db = tmp_path / "cut.duckdb"
    config = _build_config(root, db, realtime_backend="polling")
    services = create_services(db, config)
    services.provider.connect()
    service = RealtimeIndexingService(services, config)
    submitted: list[tuple[str, Path]] = []
    _counting_submit(service, submitted)

    async def has_row(path: Path) -> bool:
        async with asyncio.timeout(10):
            while True:
                try:
                    return services.provider.get_file_by_path(str(path)) is not None
                except DatabaseTemporarilyUnavailableError:
                    await asyncio.sleep(0.05)  # A Rust batch owns the database.

    async def polling() -> dict:
        return (await service.get_health())["polling"]

    async def wait_for_walk(*, truncated: bool) -> None:
        async with asyncio.timeout(10):
            while (await polling())["last_snapshot_truncated"] is not truncated:
                await asyncio.sleep(0.05)

    try:
        await service.start(root)
        for path in (kept, gone, ignored):
            assert await service.wait_for_file_indexed(path)

        # The walk lists the files of a directory before its subdirectories, so
        # these fill the limit and hide the package.
        fillers = [root / f"filler{number:02}.py" for number in range(12)]
        for path in fillers:
            path.write_text("X = 1\n", encoding="utf-8")
        await wait_for_walk(truncated=True)
        if restarted:
            await service.stop()
            service = RealtimeIndexingService(services, config)
            _counting_submit(service, submitted)
            await service.start(root)
            await wait_for_walk(truncated=True)
        submitted.clear()
        async with asyncio.timeout(10):
            while not (seen := [p for p in fillers if await has_row(p)]):
                await asyncio.sleep(0.05)

        # The walk returns seen[0], so this rule change removes its row.
        rules = f"late.py\nignored.py\n{seen[0].name}\n"
        ignore_file.write_text(rules, encoding="utf-8")
        gone.unlink()
        # Counts polls at the one-second resolution of last_snapshot_at.
        polls: set[str] = set()
        while await has_row(gone) or await has_row(seen[0]):
            polls.add((await polling())["last_snapshot_at"])
            assert len(polls) <= 8, "a deleted or excluded file kept its row"
            assert await has_row(ignored)
            await asyncio.sleep(0.05)
        assert (await polling())["last_snapshot_truncated"]

        for path in (ignore_file, *fillers):
            path.unlink()
        assert await service.wait_for_file_indexed(late)
        assert not (await polling())["last_snapshot_truncated"]
        assert kept not in [path for _, path in submitted]
        assert await has_row(kept)
    finally:
        await service.stop()
        services.provider.disconnect()


@pytest.mark.asyncio
async def test_truncated_polls_do_not_remember_every_renamed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Renaming a folder between polls makes every name new, but the tree does
    not grow, so what polling remembers must not grow either."""
    monkeypatch.setattr(pipeline_module, "_POLLING_FILE_LIMIT", 10)
    monkeypatch.setattr(pipeline_module, "_POLLING_RECHECK_LIMIT", 2)
    root = tmp_path / "repo"
    folder = root / "name0"
    folder.mkdir(parents=True)
    for number in range(12):
        (folder / f"f{number:02}.py").write_text("X = 1\n", encoding="utf-8")
    db = tmp_path / "turnover.duckdb"
    config = _build_config(root, db, realtime_backend="polling")
    services = create_services(db, config)
    services.provider.connect()
    service = RealtimeIndexingService(services, config)
    take_snapshot = service._polling_snapshot
    remembered: list[int] = []
    done = threading.Event()

    def rename_then_poll(watch_path: Path, memory: object):
        nonlocal folder
        held = [v for v in vars(memory).values() if isinstance(v, dict | list | set)]
        remembered.append(sum(map(len, held)))
        if len(remembered) == 8:
            done.set()
        folder = folder.rename(root / f"name{len(remembered)}")
        return take_snapshot(watch_path, memory)

    monkeypatch.setattr(service, "_polling_snapshot", rename_then_poll)
    try:
        await service.start(root)
        assert await asyncio.to_thread(done.wait, 15)
        assert (await service.get_health())["polling"]["last_snapshot_truncated"]
        assert max(remembered) <= 10, remembered
    finally:
        await service.stop()
        services.provider.disconnect()


@pytest.mark.asyncio
async def test_watchman_polling_fallback_keeps_linked_root_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chunkhound.watchman import PrivateWatchmanSidecar

    async def unavailable(self):
        raise RuntimeError("sidecar unavailable")

    real = tmp_path / "real"
    (real / "src").mkdir(parents=True)
    (real / "src" / "app.py").write_text("X = 1\n", encoding="utf-8")
    linked = tmp_path / "linked"
    _link_directory(linked, real)
    db = tmp_path / "fallback.duckdb"
    config = _build_config(linked, db)
    config.indexing = config.indexing.model_copy(update={"realtime_backend": None})
    monkeypatch.setattr(
        "chunkhound.services.realtime.service."
        "default_realtime_backend_for_current_install",
        lambda: "watchman",
    )
    monkeypatch.setattr(PrivateWatchmanSidecar, "start", unavailable)
    services = create_services(db, config)
    services.provider.connect()
    service = RealtimeIndexingService(services, config)
    try:
        await service.start(linked)
        app = linked / "src" / "app.py"
        assert await service.wait_for_file_indexed(app)
        health = await service.get_health()
        assert health["effective_backend"] == "polling"
        assert health["pipeline"]["last_accepted_event_path"] == str(app)
        row = services.provider.get_file_by_path(str(app))
        assert row["path"] == "src/app.py"
        assert services.provider.get_file_by_path(str(app.resolve())) == row
    finally:
        await service.stop()
        services.provider.disconnect()


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_polling_walk_reaches_admitted_file_in_repository_below_excluded_dir(
    tmp_path: Path,
) -> None:
    """A repository found below a directory the outer repository excludes
    keeps its own rules: polling reaches the file admission accepts there, as
    the startup scan does, and still skips the excluded sibling. Watched from
    the outer repository, the inner one is not found, so neither admits it."""
    workspace = tmp_path / "W"
    outer = workspace / "A"
    inner = outer / "cache" / "B"
    _git_init(outer)
    _git_init(inner)
    app = inner / "src" / "app.py"
    app.parent.mkdir(parents=True)
    app.write_text("def app():\n    return 1\n", encoding="utf-8")
    sibling = outer / "cache" / "junk" / "skip.py"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("X = 1\n", encoding="utf-8")

    def config_for(root: Path) -> Config:
        return Config(
            target_dir=root,
            database={"path": str(tmp_path / f"{root.name}.duckdb")},
            indexing={
                "include": ["**/*.py"],
                "exclude": ["/cache/**"],
                "realtime_backend": "watchdog",
            },
        )

    for root, admitted in ((workspace, [app]), (outer, [])):
        config = config_for(root)
        path_filter = RealtimePathFilter(config=config, root_path=root)
        assert path_filter.should_index(app) is bool(admitted)
        assert not path_filter.should_index(sibling)
        files, _, _, _ = path_filter.walk_files(root)
        assert files == admitted


def _git_ignores(root: Path, rel: str) -> bool:
    proc = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", rel],
        cwd=str(root),
        capture_output=True,
    )
    return proc.returncode == 0


# Each case: .gitignore files, then the .py/.md files to create. git decides
# which of them are ignored; the full scan, the polling walk and event
# admission must all agree with it.
_REINCLUDE_CASES = {
    # A contents pattern does not exclude the directory itself, so a later
    # negation re-includes a file inside it.
    "contents_then_negation": (
        {".gitignore": "foo/**\n!foo/bar.py\n"},
        ["foo/bar.py", "foo/other.py", "foo/sub/bar.py", "a.py"],
    ),
    # The same through a nested .gitignore; src/sub/ itself is ignored by "**",
    # so its keep.py stays ignored.
    "nested_everything_then_negation": (
        {"src/.gitignore": "**\n!keep.py\n"},
        ["src/keep.py", "src/drop.py", "src/sub/keep.py", "a.py"],
    ),
    # A directory pattern excludes the directory: git never re-includes a file
    # under an excluded directory.
    "directory_then_negation": (
        {".gitignore": "foo/\n!foo/bar.py\n"},
        ["foo/bar.py", "foo/x.py", "a.py"],
    ),
    # Git's whitelist idiom: everything at the top but src/.
    "whitelist": (
        {".gitignore": "/*\n!/src/\n!.gitignore\n"},
        ["src/a.py", "src/pkg/b.py", "other/c.py"],
    ),
    # Re-including a directory inside a contents pattern re-includes only the
    # directory: foo/** still matches every file in it.
    "directory_reinclude_inside_contents": (
        {".gitignore": "foo/**\n!foo/bar/\n"},
        ["foo/bar/x.py", "foo/y.py", "a.py"],
    ),
    "anchored_directory_reinclude_inside_contents": (
        {".gitignore": "/a/**\n!/a/b/\n"},
        ["a/b/x.py", "a/b/d/z.py", "a/c.py", "b.py"],
    ),
    "nested_directory_reinclude_inside_contents": (
        {".gitignore": "/s/**\n", "s/.gitignore": "!/keep/\n"},
        ["s/keep/a.py", "s/b.py", "a.py"],
    ),
    # A directory re-include does not re-include the files a file pattern
    # excludes in it.
    "directory_reinclude_of_file_pattern": (
        {".gitignore": "*.md\n!keep/\n"},
        ["keep/a.md", "keep/b.py", "c.md"],
    ),
    # The whitelist idiom for file types: ignore everything, then re-include
    # every directory and the .py files.
    "whitelist_directories_then_type": (
        {".gitignore": "*\n!*/\n!*.py\n"},
        ["a.py", "a.md", "d/b.py", "d/c.md", "d/e/f.md"],
    ),
    "whitelist_double_star_directories_then_type": (
        {".gitignore": "*\n!**/\n!*.py\n"},
        ["top.py", "t.md", "d/a.py", "d/c.md"],
    ),
    "whitelist_anchored_double_star_directories_then_type": (
        {".gitignore": "*\n!/**/\n!*.py\n"},
        ["top.py", "d/a.py", "d/c.md"],
    ),
}


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
@pytest.mark.parametrize("case", sorted(_REINCLUDE_CASES))
@pytest.mark.asyncio
async def test_scan_walk_and_admission_agree_with_git_on_reincluded_files(
    tmp_path: Path, case: str
) -> None:
    """A file a negation re-includes is indexed by the full scan, found by the
    polling walk and admitted as an event, exactly when git does not ignore it.
    A new directory holding such a file is expanded, not dropped."""
    ignore_files, files = _REINCLUDE_CASES[case]
    root = tmp_path / "repo"
    _git_init(root)
    for rel, text in {**ignore_files, **{p: "X = 1\n" for p in files}}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    expected = {rel for rel in files if not _git_ignores(root, rel)}

    db_path = tmp_path / "reinclude.duckdb"
    includes = ["**/*.py", "**/*.md"]
    config = Config(
        target_dir=root,
        database={"path": str(db_path), "provider": "duckdb"},
        indexing={
            "include": includes,
            "exclude": [],
            "exclude_sentinel": ".gitignore",
            "realtime_backend": "watchdog",
        },
    )
    services = create_services(db_path, config)
    services.provider.connect()
    try:
        coordinator = IndexingCoordinator(
            database_provider=services.provider, base_directory=root, config=config
        )
        discovered = await coordinator._discover_files(root, includes, [])
        assert {p.relative_to(root).as_posix() for p in discovered} == expected

        walked, _, _, _ = RealtimePathFilter(config=config, root_path=root).walk_files(
            root
        )
        assert {p.relative_to(root).as_posix() for p in walked} == expected

        submitted: list[tuple[str, Path]] = []
        handler = SimpleEventHandler(
            config=config,
            loop=asyncio.get_running_loop(),
            root_path=root,
            submit_callback=_collecting_submit(submitted),
        )
        for rel in files:
            handler.on_any_event(
                SimpleNamespace(
                    event_type="modified", is_directory=False, src_path=str(root / rel)
                )
            )
        expected_dirs = {Path(rel).parent.as_posix() for rel in expected} - {"."}
        for rel in expected_dirs:
            handler.on_any_event(
                SimpleNamespace(
                    event_type="created", is_directory=True, src_path=str(root / rel)
                )
            )
        await asyncio.sleep(0)
        admitted = set()
        expanded = set()
        for event_type, path in submitted:
            rel_path = path.relative_to(root.resolve()).as_posix()
            (expanded if event_type == "dir_created" else admitted).add(rel_path)
        assert admitted == expected
        assert expanded == expected_dirs
    finally:
        services.provider.disconnect()


def test_excluded_node_modules_does_not_consume_the_poll_budget(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("A = 1\n", encoding="utf-8")
    (root / ".gitignore").write_text("*.py\n!app.py\n", encoding="utf-8")
    deep = root / "node_modules" / "pkg" / "lib"
    deep.mkdir(parents=True)
    (deep / "app.py").write_text("B = 1\n", encoding="utf-8")
    config = Config(
        target_dir=root,
        database={"path": str(tmp_path / "nm.duckdb"), "provider": "duckdb"},
        indexing={"include": ["**/*.py"], "realtime_backend": "watchdog"},
    )
    path_filter = RealtimePathFilter(config=config, root_path=root.resolve())
    files, _, truncated, unreadable = path_filter.walk_files(root, limit=2)

    assert files == [root / "src" / "app.py"]
    assert not unreadable
    assert not truncated
    assert path_filter.walk_files(root, limit=1)[2]


def _file_symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symlink creation unavailable: {error}")


@pytest.mark.parametrize("degraded", [False, True])
@pytest.mark.asyncio
async def test_watchdog_deletes_indexed_names_behind_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, degraded: bool
) -> None:
    root, _, config = _linked_package_layout(tmp_path)
    services = create_services(tmp_path / "linked.duckdb", config)
    services.provider.connect()
    try:
        old = root / "old.py"
        _seed_indexed_file(services.provider, root, old)
        _file_symlink(old, root / "src" / "app.py")
        outside = root / "vendor" / "pkg" / "lib.py"
        _seed_indexed_file(services.provider, root, outside)
        outside.unlink()
        service = RealtimeIndexingService(services, config)
        if degraded:
            monkeypatch.setattr(RustIgnoreMatcher, "__init__", _filter_unavailable)
        submitted: list[tuple[str, Path]] = []
        handler = SimpleEventHandler(
            config=config,
            loop=asyncio.get_running_loop(),
            root_path=root,
            admission_callback=service._should_admit_realtime_event,
            submit_callback=_collecting_submit(submitted),
        )
        handler.dispatch(FileDeletedEvent(str(old)))
        handler.dispatch(FileDeletedEvent(str(outside)))
        handler.dispatch(FileDeletedEvent(str(outside.with_name("unknown.py"))))
        await asyncio.sleep(0)
        assert submitted == [("deleted", old), ("deleted", outside)]
        async with _consuming(service):
            for entry in (old, outside):
                key = entry.relative_to(root).as_posix()
                assert services.provider.get_file_by_path(key) is not None
                assert service.submit_producer_event("deleted", entry)
                assert await service.wait_for_file_removed(entry, timeout=15)
                assert services.provider.get_file_by_path(key) is None
    finally:
        services.provider.disconnect()


@pytest.mark.asyncio
async def test_file_alias_to_excluded_target_is_not_queued(tmp_path: Path) -> None:
    """Writes may refresh a real file. Removing an alias owns only its name."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "real.py").write_text("R = 1\n", encoding="utf-8")
    secret = root / "node_modules" / "pkg" / "secret.py"
    secret.parent.mkdir(parents=True)
    secret.write_text("S = 1\n", encoding="utf-8")
    _file_symlink(root / "alias.py", secret)
    _file_symlink(root / "good.py", root / "src" / "real.py")
    config = Config(
        target_dir=root,
        database={"path": str(tmp_path / "alias.duckdb"), "provider": "duckdb"},
        indexing={"include": ["**/*.py"], "realtime_backend": "watchdog"},
    )
    submitted: list[tuple[str, Path]] = []
    handler = SimpleEventHandler(
        config=config,
        loop=asyncio.get_running_loop(),
        root_path=root,
        submit_callback=_collecting_submit(submitted),
    )
    handler.dispatch(FileCreatedEvent(str(root / "alias.py")))
    handler.dispatch(FileModifiedEvent(str(root / "alias.py")))
    handler.dispatch(FileModifiedEvent(str(root / "good.py")))
    handler.dispatch(FileDeletedEvent(str(root / "alias.py")))
    await asyncio.sleep(0)

    real = root / "src" / "real.py"
    assert submitted == [
        ("modified", real.resolve()),
        ("deleted", _deleted_name(root / "alias.py")),
    ]

    path_filter = RealtimePathFilter(config=config, root_path=root)
    files, _, _, _ = path_filter.walk_files(root)
    assert files == [real]

    # A new folder brings its links along, so the folder event must skip them
    # as the walk does, even when a link's target is outside the project.
    outside = tmp_path / "outside.py"
    outside.write_text("O = 1\n", encoding="utf-8")
    folder = root / "new"
    folder.mkdir()
    (folder / "own.py").write_text("N = 1\n", encoding="utf-8")
    _file_symlink(folder / "outside.py", outside)
    _file_symlink(folder / "good.py", real)
    submitted.clear()
    handler.dispatch(FileCreatedEvent(str(folder / "outside.py")))
    handler.dispatch(DirCreatedEvent(str(folder)))
    await asyncio.sleep(0)
    assert submitted == [("dir_created", folder.resolve())]
    service = RealtimeIndexingService(
        create_services(tmp_path / "alias.duckdb", config), config
    )
    service.watch_path = root
    # The Rust consumer indexes exactly what folder discovery returns.
    assert service._collect_supported_files(folder) == [folder / "own.py"]


@pytest.mark.asyncio
async def test_cleanup_deleted_directory_enumerates_chunkless_files(
    tmp_path: Path,
) -> None:
    """Deleted-directory cleanup must enumerate file rows, not chunk content.

    A chunkless file row (e.g. a binary or empty file) has no rows in the
    chunks table, so enumerating chunk content would leave those rows behind.
    Folder reconciliation enumerates the files table directly, so chunkless
    rows are deleted alongside chunked rows when the directory goes away.
    """
    root = tmp_path / "repo"
    root.mkdir()
    (root / "sub").mkdir()
    db_path = tmp_path / "deldir.duckdb"
    config = _build_config(root, db_path)
    services = create_services(db_path, config)
    services.provider.connect()

    try:
        provider = services.provider
        provider.insert_file(
            File(
                path="sub/empty.bin",
                mtime=0.0,
                language=Language.UNKNOWN,
                size_bytes=0,
            )
        )
        provider.insert_file(
            File(
                path="sub/code.py",
                mtime=0.0,
                language=Language.PYTHON,
                size_bytes=10,
            )
        )
        provider.insert_file(
            File(
                path="other/keep.py",
                mtime=0.0,
                language=Language.PYTHON,
                size_bytes=5,
            )
        )

        service = RealtimeIndexingService(services, config)
        service.watch_path = root
        service._realtime_loop = asyncio.get_running_loop()
        service.start_rust_consumer()
        try:
            # The on-disk directory is already gone (only the empty dir shell
            # remains); reconciliation deletes every row under its prefix.
            assert service.submit_producer_event("dir_deleted", root / "sub")
            deadline = asyncio.get_running_loop().time() + 15.0
            while asyncio.get_running_loop().time() < deadline:
                try:
                    gone = (
                        provider.get_file_by_path(str(root / "sub" / "empty.bin"))
                        is None
                        and provider.get_file_by_path(str(root / "sub" / "code.py"))
                        is None
                    )
                except Exception:
                    gone = False  # DB held by the batch run; not yet settled.
                if gone:
                    break
                await asyncio.sleep(0.1)
            else:
                raise AssertionError("deleted directory rows were not reconciled")
            assert (
                provider.get_file_by_path(str(root / "other" / "keep.py")) is not None
            )
        finally:
            await service.stop()
    finally:
        services.provider.disconnect()


def test_realtime_path_filter_preserves_explicit_logical_nested_scope_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "workspace"
    logical_junction = root / "linked_workspace"
    physical_root = tmp_path / "external_workspace"
    root.mkdir(parents=True)
    logical_junction.mkdir(parents=True)
    physical_root.mkdir(parents=True)
    original_resolve = path_utils_module.Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == logical_junction:
            return physical_root
        try:
            relative_to_junction = self.relative_to(logical_junction)
        except ValueError:
            return original_resolve(self, strict=strict)
        return physical_root / relative_to_junction

    monkeypatch.setattr(path_utils_module.Path, "resolve", fake_resolve)

    settings = RealtimePathFilterSettings(include_patterns=("src/**/*.py",))
    workspace_filter = RealtimePathFilter(
        config=None,
        root_path=root,
        settings=settings,
    )
    junction_filter = RealtimePathFilter(
        config=None,
        root_path=logical_junction,
        settings=settings,
    )

    assert workspace_filter._root == root.absolute()
    assert junction_filter._root == logical_junction.absolute()


def test_realtime_path_filter_admits_directory_anchored_unsupported_extension(
    tmp_path: Path,
) -> None:
    """should_index() must admit a directory-anchored include pattern that
    explicitly names an unsupported extension (e.g. `src/*.xyzunk`), the
    same as the discovery-side contract. Regression test for PR #380 review
    finding #5 -- the directory anchor is incidental to the request being
    specific; only a bare wildcard tail (e.g. `src/**/*`) is a blanket sweep.
    """
    root = tmp_path / "workspace"
    root.mkdir(parents=True)
    (root / "src").mkdir()
    unk_file = root / "src" / "data.xyzunk"
    unk_file.write_text("binary\n")

    settings = RealtimePathFilterSettings(include_patterns=("src/*.xyzunk",))
    path_filter = RealtimePathFilter(config=None, root_path=root, settings=settings)

    assert path_filter.should_index(unk_file) is True


@pytest.mark.asyncio
async def test_realtime_start_rejects_wrong_root_before_monitor_setup(
    tmp_path: Path,
) -> None:
    """Step 101: `RealtimeStartupMixin.start(...)` must fail-closed before any
    watcher/monitor state is constructed when the sidecar records a different
    logical root than the provider's authoritative base_directory."""
    import json as _json

    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    root_a.mkdir()
    root_b.mkdir()
    db_path = tmp_path / "wrong-root.duckdb"

    config = _build_config(root_a, db_path)
    services = create_services(db_path, config)
    services.provider.connect()
    try:
        # Claim the sidecar under root_a first.
        services.provider.ensure_indexed_root_identity(
            requested_root=root_a, allow_claim_if_missing=True
        )

        # Simulate cross-session divergence by rewriting the sidecar to a
        # different logical root. The next RealtimeStartupMixin.start(...)
        # call must raise before any monitor adapter, watcher, consumer, or
        # process task is constructed.
        sidecar = _indexed_root_sidecar_path(
            services.provider._connection_manager.db_path
        )
        assert sidecar is not None and sidecar.exists()
        sidecar.write_text(
            _json.dumps(
                {
                    "version": 1,
                    "indexed_root_path": _normalize_indexed_root(root_b),
                }
            ),
            encoding="utf-8",
        )

        service = RealtimeIndexingService(services, config)

        with pytest.raises(DuckDBIndexedRootMismatchError):
            await service.start(root_a)

        assert service._monitor_adapter is None
        assert service.rust_consumer is None
        assert getattr(service, "watch_path", None) is None
    finally:
        services.provider.disconnect()
