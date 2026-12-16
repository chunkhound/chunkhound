from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import chunkhound.core.utils.path_utils as path_utils_module
import chunkhound.services.indexing_coordinator as indexing_coordinator_module
from chunkhound.core.config.config import Config
from chunkhound.core.models import File
from chunkhound.core.types.common import Language
from chunkhound.database_factory import create_services
from chunkhound.providers.database.duckdb_provider import (
    DuckDBIndexedRootMismatchError,
    DuckDBProvider,
    _indexed_root_sidecar_path,
    _normalize_indexed_root,
)
from chunkhound.services.indexing_coordinator import IndexingCoordinator
from chunkhound.services.realtime.service import RealtimeIndexingService
from chunkhound.services.realtime.events import SimpleEventHandler
from chunkhound.services.realtime.adapters import WatchmanRealtimeAdapter
from chunkhound.services.realtime_path_filter import (
    RealtimePathFilter,
    RealtimePathFilterSettings,
)
from chunkhound.utils.ignore_engine import build_repo_aware_ignore_engine_from_roots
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
    event_queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue()
    filtered_events: list[tuple[str, Path]] = []

    handler = SimpleEventHandler(
        event_queue,
        config=config,
        loop=asyncio.get_running_loop(),
        root_path=root,
        filtered_event_callback=lambda event_type, file_path: filtered_events.append(
            (event_type, file_path)
        ),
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
    assert await event_queue.get() == ("created", included_file.resolve())
    assert event_queue.empty()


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
        event_queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue()
        filtered_events: list[tuple[str, Path]] = []

        handler = SimpleEventHandler(
            event_queue,
            config=config,
            loop=asyncio.get_running_loop(),
            root_path=root,
            filtered_event_callback=lambda event_type, file_path: filtered_events.append(
                (event_type, file_path)
            ),
            admission_callback=service._should_admit_realtime_event,
        )

        assert handler._should_index(deleted_file) is False

        handler.on_any_event(
            SimpleNamespace(
                event_type="deleted",
                is_directory=False,
                src_path=str(deleted_file),
            )
        )

        await asyncio.sleep(0)

        assert filtered_events == []
        assert await event_queue.get() == ("deleted", deleted_file.resolve())
        assert event_queue.empty()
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
        assert service.event_queue.empty()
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
        assert service.event_queue.get_nowait() == ("deleted", deleted_file.resolve())
        assert service.event_queue.empty()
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

        assert service.event_queue.get_nowait() == (
            "dir_created",
            (root / "src" / "pkg").resolve(),
        )
        assert service.event_queue.empty()
        assert service._filtered_event_count == 1
    finally:
        services.provider.disconnect()


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
@pytest.mark.asyncio
async def test_dir_index_expansion_does_not_enqueue_gitignored_worktree_children(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ignored_file, _ = _build_gitignored_worktree_layout(tmp_path)
    db_path = tmp_path / "dir-index.duckdb"
    config = _build_config(root, db_path)
    services = create_services(db_path, config)
    services.provider.connect()

    try:
        service = RealtimeIndexingService(services, config)
        service.watch_path = root
        queued_children: list[tuple[Path, str]] = []

        async def fake_add_file(file_path: Path, priority: str = "change") -> bool:
            queued_children.append((file_path, priority))
            return True

        monkeypatch.setattr(service, "add_file", fake_add_file)

        await service._index_directory(ignored_file.parent)

        assert queued_children == []
    finally:
        services.provider.disconnect()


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
        assert not adapter._path_filter.should_index(root / "vendor" / "stale.py")

        adapter._translate_subscription_pdu(
            {
                "subscription": "chunkhound-live-indexing",
                "clock": "c:0:31",
                "files": [{"name": "vendor/stale.py", "exists": False, "type": "f"}],
            },
            WatchmanSubscriptionScope(
                requested_path=root,
                watch_root=real_root.resolve(),
                relative_root=None,
                scope_kind="primary",
            ),
        )

        event_type, queued_path = service.event_queue.get_nowait()
        assert event_type == "deleted"
        await service.remove_file(queued_path)
        assert services.provider.get_file_by_path(str(stale)) is None
    finally:
        services.provider.disconnect()


@pytest.mark.asyncio
async def test_delete_through_a_linked_directory_is_admitted_alike_by_both_backends(
    tmp_path: Path,
) -> None:
    """A delete is judged where the path sits on both backends, so a linked
    directory whose target is excluded does not decide it. The path was never
    indexed, so only the policy, not the index lookup, can admit it."""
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
        watchdog_queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue()
        handler = SimpleEventHandler(
            watchdog_queue,
            config=config,
            loop=asyncio.get_running_loop(),
            root_path=root,
            admission_callback=service._should_admit_realtime_event,
        )
        handler.on_any_event(
            SimpleNamespace(
                event_type="deleted", is_directory=False, src_path=str(deleted)
            )
        )
        await asyncio.sleep(0)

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

        assert watchdog_queue.get_nowait()[0] == "deleted"
        assert service.event_queue.get_nowait()[0] == "deleted"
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

    event_queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue()
    handler = SimpleEventHandler(
        event_queue, config=config, loop=asyncio.get_running_loop(), root_path=root
    )
    handler.on_any_event(
        SimpleNamespace(
            event_type="created", is_directory=True, src_path=str(scope / "pkg")
        )
    )
    await asyncio.sleep(0)
    assert event_queue.empty()

    services = create_services(db_path, config)
    services.provider.connect()
    try:
        service = RealtimeIndexingService(services, config)
        service.watch_path = root
        queued: list[Path] = []

        async def fake_add_file(file_path: Path, priority: str = "change") -> bool:
            queued.append(file_path)
            return True

        monkeypatch.setattr(service, "add_file", fake_add_file)
        await service._index_directory(scope)

        assert queued == []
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

    assert not path_filter.should_index(root / "src" / "a.py")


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
    config = Config(
        target_dir=root,
        database={"path": str(tmp_path / "linked.duckdb"), "provider": "duckdb"},
        indexing={"include": ["**/*.py"], "realtime_backend": "watchdog"},
    )
    return root, scope / "pkg", config


@pytest.mark.asyncio
async def test_file_event_behind_linked_package_is_not_queued(tmp_path: Path) -> None:
    """A file event is judged where the file sits in the tree, not at the link's
    target outside the root, so node_modules/ still excludes it."""
    root, linked_pkg, config = _linked_package_layout(tmp_path)
    event_queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue()
    handler = SimpleEventHandler(
        event_queue, config=config, loop=asyncio.get_running_loop(), root_path=root
    )

    handler.on_any_event(
        SimpleNamespace(
            event_type="created",
            is_directory=False,
            src_path=str(linked_pkg / "build.py"),
        )
    )
    await asyncio.sleep(0)

    assert event_queue.empty()


@pytest.mark.asyncio
async def test_file_event_behind_included_link_leaving_root_is_not_queued(
    tmp_path: Path,
) -> None:
    """A file reached through an included link whose target is outside the root
    cannot be stored under the root, and the startup scan, which does not follow
    directory links, never indexes it, so realtime does not queue it either."""
    root, _linked_pkg, config = _linked_package_layout(tmp_path)
    event_queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue()
    handler = SimpleEventHandler(
        event_queue, config=config, loop=asyncio.get_running_loop(), root_path=root
    )

    handler.on_any_event(
        SimpleNamespace(
            event_type="created",
            is_directory=False,
            src_path=str(root / "vendor" / "pkg" / "lib.py"),
        )
    )
    await asyncio.sleep(0)

    assert event_queue.empty()


def test_polling_snapshot_skips_files_behind_linked_package(tmp_path: Path) -> None:
    """The polling walk prunes an excluded link by its place in the tree instead
    of walking into its target, and, like the startup scan, does not follow an
    included directory link either."""
    root, _linked_pkg, config = _linked_package_layout(tmp_path)
    services = create_services(tmp_path / "linked.duckdb", config)
    services.provider.connect()
    try:
        service = RealtimeIndexingService(services, config)

        current_files, files_checked, truncated = service._polling_snapshot(root)

        assert list(current_files) == [root / "src" / "app.py"]
        assert files_checked == 1
        assert truncated is False
    finally:
        services.provider.disconnect()


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_polling_snapshot_reaches_admitted_file_in_repository_below_excluded_dir(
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
        services = create_services(tmp_path / f"{root.name}.duckdb", config)
        services.provider.connect()
        try:
            service = RealtimeIndexingService(services, config)

            current_files, files_checked, truncated = service._polling_snapshot(root)

            assert list(current_files) == admitted
            assert files_checked == len(admitted)
            assert truncated is False
        finally:
            services.provider.disconnect()


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_polling_snapshot_keeps_directory_reincluded_by_gitignore_whitelist(
    tmp_path: Path,
) -> None:
    """Git's whitelist idiom ("/*" then "!/src/") ignores everything but src/.
    Pruning the walk by directory must honour the re-include, as git does, or
    polling would never see a file under src/."""
    root = tmp_path / "repo"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "src" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (root / "src" / "pkg" / "b.py").write_text("B = 1\n", encoding="utf-8")
    (root / "other").mkdir()
    (root / "other" / "c.py").write_text("C = 1\n", encoding="utf-8")
    (root / ".gitignore").write_text("/*\n!/src/\n!.gitignore\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    config = Config(
        target_dir=root,
        database={"path": str(tmp_path / "whitelist.duckdb"), "provider": "duckdb"},
        indexing={"include": ["**/*.py"], "realtime_backend": "watchdog"},
    )
    services = create_services(tmp_path / "whitelist.duckdb", config)
    services.provider.connect()
    try:
        service = RealtimeIndexingService(services, config)

        current_files, _files_checked, _truncated = service._polling_snapshot(root)

        assert sorted(current_files) == [
            root / "src" / "a.py",
            root / "src" / "pkg" / "b.py",
        ]
    finally:
        services.provider.disconnect()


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

        service = RealtimeIndexingService(services, config)
        current_files, _checked, _truncated = service._polling_snapshot(root)
        assert {p.relative_to(root).as_posix() for p in current_files} == expected

        event_queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue()
        handler = SimpleEventHandler(
            event_queue, config=config, loop=asyncio.get_running_loop(), root_path=root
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
        while not event_queue.empty():
            event_type, path = event_queue.get_nowait()
            rel_path = path.relative_to(root.resolve()).as_posix()
            (expanded if event_type == "dir_created" else admitted).add(rel_path)
        assert admitted == expected
        assert expanded == expected_dirs
    finally:
        services.provider.disconnect()


def test_polling_walk_does_not_enter_excluded_node_modules(tmp_path: Path) -> None:
    """The default node_modules exclude prunes the walk, even when a .gitignore
    re-includes files by name elsewhere: a large dependency tree is never
    walked."""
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
    files, checked = path_filter.walk_files(root)

    assert files == [root / "src" / "app.py"]
    assert checked == 2  # .gitignore and src/app.py consume the polling budget.


def _file_symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symlink creation unavailable: {error}")


@pytest.mark.asyncio
async def test_file_alias_to_excluded_target_is_not_queued(tmp_path: Path) -> None:
    """Writes may refresh a real file. Removing an alias owns only its name."""
    from chunkhound_native import scan_files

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
    event_queue: asyncio.Queue[tuple[str, Path]] = asyncio.Queue()
    admissions: list[tuple[str, Path]] = []

    def admit(event_type: str, path: Path, allowed: bool) -> bool:
        admissions.append((event_type, path))
        return allowed

    handler = SimpleEventHandler(
        event_queue, config=config, loop=asyncio.get_running_loop(), root_path=root,
        admission_callback=admit,
    )

    for event_type in ("created", "modified"):
        handler.on_any_event(
            SimpleNamespace(
                event_type=event_type,
                is_directory=False,
                src_path=str(root / "alias.py"),
            )
        )
    handler.on_any_event(
        SimpleNamespace(
            event_type="modified", is_directory=False, src_path=str(root / "good.py")
        )
    )
    handler.on_any_event(
        SimpleNamespace(
            event_type="deleted", is_directory=False, src_path=str(root / "alias.py")
        )
    )
    await asyncio.sleep(0)

    queued = []
    while not event_queue.empty():
        queued.append(event_queue.get_nowait())
    real = root / "src" / "real.py"
    assert admissions == [
        ("created", root / "alias.py"),
        ("modified", root / "alias.py"),
        ("modified", root / "good.py"),
        ("deleted", root / "alias.py"),
    ]
    assert queued == [
        ("modified", real.resolve()),
        ("deleted", root.resolve() / "alias.py"),
    ]

    scanned = scan_files(
        str(root),
        ["py"],
        exclude_patterns=["**/node_modules/**"],
        sources=["gitignore"],
        gitignore_backend="python",
    )
    assert {Path(p) for p in scanned} == {real}

    services = create_services(tmp_path / "alias.duckdb", config)
    service = RealtimeIndexingService(services, config)
    linked_root = tmp_path / "linked"
    _link_directory(linked_root, root)
    current, checked, truncated = service._polling_snapshot(linked_root)
    assert set(current) == {real.resolve()}
    assert checked == 1
    assert not truncated


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
@pytest.mark.asyncio
async def test_discovery_realtime_and_cleanup_agree_on_gitignored_worktree_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, ignored_file, included_file = _build_gitignored_worktree_layout(tmp_path)
    missing_file = root / "src" / "missing.py"
    db_path = tmp_path / "cleanup.duckdb"
    config = _build_config(root, db_path)
    provider = DuckDBProvider(db_path, base_directory=root)
    provider.connect()

    try:
        coordinator = IndexingCoordinator(
            database_provider=provider,
            base_directory=root,
            config=config,
        )
        realtime_filter = RealtimePathFilter(config=config, root_path=root)

        discovered = await coordinator._discover_files(root, ["**/*.py"], [])
        discovered_paths = {path.relative_to(root).as_posix() for path in discovered}

        ignored_rel = ignored_file.relative_to(root).as_posix()
        included_rel = included_file.relative_to(root).as_posix()
        missing_rel = missing_file.relative_to(root).as_posix()

        assert ignored_rel not in discovered_paths
        assert included_rel in discovered_paths
        assert realtime_filter.should_index(ignored_file) is False
        assert realtime_filter.should_index(included_file) is True
        assert (
            coordinator._classify_cleanup_candidate(
                ignored_rel,
                discovered_paths,
                realtime_filter,
            )
            == "excluded_by_current_policy"
        )
        assert (
            coordinator._classify_cleanup_candidate(
                missing_rel,
                discovered_paths,
                realtime_filter,
            )
            == "missing_on_disk"
        )

        provider.insert_file(
            File(
                path=ignored_rel,
                mtime=float(ignored_file.stat().st_mtime),
                language=Language.PYTHON,
                size_bytes=int(ignored_file.stat().st_size),
            )
        )
        provider.insert_file(
            File(
                path=missing_rel,
                mtime=0.0,
                language=Language.PYTHON,
                size_bytes=0,
            )
        )

        deleted_paths: list[str] = []

        def fake_delete_files_batch(file_paths: list[str]) -> int:
            deleted_paths.extend(file_paths)
            return len(file_paths)

        monkeypatch.setattr(
            provider,
            "delete_files_batch",
            fake_delete_files_batch,
        )

        cleaned = coordinator._cleanup_orphaned_files(root, discovered, ["**/*.py"], [])

        assert cleaned == 2
        assert deleted_paths == [missing_rel, ignored_rel]
    finally:
        provider.disconnect()


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
@pytest.mark.asyncio
async def test_cleanup_deleted_directory_enumerates_chunkless_files(
    tmp_path: Path,
) -> None:
    """Deleted-directory cleanup must enumerate file rows, not chunk content.

    A chunkless file row (e.g. a binary or empty file) has no rows in the
    chunks table, so the previous regex-over-chunk-content enumeration left
    those rows behind. The new provider method walks the files table directly,
    so chunkless rows must be queued for delete alongside chunked rows.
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

        queued: list[str] = []

        async def fake_enqueue(mutation: object) -> bool:
            queued.append(str(getattr(mutation, "path", "")))
            return True

        service._enqueue_mutation = fake_enqueue  # type: ignore[assignment]

        await service._cleanup_deleted_directory(str(root / "sub"))

        absolute_paths = {str(root / "sub" / "empty.bin"), str(root / "sub" / "code.py")}
        assert set(queued) == absolute_paths
        assert str(root / "other" / "keep.py") not in queued
    finally:
        services.provider.disconnect()


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
@pytest.mark.asyncio
async def test_cleanup_preserves_rows_when_realtime_filter_is_degraded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A degraded filter must not delete rows we cannot prove are excluded.

    ``missing_on_disk`` reconciliation is orthogonal to the filter and must
    still run, but ``excluded_by_current_policy`` deletes must be preserved
    until a healthy pass can re-evaluate them.
    """
    root, _ignored_file, included_file = _build_gitignored_worktree_layout(tmp_path)
    db_path = tmp_path / "degraded-cleanup.duckdb"
    config = _build_config(root, db_path)
    provider = DuckDBProvider(db_path, base_directory=root)
    provider.connect()

    try:
        coordinator = IndexingCoordinator(
            database_provider=provider,
            base_directory=root,
            config=config,
        )

        # Force RealtimePathFilter.should_index() to mark the engine as
        # degraded by raising during build_repo_aware_ignore_engine.
        import chunkhound.utils.ignore_engine as ignore_engine_module

        def _broken_builder(*args: object, **kwargs: object) -> None:
            raise RuntimeError("simulated ignore-engine build failure")

        monkeypatch.setattr(
            ignore_engine_module,
            "build_repo_aware_ignore_engine",
            _broken_builder,
        )

        included_rel = included_file.relative_to(root).as_posix()
        missing_rel = (root / "src" / "missing.py").relative_to(root).as_posix()

        provider.insert_file(
            File(
                path=included_rel,
                mtime=float(included_file.stat().st_mtime),
                language=Language.PYTHON,
                size_bytes=int(included_file.stat().st_size),
            )
        )
        provider.insert_file(
            File(
                path=missing_rel,
                mtime=0.0,
                language=Language.PYTHON,
                size_bytes=0,
            )
        )

        deleted_paths: list[str] = []

        def fake_delete_files_batch(file_paths: list[str]) -> int:
            deleted_paths.extend(file_paths)
            return len(file_paths)

        monkeypatch.setattr(
            provider,
            "delete_files_batch",
            fake_delete_files_batch,
        )

        # Discovery sees the file on disk; reconciliation pass is told it is
        # not in the current discovered set so the cleanup path is exercised.
        cleaned = coordinator._cleanup_orphaned_files(
            root, [], ["**/*.py"], []
        )

        # Only the missing-on-disk row was deleted; the still-present row was
        # preserved because the filter could not prove exclusion.
        assert deleted_paths == [missing_rel]
        assert cleaned == 1
        assert included_rel not in deleted_paths
    finally:
        provider.disconnect()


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


def test_cleanup_orphaned_files_keeps_logical_subtree_scope_when_resolved_outside_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "workspace"
    logical_junction = root / "linked_workspace"
    physical_root = tmp_path / "external_workspace"
    db_path = tmp_path / "logical-cleanup.duckdb"
    root.mkdir(parents=True)
    logical_junction.mkdir(parents=True)
    physical_root.mkdir(parents=True)
    config = _build_config(root, db_path)
    provider = DuckDBProvider(db_path, base_directory=root)
    provider.connect()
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
    monkeypatch.setattr(indexing_coordinator_module.Path, "resolve", fake_resolve)

    keep_file = logical_junction / "src" / "keep.py"
    keep_file.parent.mkdir(parents=True, exist_ok=True)
    keep_file.write_text("def keep():\n    return 1\n", encoding="utf-8")
    missing_rel = "linked_workspace/src/missing.py"
    sibling_rel = "src/sibling.py"
    sibling_file = root / sibling_rel
    sibling_file.parent.mkdir(parents=True, exist_ok=True)
    sibling_file.write_text("def sibling():\n    return 1\n", encoding="utf-8")

    try:
        provider.insert_file(
            File(
                path=keep_file.relative_to(root).as_posix(),
                mtime=float(keep_file.stat().st_mtime),
                language=Language.PYTHON,
                size_bytes=int(keep_file.stat().st_size),
            )
        )
        provider.insert_file(
            File(
                path=missing_rel,
                mtime=0.0,
                language=Language.PYTHON,
                size_bytes=0,
            )
        )
        provider.insert_file(
            File(
                path=sibling_rel,
                mtime=float(sibling_file.stat().st_mtime),
                language=Language.PYTHON,
                size_bytes=int(sibling_file.stat().st_size),
            )
        )

        deleted_paths: list[str] = []

        def fake_delete_files_batch(file_paths: list[str]) -> int:
            deleted_paths.extend(file_paths)
            return len(file_paths)

        monkeypatch.setattr(provider, "delete_files_batch", fake_delete_files_batch)

        coordinator = IndexingCoordinator(
            database_provider=provider,
            base_directory=root,
            config=config,
        )

        cleaned = coordinator._cleanup_orphaned_files(
            logical_junction,
            [keep_file],
            ["**/*.py"],
            [],
        )

        assert cleaned == 1
        assert deleted_paths == [missing_rel]
    finally:
        provider.disconnect()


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
        assert service.event_consumer_task is None
        assert service.process_task is None
        assert getattr(service, "watch_path", None) is None
    finally:
        services.provider.disconnect()
