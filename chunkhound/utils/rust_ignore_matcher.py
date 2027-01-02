"""Thin Python wrapper over the native ``IgnoreMatcher``.

Every ``gitignore_backend`` name is served by this one engine after the Phase 6
cutover; the backend name selects the matcher's *mode* (python-mode or
libgit2-mode rules), not an implementation. It satisfies the ``_IgnoreMatcher``
protocol used by ``IndexingCoordinator``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from importlib.metadata import version
from pathlib import Path

from chunkhound.utils.ignore_engine import MatchInfo
from chunkhound_native import IgnoreMatcher as _NativeIgnoreMatcher

# Native methods realtime needs that older chunkhound-native releases lack
# (#794, #490).
_REALTIME_NATIVE_METHODS = (
    "realtime_target",
    "walk_files",
    "excludes_workspace_subtree",
)


class RealtimeNativeError(RuntimeError):
    """The installed chunkhound-native cannot serve realtime indexing."""


def require_realtime_native() -> None:
    """Raise if the installed chunkhound-native cannot serve realtime indexing.

    The initial scan and search do not need these methods, so the MCP server
    checks this before it starts realtime and keeps serving without it.

    Raises:
        RealtimeNativeError: Names the installed version and the missing methods.
    """
    missing = [
        name
        for name in _REALTIME_NATIVE_METHODS
        if not hasattr(_NativeIgnoreMatcher, name)
    ]
    if missing:
        raise RealtimeNativeError(
            "Realtime indexing requires a newer chunkhound-native: installed "
            f"version {version('chunkhound-native')} lacks "
            + ", ".join(f"IgnoreMatcher.{name}" for name in missing)
        )


class RustIgnoreMatcher:
    """Native matcher with the same ``matches(path, is_dir)`` contract as Python."""

    def __init__(
        self,
        root: Path,
        sources: Iterable[str] = ("gitignore",),
        config_exclude: Iterable[str] = (),
        backend: str = "python",
        workspace_root_only_gitignore: bool | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.backend = backend
        self.sources = tuple(sources)
        self.config_exclude = tuple(config_exclude)
        self.workspace_root_only_gitignore = workspace_root_only_gitignore
        self._native = _NativeIgnoreMatcher(
            str(self.root),
            list(sources),
            list(config_exclude),
            backend,
            workspace_root_only_gitignore,
        )

    def scan_kwargs(self) -> dict[str, object]:
        """The native scanner's matcher inputs this engine was built from.

        Kept beside the constructor so the Rust ``scan_files_with_errors``
        signature and this Python wrapper cannot drift: every field here is one
        the native scanner accepts.
        """
        return {
            "sources": list(self.sources),
            "gitignore_backend": self.backend,
            "workspace_root_only_gitignore": self.workspace_root_only_gitignore,
            "exclude_patterns": list(self.config_exclude),
        }

    def matches(self, path: Path, is_dir: bool = False) -> MatchInfo | None:
        """Return a MatchInfo when ``path`` is ignored, else None.

        The same ``matches(path, is_dir)`` contract the retired Python
        evaluators exposed.
        """
        if self._native.matches(str(path), is_dir):
            return MatchInfo(matched=True)
        return None

    def excludes_workspace_subtree(self, directory: Path) -> bool:
        """Whether fixed workspace rules exclude this directory and all children."""
        return bool(self._native.excludes_workspace_subtree(str(directory)))

    def should_index(self, path: Path) -> bool:
        return bool(self._native.should_index(str(path)))

    def realtime_target(
        self,
        path: Path,
        include: Callable[[Path], bool],
        *,
        is_dir: bool = False,
        deleted: bool = False,
        logical_scope: bool = False,
    ) -> Path | None:
        """Return where an admitted event name leads, or None if it is rejected.

        The caller must admit the name first. A delete resolves only the parent,
        which may be gone, keeps the leaf and checks nothing else. A write whose
        target differs from the name is checked against the ignore rules and,
        for a file, against ``include``. Only ``logical_scope`` keeps a name
        whose target is outside the root. An exception from ``include``
        propagates.
        """
        target = self._native.realtime_target(
            path, is_dir, deleted, logical_scope, lambda name: include(Path(name))
        )
        return Path(target) if target is not None else None

    def walk_files(
        self, top: Path, limit: int | None = None
    ) -> tuple[list[Path], list[Path]]:
        """Return regular files and the paths the walk could not read.

        Links are skipped and ignored directories pruned. The caller must still
        filter each file with ``matches`` and its include patterns. Order is
        unspecified, so ``limit`` returns an arbitrary subset; it must not be
        negative.
        """
        files, unreadable = self._native.walk_files(top, limit)
        return list(map(Path, files)), list(map(Path, unreadable))
