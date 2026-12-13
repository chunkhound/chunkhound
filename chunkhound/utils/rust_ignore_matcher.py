"""Thin Python wrapper over the native ``IgnoreMatcher``.

Phase 4 put the realtime path on this engine and Phase 5 put the batch walk on
it (for native backends); the default ``python`` / ``libgit2`` names still build
the Python engine until the Phase 5-6 switchover. It satisfies the
``_IgnoreMatcher`` protocol used by ``IndexingCoordinator``.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from chunkhound.utils.ignore_engine import MatchInfo
from chunkhound_native import IgnoreMatcher as _NativeIgnoreMatcher


class RustIgnoreMatcher:
    """Native matcher with the same ``matches(path, is_dir)`` contract as Python."""

    def __init__(
        self,
        root: Path,
        sources: Iterable[str] = ("gitignore",),
        chignore_file: str = ".chignore",
        config_exclude: Iterable[str] = (),
        backend: str = "python",
        workspace_root_only_gitignore: bool | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.backend = backend
        self.sources = tuple(sources)
        self.chignore_file = chignore_file
        self.config_exclude = tuple(config_exclude)
        self.workspace_root_only_gitignore = workspace_root_only_gitignore
        self._native = _NativeIgnoreMatcher(
            str(self.root),
            list(sources),
            chignore_file,
            list(config_exclude),
            backend,
            workspace_root_only_gitignore,
        )

    def scan_kwargs(self) -> dict[str, object]:
        """The ``scan_files`` matcher inputs this engine was built from.

        Kept beside the constructor so the Rust ``scan_files`` signature and this
        Python wrapper cannot drift: every field here is one the native
        ``scan_files`` accepts.
        """
        return {
            "sources": list(self.sources),
            "gitignore_backend": self.backend,
            "workspace_root_only_gitignore": self.workspace_root_only_gitignore,
            "exclude_patterns": list(self.config_exclude),
        }

    def matches(self, path: Path, is_dir: bool = False) -> MatchInfo | None:
        """Mirror ``RepoAwareIgnoreEvaluator.matches``.

        Returns a MatchInfo when ignored, else None.
        """
        if self._native.matches(str(path), is_dir):
            return MatchInfo(matched=True)
        return None

    def should_index(self, path: Path) -> bool:
        return bool(self._native.should_index(str(path)))
