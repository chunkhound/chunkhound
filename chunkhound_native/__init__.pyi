"""Types for the native ignore matcher; other exports are untyped."""

from collections.abc import Callable
from os import PathLike
from pathlib import Path
from typing import Any

def __getattr__(name: str) -> Any: ...

DEFAULT_MAX_FILES: int
DEFAULT_MAX_WAIT_SECONDS: float

class IgnoreMatcher:
    def __init__(
        self,
        root: str,
        sources: list[str],
        config_exclude: list[str],
        backend: str,
        workspace_root_only_gitignore: bool | None = None,
    ) -> None: ...
    def matches(self, path: str, is_dir: bool = False) -> bool: ...
    def excludes_workspace_subtree(self, directory: str) -> bool: ...
    def should_index(self, path: str) -> bool: ...
    def realtime_target(
        self,
        path: str | PathLike[str],
        is_dir: bool,
        deleted: bool,
        logical_scope: bool,
        include: Callable[[Path], bool],
    ) -> Path | None:
        """Return where an admitted event name leads, or None if it is rejected.

        Deletes run neither ignore rules nor ``include``, so admit the name
        first. An exception from ``include`` propagates.
        """

    def walk_files(
        self, top: str | PathLike[str], limit: int | None = None
    ) -> tuple[list[Path], list[Path]]:
        """Return regular files, not yet filtered, and unreadable paths.

        Raises OverflowError for a negative ``limit``.
        """
