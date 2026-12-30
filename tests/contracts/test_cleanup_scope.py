"""cleanup_scope_for must fail closed: an out-of-base root aborts, never None.

``None`` means "delete orphan DB rows anywhere in the index". Returning it for
a directory that is not under the DB key root (a wiring bug or a symlink
escape) would silently turn scoped cleanup into global deletion, so
``cleanup_scope_for`` must raise instead.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from chunkhound.core.utils.path_utils import cleanup_scope_for


def _make_dir_alias(link: Path, target: Path) -> None:
    """Create an alias that ``Path.resolve()`` follows, on any platform.

    POSIX symlinks need no privilege but are unavailable on Windows without
    Developer Mode; an NTFS junction needs no privilege there and is resolved
    the same way.
    """
    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            pytest.skip(
                f"cannot create junction: {result.stderr.strip() or result.stdout.strip()}"
            )
    else:
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:  # pragma: no cover - platform dependent
            pytest.skip(f"cannot create symlink: {exc}")


def test_root_directory_maps_to_whole_index(tmp_path: Path) -> None:
    assert cleanup_scope_for(tmp_path, tmp_path) is None


def test_subdirectory_maps_to_posix_prefix(tmp_path: Path) -> None:
    sub = tmp_path / "pkg" / "sub"
    sub.mkdir(parents=True)
    assert cleanup_scope_for(sub, tmp_path) == "pkg/sub"


def test_alias_back_to_root_keeps_a_logical_subtree_scope(tmp_path: Path) -> None:
    """A directory alias resolving back to the root must not widen cleanup.

    ``Path.resolve()`` equality alone would return ``None`` (whole-index),
    letting a filtered reindex run through the alias delete sibling rows. The
    logical prefix must win.
    """
    base = tmp_path / "repo"
    (base / "parent").mkdir(parents=True)
    (base / "outside").mkdir()
    alias = base / "alias"
    _make_dir_alias(alias, base)

    assert alias.resolve() == base.resolve(), "fixture alias must resolve to base"
    scope = cleanup_scope_for(alias, base)
    assert scope is not None, "an alias back to the root must not grant whole-index cleanup"
    assert scope == "alias", scope


def test_out_of_base_directory_raises_instead_of_widening(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(ValueError):
        cleanup_scope_for(outside, base)
