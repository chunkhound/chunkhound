"""cleanup_scope_for must fail closed: an out-of-base root aborts, never None.

``None`` means "delete orphan DB rows anywhere in the index". Returning it for
a directory that is not under the DB key root (a wiring bug or a symlink
escape) would silently turn scoped cleanup into global deletion, so
``cleanup_scope_for`` must raise instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from chunkhound.core.utils.path_utils import cleanup_scope_for


def test_root_directory_maps_to_whole_index(tmp_path: Path) -> None:
    assert cleanup_scope_for(tmp_path, tmp_path) is None


def test_subdirectory_maps_to_posix_prefix(tmp_path: Path) -> None:
    sub = tmp_path / "pkg" / "sub"
    sub.mkdir(parents=True)
    assert cleanup_scope_for(sub, tmp_path) == "pkg/sub"


def test_out_of_base_directory_raises_instead_of_widening(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(ValueError):
        cleanup_scope_for(outside, base)
