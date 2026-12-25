"""Contract tests for the shared atomic JSON writer.

``write_json_atomically`` is reused by daemon discovery, remote-config
persistence, and (since PR #745) the auth token store, so these tests pin the
guarantees those callers rely on: an atomic replace, the optional ``private``
mode, the optional ``fsync`` durability, and the Windows replace retry.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import chunkhound.utils.atomic_write as atomic_write_module
from chunkhound.utils.atomic_write import write_json_atomically


def test_writes_json_round_trip(tmp_path: Path) -> None:
    target = tmp_path / "cfg.json"
    write_json_atomically(target, {"b": 1, "a": 2}, indent=2, sort_keys=True)
    assert json.loads(target.read_text()) == {"a": 2, "b": 1}


def test_private_sets_owner_only_mode(tmp_path: Path) -> None:
    if os.name == "nt":  # pragma: no cover - exercised on POSIX CI only
        pytest.skip("POSIX permission bits are not meaningful on Windows")
    target = tmp_path / "secret.json"
    write_json_atomically(target, {"k": "v"}, private=True)
    assert (target.stat().st_mode & 0o777) == 0o600


def test_fsync_off_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    synced: list[int] = []
    dirs: list[Path] = []

    def _record_dir(directory: Path) -> None:
        dirs.append(directory)

    monkeypatch.setattr(atomic_write_module.os, "fsync", lambda fd: synced.append(fd))
    monkeypatch.setattr(atomic_write_module, "_fsync_directory", _record_dir)
    write_json_atomically(tmp_path / "cheap.json", {"k": "v"})
    assert synced == []
    assert dirs == []


def test_fsync_option_flushes_the_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[int] = []
    real_fsync = os.fsync

    def _spy(fd: int) -> None:
        synced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(atomic_write_module.os, "fsync", _spy)
    write_json_atomically(tmp_path / "durable.json", {"k": "v"}, fsync=True)
    # The temp file is fsynced before the rename, so the contents are on disk.
    # This half is platform-independent: os.fsync works on a file everywhere.
    assert len(synced) >= 1


def test_fsync_option_commits_the_parent_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rename itself is committed, not only the file contents.

    Asserted on the call rather than on the number of ``os.fsync`` calls:
    ``_fsync_directory`` is a documented no-op where directory fsync is
    unavailable (no ``os.O_DIRECTORY``, i.e. Windows), so counting fsyncs
    here would fail on Windows for a correct implementation.
    """
    dirs: list[Path] = []

    def _record_dir(directory: Path) -> None:
        dirs.append(directory)

    monkeypatch.setattr(atomic_write_module, "_fsync_directory", _record_dir)
    write_json_atomically(tmp_path / "durable.json", {"k": "v"}, fsync=True)
    assert dirs == [tmp_path]


def test_fsync_directory_is_a_noop_without_directory_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows has no ``os.O_DIRECTORY``; the helper must return quietly.

    Durability of the rename is not worth failing a successful write over, so
    this path has to be a no-op rather than an ``AttributeError``.
    """
    monkeypatch.delattr(atomic_write_module.os, "O_DIRECTORY", raising=False)
    synced: list[int] = []
    monkeypatch.setattr(atomic_write_module.os, "fsync", lambda fd: synced.append(fd))
    atomic_write_module._fsync_directory(tmp_path)
    assert synced == []


def test_replace_retries_permission_error_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atomic_write_module, "_is_windows_platform", lambda: True)
    monkeypatch.setattr(atomic_write_module, "_WINDOWS_REPLACE_RETRY_DELAY", 0.0)
    real_replace = os.replace
    attempts = {"n": 0}

    def _flaky(src: str, dst: str) -> None:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise PermissionError("transient antivirus hold")
        real_replace(src, dst)

    monkeypatch.setattr(atomic_write_module.os, "replace", _flaky)
    target = tmp_path / "retried.json"
    write_json_atomically(target, {"k": "v"})
    assert attempts["n"] == 3
    assert json.loads(target.read_text()) == {"k": "v"}


def test_replace_permission_error_not_retried_off_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atomic_write_module, "_is_windows_platform", lambda: False)

    def _boom(src: str, dst: str) -> None:
        raise PermissionError("hard failure")

    monkeypatch.setattr(atomic_write_module.os, "replace", _boom)
    with pytest.raises(PermissionError):
        write_json_atomically(tmp_path / "fails.json", {"k": "v"})
