"""Unit tests for xdist-aware filesystem event timeouts."""

from __future__ import annotations

import pytest

from tests.utils import windows_compat


def test_get_fs_event_timeout_local_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(windows_compat, "is_ci", lambda: False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)

    assert windows_compat.get_fs_event_timeout() == 3.0


def test_get_fs_event_timeout_scales_with_xdist_worker_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(windows_compat, "is_ci", lambda: False)
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "40")

    assert windows_compat.get_fs_event_timeout() == 23.0


def test_get_fs_event_timeout_caps_xdist_scaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(windows_compat, "is_ci", lambda: False)
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "100")

    assert windows_compat.get_fs_event_timeout() == 30.0


def test_get_fs_event_timeout_with_worker_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(windows_compat, "is_ci", lambda: False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT", raising=False)
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")

    assert windows_compat.get_fs_event_timeout() == 15.0
