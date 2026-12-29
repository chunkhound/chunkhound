"""Contract test for xdist-aware filesystem event timeouts."""

from __future__ import annotations

import pytest

from tests.utils import windows_compat


def test_get_fs_event_timeout_xdist_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(windows_compat, "is_ci", lambda: False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    serial = windows_compat.get_fs_event_timeout()

    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "1")
    worker_only = windows_compat.get_fs_event_timeout()

    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "16")
    parallel = windows_compat.get_fs_event_timeout()

    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "1000")
    capped = windows_compat.get_fs_event_timeout()

    assert serial == 3.0
    assert serial <= worker_only <= 30.0
    assert serial <= parallel <= 30.0
    assert capped == 30.0
