"""Contract tests for the new-version check: records, timers and the due decision."""

import errno
import json
import os
import subprocess
import sys
import threading
import time
from argparse import Namespace
from types import SimpleNamespace

import pytest

from chunkhound.core.config.config import Config
from chunkhound.utils import update_check
from tests.helpers.update_check import (
    CLI_TEXT,
    DAY,
    LATEST,
    PROMPT,
    RELEASE_URL,
    install,
    read_latest,
    read_notice,
    write_latest,
)

NOW = 1_800_000_000.0


# --- Disabling ---------------------------------------------------------------


@pytest.mark.parametrize("value", ["1", "true", " yes ", "anything"])
def test_ci_turns_the_check_off(released_install, monkeypatch, value) -> None:
    monkeypatch.setenv("CI", value)
    assert update_check.is_check_disabled(True)


@pytest.mark.parametrize("value", ["", "  ", "0", "false", " FALSE "])
def test_an_unset_ci_value_keeps_the_check_on(
    released_install, monkeypatch, value
) -> None:
    monkeypatch.setenv("CI", value)
    assert not update_check.is_check_disabled(True)


@pytest.mark.parametrize(
    ("version", "direct_url", "disabled"),
    [
        ("4.0.0", None, False),
        ("4.1.0rc1", None, False),
        ("4.0.0", {"url": "https://example.com/x.git", "vcs_info": {}}, False),
        ("4.0.0", {"url": "file:///src", "dir_info": {"editable": True}}, True),
        ("4.0.0.dev3", None, True),
        ("4.0.0+local", None, True),
        ("0.0.0+unknown", None, True),
        ("not a version", None, True),
    ],
)
def test_development_installs_are_never_checked(
    released_install, monkeypatch, version, direct_url, disabled
) -> None:
    install(monkeypatch, version, direct_url)
    assert update_check.is_check_disabled(True) is disabled


def test_a_disabled_check_makes_no_request(fake_pypi) -> None:
    assert update_check.start_background_fetch_if_stale(False) is None
    assert fake_pypi.requests == 0


def _enabled(tmp_path, *, local=None, **args) -> bool:
    if local is not None:
        (tmp_path / ".chunkhound.json").write_text(
            json.dumps({"update_check": {"enabled": local}}), encoding="utf-8"
        )
    config = Config(args=Namespace(path=tmp_path, **args))
    return update_check.is_enabled(config)


def test_check_is_on_by_default(tmp_path, clean_environment) -> None:
    assert _enabled(tmp_path)
    assert update_check.is_enabled(SimpleNamespace())


@pytest.mark.parametrize(
    ("value", "enabled"),
    [("true", True), ("YES", True), ("1", True), ("", True), ("0", False)]
    + [("false", False), ("off", False), ("typo", False)],
)
def test_environment_switch(
    tmp_path, clean_environment, monkeypatch, value, enabled
) -> None:
    monkeypatch.setenv("CHUNKHOUND_UPDATE_CHECK__ENABLED", value)
    assert _enabled(tmp_path) is enabled


def test_local_config_beats_the_environment(
    tmp_path, clean_environment, monkeypatch
) -> None:
    monkeypatch.setenv("CHUNKHOUND_UPDATE_CHECK__ENABLED", "true")
    assert not _enabled(tmp_path, local=False)


def test_flag_beats_config_and_environment(
    tmp_path, clean_environment, monkeypatch
) -> None:
    monkeypatch.setenv("CHUNKHOUND_UPDATE_CHECK__ENABLED", "true")
    assert not _enabled(tmp_path, local=True, no_update_check=True)
    assert not _enabled(tmp_path, local=False, no_update_check=False)


# --- Releases and intervals --------------------------------------------------


@pytest.mark.parametrize(
    ("installed", "latest", "expected"),
    [
        ("4.0.1", "4.1.0", "4.1.0"),
        ("4.1.0rc1", "4.1.0", "4.1.0"),
        ("4.1.0b1", "4.1.0", "4.1.0"),
        ("4.1.0b1", "4.0.5", None),
        ("4.1.0", "4.1.0", None),
        ("4.9.0", "4.10.0", "4.10.0"),
        ("4.0.0.dev1", "4.1.0", None),
        ("4.0.0+local", "4.1.0", None),
        ("4.0.0", None, None),
    ],
)
def test_which_release_is_announced(
    released_install, monkeypatch, installed, latest, expected
) -> None:
    install(monkeypatch, installed)
    write_latest(released_install, NOW, latest)
    assert update_check.due(NOW) == expected


def test_nothing_is_due_before_the_first_check(released_install) -> None:
    assert update_check.due(NOW) is None


def test_same_release_repeats_after_seven_days(released_install) -> None:
    write_latest(released_install, NOW)
    assert update_check.reserve(NOW) == LATEST
    assert update_check.reserve(NOW + 7 * DAY - 1) is None
    assert update_check.reserve(NOW + 7 * DAY) == LATEST


def test_failed_notice_is_retried_after_one_day(released_install) -> None:
    write_latest(released_install, NOW)
    update_check.reserve(NOW)
    update_check.mark_failure(LATEST, NOW)
    assert update_check.reserve(NOW + DAY - 1) is None
    assert update_check.reserve(NOW + DAY) == LATEST


def test_newer_release_is_due_at_once(released_install) -> None:
    write_latest(released_install, NOW)
    update_check.reserve(NOW)
    write_latest(released_install, NOW, "4.1.1")
    assert update_check.reserve(NOW + 1) == "4.1.1"


def test_notice_time_in_the_future_counts_as_now(released_install) -> None:
    write_latest(released_install, NOW)
    update_check.reserve(NOW + 100 * DAY)
    assert update_check.due(NOW) is None


def test_late_failure_keeps_a_newer_reservation(released_install) -> None:
    write_latest(released_install, NOW, "4.1.1")
    update_check.reserve(NOW)
    update_check.mark_failure(LATEST, NOW)
    notice = read_notice(released_install)
    assert notice is not None
    assert (notice["version"], notice["last_outcome"]) == ("4.1.1", "success")


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "[]",
        "null",
        '{"version": "4.1.0", "last_outcome": "success"}',
        '{"version": "4.1.0", "last_attempted": "x", "last_outcome": "success"}',
        '{"version": "4.1.0", "last_attempted": NaN, "last_outcome": "success"}',
        '{"version": "4.1.0", "last_attempted": true, "last_outcome": "success"}',
        '{"version": "4.1", "last_attempted": 1800000000, "last_outcome": "success"}',
        '{"version": "4.1.0", "last_attempted": 1800000000, "last_outcome": 1}',
    ],
)
def test_corrupt_notice_record_counts_as_absent(released_install, content) -> None:
    write_latest(released_install, NOW)
    (released_install / "last_notice.json").write_text(content, encoding="utf-8")
    assert update_check.due(NOW) == LATEST


@pytest.mark.parametrize(
    "content",
    ["{", '{"latest": "4.1.0"}', '{"latest": 4, "checked_at": 1, "ok": true}'],
)
def test_corrupt_release_record_announces_nothing(released_install, content) -> None:
    (released_install / "latest_release.json").write_text(content, encoding="utf-8")
    assert update_check.due(NOW) is None


# --- Reservation lock --------------------------------------------------------

_RESERVE_SCRIPT = """
import pathlib, sys
from packaging.version import Version
from chunkhound.utils import update_check
update_check._notifiable_install = lambda: Version("4.0.0")
print("ready", flush=True)
sys.stdin.readline()
print(update_check.reserve(float(sys.argv[2]), pathlib.Path(sys.argv[1])))
"""

_HOLD_SCRIPT = """
import pathlib, sys
from chunkhound.utils import update_check
with update_check._notice_lock(pathlib.Path(sys.argv[1])):
    print("ready", flush=True)
    sys.stdin.readline()
"""


def _start(script: str, *args: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", script, *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


def test_concurrent_processes_announce_once(released_install) -> None:
    write_latest(released_install, NOW)
    workers = [
        _start(_RESERVE_SCRIPT, str(released_install), str(NOW)) for _ in range(4)
    ]
    for worker in workers:
        assert worker.stdout is not None
        assert worker.stdout.readline().strip() == "ready"
    for worker in workers:
        assert worker.stdin is not None
        worker.stdin.write("\n")
        worker.stdin.flush()
    results = [worker.communicate(timeout=30)[0].strip() for worker in workers]
    assert sorted(results) == [LATEST, "None", "None", "None"]


def test_lock_held_by_another_process_gives_up_quickly(released_install) -> None:
    write_latest(released_install, NOW)
    holder = _start(_HOLD_SCRIPT, str(released_install))
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "ready"
        started = time.monotonic()
        assert update_check.reserve(NOW) is None
        # The budget is 100 ms; the rest is room for a loaded machine.
        assert time.monotonic() - started < 1.0
        assert read_notice(released_install) is None
    finally:
        holder.communicate("\n", timeout=30)
    assert update_check.reserve(NOW) == LATEST


def test_threads_announce_once(released_install) -> None:
    write_latest(released_install, NOW)
    barrier = threading.Barrier(8)
    results: list[str | None] = []

    def reserve() -> None:
        barrier.wait()
        results.append(update_check.reserve(NOW))

    threads = [threading.Thread(target=reserve) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count(LATEST) == 1
    assert results.count(None) == 7


def test_other_lock_errors_are_not_retried(released_install, monkeypatch) -> None:
    write_latest(released_install, NOW)
    attempts = []

    def broken(_fd: int) -> None:
        attempts.append(1)
        raise OSError(errno.ENOLCK, "no locks available")

    monkeypatch.setattr(update_check, "_try_lock_file", broken)
    assert update_check.reserve(NOW) is None
    assert len(attempts) == 1
    assert read_notice(released_install) is None


def test_lock_file_is_untouched_when_nothing_is_due(released_install) -> None:
    write_latest(released_install, NOW, "4.0.0")
    assert update_check.reserve(NOW) is None
    assert not (released_install / "last_notice.lock").exists()


def test_nothing_is_announced_when_the_record_cannot_be_written(
    released_install, monkeypatch
) -> None:
    write_latest(released_install, NOW)

    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(update_check, "write_json_atomically", fail)
    assert update_check.reserve(NOW) is None


# --- PyPI --------------------------------------------------------------------


def test_successful_check_is_recorded(fake_pypi, released_install) -> None:
    update_check.fetch_latest(NOW)
    assert read_latest(released_install) == {
        "latest": LATEST,
        "checked_at": NOW,
        "ok": True,
    }


@pytest.mark.parametrize(
    "version", ["4.2.0rc1", "4.2.0.post1", "4.2.0.1", "4.2", "v4.2.0", "", None, 4]
)
def test_only_plain_releases_are_stored(fake_pypi, released_install, version) -> None:
    update_check.fetch_latest(NOW)
    fake_pypi.publish(version)
    update_check.fetch_latest(NOW + DAY)
    assert read_latest(released_install) == {
        "latest": LATEST,
        "checked_at": NOW + DAY,
        "ok": False,
    }


def test_truncated_response_keeps_the_last_version(fake_pypi, released_install) -> None:
    write_latest(released_install, NOW)
    fake_pypi.publish("4.2.0")
    fake_pypi.declared_length = len(fake_pypi.body) + 10
    update_check.fetch_latest(NOW)
    assert read_latest(released_install)["latest"] == LATEST
    assert read_latest(released_install)["ok"] is False


def test_oversized_response_keeps_the_last_version(fake_pypi, released_install) -> None:
    write_latest(released_install, NOW)
    fake_pypi.publish("4.2.0")
    fake_pypi.body = fake_pypi.body.ljust(1_000_001)
    update_check.fetch_latest(NOW)
    assert read_latest(released_install)["latest"] == LATEST


def test_failure_without_a_known_version_announces_nothing(
    fake_pypi, released_install
) -> None:
    fake_pypi.body = b"not json"
    update_check.fetch_latest(NOW)
    assert read_latest(released_install)["latest"] is None
    assert update_check.due(NOW) is None


def test_yanked_release_clears_itself(fake_pypi, released_install) -> None:
    write_latest(released_install, NOW, "4.2.0")
    update_check.fetch_latest(NOW)
    assert read_latest(released_install)["latest"] == LATEST


@pytest.mark.parametrize("ok", [True, False])
def test_check_runs_at_most_once_a_day(fake_pypi, released_install, ok) -> None:
    def record(age: float) -> None:
        (released_install / "latest_release.json").write_text(
            json.dumps({"latest": None, "checked_at": time.time() - age, "ok": ok}),
            encoding="utf-8",
        )

    record(DAY - 60)
    assert update_check.start_background_fetch_if_stale(True) is None
    record(DAY + 1)
    assert update_check.start_background_fetch_if_stale(True) is not None
    update_check.join_fetch(5)
    assert fake_pypi.requests == 1


def test_check_time_in_the_future_is_stale(fake_pypi, released_install) -> None:
    write_latest(released_install, time.time() + DAY)
    assert update_check.start_background_fetch_if_stale(True) is not None
    update_check.join_fetch(5)
    assert read_latest(released_install)["checked_at"] <= time.time()


def test_concurrent_triggers_start_one_check(fake_pypi) -> None:
    fake_pypi.gate.clear()
    barrier = threading.Barrier(8)
    started = []

    def trigger() -> None:
        barrier.wait()
        started.append(update_check.start_background_fetch_if_stale(True))

    threads = [threading.Thread(target=trigger) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    fake_pypi.gate.set()
    update_check.join_fetch(5)
    assert len([thread for thread in started if thread is not None]) == 1
    assert fake_pypi.requests == 1


def test_unwritable_cache_does_not_repeat_the_request(fake_pypi, monkeypatch) -> None:
    def fail(*_args: object) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(update_check, "write_json_atomically", fail)
    assert update_check.start_background_fetch_if_stale(True) is not None
    update_check.join_fetch(5)
    assert update_check.start_background_fetch_if_stale(True) is None
    assert fake_pypi.requests == 1


# --- Texts and release page --------------------------------------------------


def test_texts_are_built_from_the_version_only() -> None:
    assert update_check.prompt_text(LATEST) == PROMPT
    assert update_check.cli_notice_text(LATEST) == CLI_TEXT
    assert update_check.release_url(LATEST) == RELEASE_URL


@pytest.mark.parametrize("version", ["", "4.1", "4.1.0rc1", "4.1.0/../x", "4.1.0\n"])
def test_malformed_version_has_no_text_or_url(version) -> None:
    assert update_check.prompt_text(version) is None
    assert update_check.cli_notice_text(version) is None
    assert update_check.release_url(version) is None


@pytest.fixture
def launched(monkeypatch) -> list[tuple[list[str], dict]]:
    """Every platform-opener launch on Linux with a desktop session."""
    calls: list[tuple[list[str], dict]] = []

    class Process:
        def __init__(self, command: list[str], **options: object) -> None:
            calls.append((command, options))

        def wait(self, timeout: float) -> int:
            calls[-1][1]["timeout"] = timeout
            return 0

    monkeypatch.setattr(update_check.sys, "platform", "linux")
    monkeypatch.setattr(update_check.subprocess, "Popen", Process)
    for name in ("SSH_CONNECTION", "SSH_TTY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    return calls


def test_release_page_opener_stays_off_the_terminal(launched) -> None:
    update_check.open_release_page(LATEST)
    [(command, options)] = launched
    assert command == ["xdg-open", RELEASE_URL]
    assert {options[name] for name in ("stdin", "stdout", "stderr")} == {
        subprocess.DEVNULL
    }
    assert options["start_new_session"] is True
    assert options["timeout"] == 2.0


def test_macos_and_windows_openers(launched, monkeypatch) -> None:
    monkeypatch.delenv("DISPLAY")
    monkeypatch.setattr(update_check.sys, "platform", "darwin")
    update_check.open_release_page(LATEST)
    assert launched[0][0] == ["open", RELEASE_URL]

    started: list[str] = []
    monkeypatch.setattr(update_check.sys, "platform", "win32")
    monkeypatch.setattr(os, "startfile", started.append, raising=False)
    update_check.open_release_page(LATEST)
    assert started == [RELEASE_URL]


@pytest.mark.parametrize(
    ("name", "value"),
    [("DISPLAY", ""), ("SSH_CONNECTION", "1.2.3.4 5 6 7"), ("SSH_TTY", "/dev/pts/0")],
)
def test_no_browser_without_a_desktop_session(
    launched, monkeypatch, name, value
) -> None:
    monkeypatch.setenv(name, value)
    update_check.open_release_page(LATEST)
    assert launched == []


def test_malformed_version_opens_nothing(launched) -> None:
    update_check.open_release_page("4.1.0; rm -rf")
    assert launched == []


@pytest.mark.parametrize(
    "error", [FileNotFoundError(), subprocess.TimeoutExpired("xdg-open", 2)]
)
def test_opener_failure_is_ignored(launched, monkeypatch, error) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(update_check.subprocess, "Popen", fail)
    update_check.open_release_page(LATEST)
