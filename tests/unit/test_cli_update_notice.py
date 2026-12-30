"""Contract tests for the new-version notice of the CLI, through async_main()."""

import sys
import time
from types import SimpleNamespace
from typing import Any

import pytest

from chunkhound.api.cli import main as cli_main
from chunkhound.api.cli.commands import mcp as mcp_module
from chunkhound.api.cli.commands import search as search_module
from chunkhound.api.cli.parsers import create_parser
from chunkhound.daemon.discovery import DaemonDiscovery
from chunkhound.utils import update_check
from tests.helpers.update_check import CLI_TEXT, read_latest, read_notice, write_latest

pytestmark = pytest.mark.usefixtures("isolated_mcp_mode")


@pytest.fixture
def run(monkeypatch, tmp_path, released_install):
    """Run one CLI command whose body prints ``results`` to both streams."""

    async def _run(
        command: str = "search",
        *,
        tty: bool = True,
        enabled: bool = True,
        body: Any = None,
        **args: Any,
    ) -> None:
        namespace = SimpleNamespace(command=command, verbose=False, **args)
        parser = SimpleNamespace(parse_args=lambda: namespace)
        config = SimpleNamespace(
            target_dir=tmp_path, update_check=SimpleNamespace(enabled=enabled)
        )

        async def validated_config(*_args: object) -> tuple[Any, list[str]]:
            return config, []

        async def print_results(*_args: object) -> None:
            print("results")
            print("results", file=sys.stderr)

        monkeypatch.setattr(cli_main, "create_parser", lambda: parser)
        monkeypatch.setattr(cli_main, "setup_logging", lambda _verbose: None)
        monkeypatch.setattr(cli_main, "create_validated_config", validated_config)
        for module, name in ((search_module, "search"), (mcp_module, "mcp")):
            monkeypatch.setattr(module, f"{name}_command", body or print_results)
        monkeypatch.setattr(sys.stderr, "isatty", lambda: tty, raising=False)
        await cli_main.async_main()

    return _run


async def test_notice_is_a_block_before_the_results(
    run, released_install, capsys
) -> None:
    write_latest(released_install, time.time())
    await run()
    captured = capsys.readouterr()
    assert captured.err == f"\n{CLI_TEXT}\n\nresults\n"
    assert captured.out == "results\n"

    await run()
    captured = capsys.readouterr()
    assert captured.err == "results\n"
    assert captured.out == "results\n"


@pytest.mark.parametrize(
    "options",
    [
        {"tty": False},
        {"enabled": False},
        {"json": True},
        {"output_format": "json"},
        {"command": "mcp"},
    ],
)
async def test_no_notice(run, released_install, capsys, options) -> None:
    write_latest(released_install, time.time())
    await run(**options)
    assert capsys.readouterr().err == "results\n"
    assert read_notice(released_install) is None


async def test_no_notice_in_ci(run, released_install, capsys, monkeypatch) -> None:
    monkeypatch.setenv("CI", "true")
    write_latest(released_install, time.time())
    await run()
    assert capsys.readouterr().err == "results\n"


async def test_mcp_notice_suppresses_the_cli_notice(
    run, released_install, capsys
) -> None:
    write_latest(released_install, time.time())
    update_check.reserve()
    await run()
    assert capsys.readouterr().err == "results\n"


async def test_terminal_run_waits_for_the_check_it_started(
    run, released_install, fake_pypi
) -> None:
    fake_pypi.gate.clear()

    async def body(*_args: object) -> None:
        fake_pypi.gate.set()

    await run(body=body)
    assert read_latest(released_install)["ok"] is True


async def test_exit_wait_is_capped(run, fake_pypi, monkeypatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr(update_check, "join_fetch", waits.append)
    fake_pypi.gate.clear()
    await run()
    assert waits == [2.0]


async def test_failing_command_keeps_its_exit_code(run, fake_pypi) -> None:
    async def body(*_args: object) -> None:
        sys.exit(3)

    with pytest.raises(SystemExit) as exit_info:
        await run(body=body)
    assert exit_info.value.code == 3
    assert fake_pypi.requests == 1


@pytest.mark.parametrize(
    ("options", "requests"),
    [({"tty": False}, 1), ({"json": True}, 1), ({"command": "mcp"}, 0)],
)
async def test_no_exit_wait_without_a_terminal_reader(
    run, fake_pypi, monkeypatch, options, requests
) -> None:
    join_fetch = update_check.join_fetch
    waits: list[float] = []
    monkeypatch.setattr(update_check, "join_fetch", waits.append)
    await run(**options)
    assert waits == []
    join_fetch(5)
    assert fake_pypi.requests == requests


async def test_no_exit_wait_when_the_record_is_fresh(
    run, released_install, monkeypatch
) -> None:
    write_latest(released_install, time.time(), "4.0.0")
    waits: list[float] = []
    monkeypatch.setattr(update_check, "join_fetch", waits.append)
    await run()
    assert waits == []


async def test_notice_error_never_breaks_the_command(
    run, released_install, capsys, monkeypatch
) -> None:
    def fail() -> None:
        raise RuntimeError("bug")

    write_latest(released_install, time.time())
    monkeypatch.setattr(update_check, "reserve", fail)
    await run()
    assert capsys.readouterr().out == "results\n"


@pytest.mark.parametrize(
    "argv",
    [["index"], ["search", "x"], ["research", "x"], ["websearch", "x"], ["mcp"]]
    + [["fetchurl", "https://example.com"], ["calibrate"], ["auth", "status"]],
)
def test_flag_is_accepted_by_every_command(argv) -> None:
    assert create_parser().parse_args([*argv, "--no-update-check"]).no_update_check
    assert not create_parser().parse_args(argv).no_update_check


def test_flag_reaches_a_daemon_started_by_the_proxy(tmp_path) -> None:
    args = create_parser().parse_args(["mcp", str(tmp_path), "--no-update-check"])
    forwarded = DaemonDiscovery(tmp_path)._build_forwarded_args(args)
    assert "--no-update-check" in forwarded
