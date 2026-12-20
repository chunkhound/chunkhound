"""Direct tests for ``terminate_cli_process`` against real processes.

The helper is the shared teardown for every CLI provider, so the process-group
branches run against real subprocesses instead of mocked ``os.killpg`` calls: a
fake leader CLI spawns a long-lived descendant and reports its pid. Two narrow
patches remain because they encode safety invariants that a real signal would
violate: never signal the caller's own group (``pgid <= 1``) and never signal a
reaped Windows pid.
"""

import asyncio
import os
import signal
import sys
import textwrap
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import psutil
import pytest

from chunkhound.providers.llm.base_cli_provider import terminate_cli_process

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX process-group proof"
)

_DESCENDANT_SLEEP = "import time; time.sleep(60)"


def _write_leader_script(directory: Path, *, exits_after_spawn: bool) -> Path:
    """Fake CLI: spawn a detached 60s descendant, report its pid, then linger."""
    body = textwrap.dedent(
        f"""\
        import subprocess
        import sys
        import time
        from pathlib import Path

        pid_file = Path(sys.argv[1])
        descendant = subprocess.Popen(
            [sys.executable, "-c", "{_DESCENDANT_SLEEP}"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        pid_file.write_text(str(descendant.pid))
        """
    )
    if exits_after_spawn:
        body += "sys.exit(0)\n"
    else:
        body += "time.sleep(300)\n"

    script = directory / "fake_leader.py"
    script.write_text(body, encoding="utf-8")
    return script


async def _spawn_leader(
    script: Path, pid_file: Path, *, detached: bool = True
) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable,
        str(script),
        str(pid_file),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=detached,
    )


async def _read_pid_file(path: Path, timeout: float = 10.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            text = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            text = ""
        if text:
            return int(text)
        await asyncio.sleep(0.02)
    raise AssertionError(f"pid file was not written: {path}")


def _is_gone(pid: int) -> bool:
    """True when the process is gone or merely an unreaped zombie.

    ``pid_exists`` reports zombies as alive; a zombie cannot run or write, so
    cleanup assertions treat it as gone.
    """
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return True


async def _wait_until_gone(pid: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _is_gone(pid):
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"process {pid} survived cleanup")


def _assert_alive(pid: int) -> None:
    assert not _is_gone(pid), f"process {pid} died unexpectedly"


def _force_kill(pid: int | None) -> None:
    if pid is None:
        return
    try:
        psutil.Process(pid).kill()
    except psutil.NoSuchProcess:
        pass


def _force_kill_group(pgid: int | None) -> None:
    if pgid is None:
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


@pytest.mark.asyncio
async def test_without_pgid_kills_only_the_direct_child(tmp_path: Path):
    """Without a captured group only the leader dies; descendants survive."""
    pid_file = tmp_path / "descendant.pid"
    script = _write_leader_script(tmp_path, exits_after_spawn=False)
    leader = await _spawn_leader(script, pid_file)
    descendant_pid: int | None = None
    try:
        descendant_pid = await _read_pid_file(pid_file)
        _assert_alive(descendant_pid)
        # The premise: the descendant inherits the leader's new session group.
        assert os.getpgid(descendant_pid) == leader.pid

        await terminate_cli_process(leader)

        assert leader.returncode is not None
        _assert_alive(descendant_pid)
    finally:
        _force_kill_group(leader.pid)
        _force_kill(descendant_pid)


@pytest.mark.asyncio
async def test_pgid_kills_leader_and_descendants(tmp_path: Path):
    """An explicit group id takes the leader and its descendants down."""
    pid_file = tmp_path / "descendant.pid"
    script = _write_leader_script(tmp_path, exits_after_spawn=False)
    leader = await _spawn_leader(script, pid_file)
    descendant_pid: int | None = None
    try:
        descendant_pid = await _read_pid_file(pid_file)
        _assert_alive(descendant_pid)

        await terminate_cli_process(leader, pgid=leader.pid)

        assert leader.returncode is not None
        await _wait_until_gone(descendant_pid)
    finally:
        _force_kill_group(leader.pid)
        _force_kill(descendant_pid)


@pytest.mark.asyncio
async def test_reap_orphans_after_clean_exit(tmp_path: Path):
    """A leader that already exited 0 still gets its group reaped."""
    pid_file = tmp_path / "descendant.pid"
    script = _write_leader_script(tmp_path, exits_after_spawn=True)
    leader = await _spawn_leader(script, pid_file)
    descendant_pid: int | None = None
    try:
        descendant_pid = await _read_pid_file(pid_file)
        await leader.wait()
        assert leader.returncode == 0
        _assert_alive(descendant_pid)

        await terminate_cli_process(
            leader, pgid=leader.pid, reap_orphans_after_exit=True
        )

        await _wait_until_gone(descendant_pid)
    finally:
        _force_kill_group(leader.pid)
        _force_kill(descendant_pid)


@pytest.mark.asyncio
async def test_orphans_survive_when_reaping_is_disabled(tmp_path: Path):
    """The default post-exit early return leaves detached descendants alone."""
    pid_file = tmp_path / "descendant.pid"
    script = _write_leader_script(tmp_path, exits_after_spawn=True)
    leader = await _spawn_leader(script, pid_file)
    descendant_pid: int | None = None
    try:
        descendant_pid = await _read_pid_file(pid_file)
        await leader.wait()
        assert leader.returncode == 0

        await terminate_cli_process(leader, pgid=leader.pid)

        await asyncio.sleep(0.2)
        _assert_alive(descendant_pid)
    finally:
        _force_kill_group(leader.pid)
        _force_kill(descendant_pid)


@pytest.mark.asyncio
@pytest.mark.parametrize("pgid", [0, 1])
async def test_pgid_at_or_below_one_never_signals_the_group(tmp_path: Path, pgid: int):
    """The guard kills the direct child without touching pgid 0/1."""
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import time; time.sleep(60)",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        with patch("chunkhound.providers.llm.base_cli_provider.os.killpg") as killpg:
            await terminate_cli_process(child, pgid=pgid)

        killpg.assert_not_called()
        await asyncio.wait_for(child.wait(), timeout=5)
        assert child.returncode is not None
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()


@pytest.mark.asyncio
async def test_windows_reaped_pid_is_not_signalled():
    """A reaped pid may be reused, so Windows cleanup must stop early."""
    process = MagicMock()
    process.pid = 4242
    process.returncode = 0

    with (
        patch("sys.platform", "win32"),
        patch(
            "chunkhound.providers.llm.base_cli_provider.kill_windows_process_tree"
        ) as taskkill,
    ):
        await terminate_cli_process(process)

    taskkill.assert_not_called()
    process.kill.assert_not_called()
    process.wait.assert_not_called()
