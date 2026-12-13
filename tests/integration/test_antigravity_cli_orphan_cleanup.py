"""Integration proof that Antigravity CLI calls do not leak child processes."""

import asyncio
import os
import sys
import textwrap
import time
from pathlib import Path

import psutil
import pytest

from chunkhound.providers.llm.antigravity_cli_provider import AntigravityCLIProvider

pytestmark = pytest.mark.integration

_CHILD_SLEEP = (
    "import signal, time; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
)


async def _wait_for_pid_file(path: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return int(text)
        await asyncio.sleep(0.05)
    raise AssertionError(f"child pid file was not written: {path}")


async def _wait_until_pid_gone(pid: int, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid):
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"child process {pid} survived cleanup")


async def _assert_reaped(pid: int) -> None:
    try:
        await _wait_until_pid_gone(pid)
    finally:
        if psutil.pid_exists(pid):
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass


def _write_fake_agy(
    directory: Path, child_pid_file: Path, *, exits_cleanly: bool
) -> Path:
    """Write a fake ``agy`` that backgrounds a SIGTERM-ignoring child.

    ``exits_cleanly`` detaches the child's stdio, prints a response, and exits 0
    so ``communicate()`` sees EOF instead of blocking on the 60s child; the
    cancellation variant keeps inherited stdio and stays alive.
    """
    if exits_cleanly:
        popen_stdio = (
            "stdin=subprocess.DEVNULL, "
            "stdout=subprocess.DEVNULL, "
            "stderr=subprocess.DEVNULL"
        )
        epilogue = (
            'sys.stdout.write("Antigravity OK response")\n'
            "sys.stdout.flush()\n"
            "sys.exit(0)\n"
        )
    else:
        popen_stdio = ""
        epilogue = "time.sleep(60)\n"

    body = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import subprocess
        import sys
        import time

        child = subprocess.Popen(
            [sys.executable, "-c", "{_CHILD_SLEEP}"],
            {popen_stdio}
        )
        with open("{child_pid_file.as_posix()}", "w", encoding="utf-8") as handle:
            handle.write(str(child.pid))
            handle.flush()
        """
    )

    fake_agy = directory / "agy"
    fake_agy.write_text(body + epilogue, encoding="utf-8")
    fake_agy.chmod(0o755)
    return fake_agy


@pytest.mark.skipif(sys.platform == "win32", reason="Unix process-group proof")
@pytest.mark.asyncio
async def test_antigravity_orphan_child_terminated_after_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    child_pid_file = tmp_path / "child.pid"
    _write_fake_agy(tmp_path, child_pid_file, exits_cleanly=False)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")

    provider = AntigravityCLIProvider(model="gemini-3.5-flash", timeout=30)
    task = asyncio.create_task(provider.complete("prompt"))
    child_pid = await _wait_for_pid_file(child_pid_file)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await _assert_reaped(child_pid)


@pytest.mark.skipif(sys.platform == "win32", reason="Unix process-group proof")
@pytest.mark.asyncio
async def test_antigravity_orphan_child_terminated_after_clean_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A clean ``returncode == 0`` must not skip process-group reaping.

    The fake agy backgrounds a detached child, prints a response, and exits 0;
    the provider call succeeds, yet the orphan still has to die.
    """
    child_pid_file = tmp_path / "child_clean.pid"
    _write_fake_agy(tmp_path, child_pid_file, exits_cleanly=True)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")

    provider = AntigravityCLIProvider(model="gemini-3.5-flash", timeout=30)
    response = await provider.complete("prompt")
    assert response.content

    child_pid = await _wait_for_pid_file(child_pid_file)
    await _assert_reaped(child_pid)
