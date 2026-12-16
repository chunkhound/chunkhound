"""Real Windows process-tree cleanup test for the Antigravity CLI provider.

The Unix proof lives in ``test_antigravity_cli_orphan_cleanup.py``. Windows
cleanup goes through ``taskkill /T``, which a mocked ``subprocess.run`` cannot
prove, so this test spawns a real fake ``agy.cmd`` plus a grandchild process.
"""

import asyncio
import contextlib
import os
import sys
import time
from pathlib import Path

import psutil
import pytest

from chunkhound.providers.llm.antigravity_cli_provider import AntigravityCLIProvider

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="Windows process-tree proof"
)

_TIMEOUT = 10


def _write_fake_agy(tmp_path: Path) -> Path:
    """Create a fake ``agy.cmd`` that reports its grandchild, then blocks.

    The pid is written *before* stdin is read so the test can observe the live
    grandchild while the provider is still waiting on the CLI, instead of racing
    the timeout.
    """
    pid_file = tmp_path / "grandchild.pid"
    script = tmp_path / "fake_agy.py"
    script.write_text(
        "import subprocess\n"
        "import sys\n"
        "import time\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen(\n"
        "    [sys.executable, '-c', 'import time; time.sleep(300)'],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        f"Path({str(pid_file)!r}).write_text(str(child.pid))\n"
        "sys.stdin.read()\n"
        "time.sleep(300)\n",
        encoding="utf-8",
    )
    shim = tmp_path / "agy.cmd"
    shim.write_text(
        f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n',
        encoding="utf-8",
    )
    return pid_file


def _read_pid(path: Path, timeout: float = 10.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return int(text)
        time.sleep(0.05)
    raise AssertionError(f"{path} was not written by the fake agy")


@pytest.mark.asyncio
async def test_antigravity_windows_timeout_kills_grandchild(tmp_path, monkeypatch):
    """A timed-out run must not leave the CLI's descendant processes behind."""
    pid_file = _write_fake_agy(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))

    provider = AntigravityCLIProvider(model="gemini-3.5-flash", timeout=_TIMEOUT)
    task = asyncio.create_task(provider.complete("hi", timeout=_TIMEOUT))
    grandchild_pid = None
    try:
        # Deterministic ordering: the grandchild exists and is alive before the
        # provider times out, without depending on scheduler luck.
        grandchild_pid = await asyncio.to_thread(_read_pid, pid_file, 8)
        assert psutil.pid_exists(grandchild_pid)

        with pytest.raises(RuntimeError, match=f"timed out after {_TIMEOUT}s"):
            await task

        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and psutil.pid_exists(grandchild_pid):
            await asyncio.sleep(0.1)
        assert not psutil.pid_exists(grandchild_pid)
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, RuntimeError):
                await task
        if grandchild_pid is not None:
            try:
                psutil.Process(grandchild_pid).kill()
            except psutil.Error:
                pass
