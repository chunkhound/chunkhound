"""Real Windows process-tree cleanup test for the Antigravity CLI provider.

The Unix proof lives in ``test_antigravity_cli_orphan_cleanup.py``. Windows
cleanup goes through ``taskkill /T``, which a mocked ``subprocess.run`` cannot
prove, so this test spawns a real fake ``agy.cmd`` plus a grandchild process.
"""

import asyncio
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


def _write_fake_agy(tmp_path: Path) -> Path:
    """Create a fake ``agy.cmd`` that starts a long-lived grandchild."""
    pid_file = tmp_path / "grandchild.pid"
    script = tmp_path / "fake_agy.py"
    script.write_text(
        "import subprocess\n"
        "import sys\n"
        "import time\n"
        "from pathlib import Path\n"
        "sys.stdin.read()\n"
        "child = subprocess.Popen([\n"
        "    sys.executable, '-c', 'import time; time.sleep(300)'\n"
        "])\n"
        f"Path({str(pid_file)!r}).write_text(str(child.pid))\n"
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
    monkeypatch.setenv(
        "PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", "")
    )

    provider = AntigravityCLIProvider(model="gemini-3.5-flash", timeout=3)
    grandchild_pid = None
    try:
        with pytest.raises(RuntimeError, match="timed out after 3s"):
            await provider.complete("hi", timeout=3)

        grandchild_pid = _read_pid(pid_file)

        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and psutil.pid_exists(grandchild_pid):
            await asyncio.sleep(0.1)
        assert not psutil.pid_exists(grandchild_pid)
    finally:
        if grandchild_pid is not None:
            try:
                psutil.Process(grandchild_pid).kill()
            except psutil.Error:
                pass
