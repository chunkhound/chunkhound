"""Async polling helpers for process-cleanup integration tests."""

import asyncio
import time
from pathlib import Path

import psutil


async def wait_for_pid_file(path: Path, timeout: float = 5.0) -> int:
    """Wait until a fake CLI has written its child's pid to ``path``."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return int(text)
        await asyncio.sleep(0.05)
    raise AssertionError(f"child pid file was not written: {path}")


async def wait_until_pid_gone(pid: int, timeout: float = 8.0) -> None:
    """Wait until ``pid`` no longer exists, i.e. cleanup reaped the orphan."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid):
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"child process {pid} survived cancellation cleanup")
