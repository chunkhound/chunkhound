"""Tests for chunkhound.utils.stdio_lines.

The Windows-polling tests below exercise this contract:
`iter_stdin_lines()`'s Windows branch yields complete lines and cancels
promptly without waiting for stdin EOF.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from types import SimpleNamespace

import pytest

import chunkhound.utils.stdio_lines as stdio_lines_module
from chunkhound.utils.stdio_lines import iter_stdin_lines, write_stdout_line


@pytest.mark.asyncio
async def test_iter_stdin_lines_windows_forwards_json_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [b"not-json\n", b'{"method":"initialize"}\n', b""]

    stdin = SimpleNamespace(buffer=SimpleNamespace(fileno=lambda: 123))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(stdio_lines_module, "_windows_stdin_handle", lambda _fd: 456)
    monkeypatch.setattr(
        stdio_lines_module,
        "_windows_pipe_bytes_available",
        lambda _handle: len(chunks[0]) if chunks[0] else None,
    )
    monkeypatch.setattr(
        stdio_lines_module.os,
        "read",
        lambda _fd, _size: chunks.pop(0),
    )

    async def _collect() -> list[bytes]:
        lines = []
        async for line in iter_stdin_lines():
            lines.append(line)
        return lines

    lines = await asyncio.wait_for(_collect(), timeout=1.0)

    assert lines == [b"not-json\n", b'{"method":"initialize"}\n']


@pytest.mark.asyncio
async def test_iter_stdin_lines_windows_cancellation_does_not_wait_for_stdin_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked_pipe = asyncio.Event()

    stdin = SimpleNamespace(buffer=SimpleNamespace(fileno=lambda: 123))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(stdio_lines_module, "_windows_stdin_handle", lambda _fd: 456)

    def no_data(_handle: int) -> int:
        checked_pipe.set()
        return 0

    monkeypatch.setattr(stdio_lines_module, "_windows_pipe_bytes_available", no_data)

    async def _consume() -> None:
        async for _line in iter_stdin_lines():
            pass

    task = asyncio.create_task(_consume())
    await asyncio.wait_for(checked_pipe.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1.0)


@pytest.mark.skipif(sys.platform == "win32", reason="Unix pipe reader")
@pytest.mark.asyncio
async def test_iter_stdin_lines_unix_reads_line_longer_than_64_kib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # asyncio.StreamReader's default 64 KiB limit made readline() raise
    # ValueError on a larger JSON-RPC request, ending the MCP session.
    line = b'{"jsonrpc":"2.0","id":1,"params":{"query":"' + b"x" * 200_000 + b'"}}\n'
    read_fd, write_fd = os.pipe()
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=os.fdopen(read_fd, "rb")))

    def _write() -> None:
        # Write from a thread: the line is larger than the OS pipe buffer.
        try:
            with os.fdopen(write_fd, "wb") as stdin_writer:
                stdin_writer.write(line)
        except BrokenPipeError:
            pass  # the reader gave up early; its error is what the test reports

    async def _collect() -> list[bytes]:
        return [received async for received in iter_stdin_lines()]

    writer = threading.Thread(target=_write)
    writer.start()
    try:
        lines = await asyncio.wait_for(_collect(), timeout=10.0)
    finally:
        # Join off the loop so the reader's transport can close the pipe.
        await asyncio.to_thread(writer.join, 10.0)

    assert lines == [line]


def test_write_stdout_line_writes_and_flushes(monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[bytes] = []
    flushed = False

    class _FakeBuffer:
        def write(self, data: bytes) -> None:
            written.append(data)

        def flush(self) -> None:
            nonlocal flushed
            flushed = True

    # sys.stdout.buffer is a read-only property on the real TextIOWrapper
    # (confirmed: `sys.stdout.buffer = x` raises AttributeError even outside
    # pytest) -- replace the whole sys.stdout object instead of its attribute.
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(buffer=_FakeBuffer()))

    write_stdout_line(b'{"ok":true}\n')

    assert written == [b'{"ok":true}\n']
    assert flushed is True


@pytest.mark.asyncio
async def test_iter_json_frames_skips_undecodable_and_non_object_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = [b"not-json\n", b"\xff\xfe\n", b"[1, 2]\n", b'{"id": 1}\n']

    async def fake_lines():
        for line in lines:
            yield line

    monkeypatch.setattr(stdio_lines_module, "iter_stdin_lines", fake_lines)

    frames = [f async for f in stdio_lines_module.iter_json_frames()]

    assert frames == [{"id": 1}]
