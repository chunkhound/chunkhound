from __future__ import annotations

import subprocess

import pytest


def _run(cmd: list[str], timeout: int = 20) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["uv", "run", *cmd], text=True, capture_output=True, timeout=timeout
    )


@pytest.mark.parametrize("command", ["search", "research"])
def test_help_explains_path_filter_scope(command: str) -> None:
    proc = _run(["chunkhound", command, "--help"])
    assert proc.returncode == 0, proc.stderr
    help_text = " ".join(proc.stdout.split())
    assert "--path-filter" in help_text
    assert "Match whole path segments" in help_text
    assert "anywhere in the path" in help_text
    assert "must match the end" in help_text
