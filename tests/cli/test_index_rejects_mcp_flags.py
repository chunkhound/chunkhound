"""`index` must reject MCP server flags, and `mcp` must keep accepting them.

Those flags were accepted by `index` and silently ignored. Removing them is a
user-visible break, so this protects the rejection and the changelog entry that
announces it.
"""

import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]

MCP_ONLY_FLAGS = [
    ["--transport", "http"],
    ["--host", "127.0.0.1"],
    ["--port", "9000"],
    ["--auth-token", "token"],
    ["--cors"],
    ["--stdio"],
    ["--show-setup"],
]


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["uv", "run", "--no-sync", "chunkhound", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("flag", MCP_ONLY_FLAGS, ids=lambda f: f[0])
def test_index_rejects_mcp_server_flag(flag: list[str]) -> None:
    proc = _run(["index", ".", *flag])
    assert proc.returncode == 2, proc.stderr
    assert "unrecognized arguments" in proc.stderr


def test_mcp_still_accepts_its_server_flags() -> None:
    proc = _run(["mcp", "--help"])
    assert proc.returncode == 0, proc.stderr
    for flag in ("--transport", "--port", "--auth-token", "--cors"):
        assert flag in proc.stdout, flag


def test_changelog_announces_the_index_break() -> None:
    """The announcement survives the entry moving out of [Unreleased].

    Cutting a release moves its entries from [Unreleased] into the versioned
    section above it, so read every release-notes bullet rather than only the
    unreleased ones.
    """
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    release_notes = changelog.split("\n## [")[1:]
    entries = [
        line
        for section in release_notes
        for line in section.splitlines()
        if line.startswith("- ")
    ]
    assert any(
        "`chunkhound index` no longer accepts the MCP server flags" in entry
        for entry in entries
    )
