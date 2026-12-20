"""Any non-DuckDB provider is rejected with one explicit message.

The rejection is exercised through the real CLI entry point, so these fail if
argparse rejects the stale value as an ``invalid choice``, if a surface drops
the override, or if ``Config`` wraps the message in a pydantic dump.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from chunkhound.core.config.config import Config

ROOT = Path(__file__).resolve().parents[2]
MESSAGE_FRAGMENT = "Unsupported database provider 'lancedb'"
REMOVAL_FRAGMENT = "Delete the existing .lancedb index directory"


def _run_cli(
    project: Path, *args: str, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("CHUNKHOUND_", "OPENAI_", "VOYAGE_"))
    }
    env.update(
        CHUNKHOUND_GLOBAL_CONFIG_FILE=str(project / "global.json"),
        CHUNKHOUND_NO_RICH="1",
        CHUNKHOUND_NO_PROMPTS="1",
    )
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "chunkhound.api.cli.main", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _assert_rejected(proc: subprocess.CompletedProcess[str]) -> None:
    combined = proc.stdout + proc.stderr
    assert proc.returncode != 0, combined
    assert MESSAGE_FRAGMENT in combined, combined
    assert REMOVAL_FRAGMENT in combined, combined
    assert "invalid choice" not in combined, combined
    assert "Traceback" not in combined, combined


@pytest.mark.parametrize("command", ["index", "mcp"])
def test_cli_flag_rejects_lancedb(tmp_path: Path, command: str) -> None:
    project = tmp_path / "project"
    project.mkdir()
    proc = _run_cli(project, command, str(project), "--database-provider", "lancedb")
    _assert_rejected(proc)


def test_config_file_provider_is_rejected(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / ".chunkhound.json").write_text(
        json.dumps({"database": {"provider": "lancedb"}}), encoding="utf-8"
    )
    proc = _run_cli(project, "index", str(project))
    _assert_rejected(proc)


def test_environment_provider_is_rejected(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    proc = _run_cli(
        project,
        "index",
        str(project),
        extra_env={"CHUNKHOUND_DATABASE__PROVIDER": "lancedb"},
    )
    _assert_rejected(proc)


def test_duckdb_is_accepted(tmp_path: Path) -> None:
    config = Config(target_dir=tmp_path, database={"provider": "duckdb"})
    assert config.database.provider == "duckdb"


def test_non_lancedb_provider_message_is_generic(tmp_path: Path) -> None:
    """A typo like 'postgres' must not blame LanceDB or mention .lancedb."""
    with pytest.raises(ValidationError) as excinfo:
        Config(target_dir=tmp_path, database={"provider": "postgres"})
    message = str(excinfo.value)
    assert "Unsupported database provider 'postgres'" in message
    assert "LanceDB support was removed" not in message
    assert ".lancedb" not in message


def test_unknown_legacy_lancedb_knobs_are_ignored(tmp_path: Path) -> None:
    """A stale config keeps working when the provider itself is DuckDB, but warns."""
    with pytest.warns(UserWarning, match="Legacy LanceDB settings"):
        config = Config(
            target_dir=tmp_path,
            database={
                "provider": "duckdb",
                "lancedb_index_type": "ivf_rq",
                "lancedb_optimize_fragment_threshold": 11,
            },
        )
    assert config.database.provider == "duckdb"


def test_unknown_legacy_lancedb_env_vars_warn(monkeypatch) -> None:
    """Removed LanceDB env vars warn instead of being silently dropped."""
    from chunkhound.core.config.database_config import DatabaseConfig

    monkeypatch.setenv("CHUNKHOUND_DATABASE__LANCEDB_INDEX_TYPE", "ivf_rq")
    with pytest.warns(UserWarning, match="Legacy LanceDB environment"):
        env = DatabaseConfig.load_from_env()
    assert "lancedb_index_type" not in env
