"""Any non-DuckDB provider is rejected with one explicit message."""

import pytest
from pydantic import ValidationError

from chunkhound.core.config.config import Config

MESSAGE_FRAGMENT = "Unsupported database provider 'lancedb'"


def test_config_file_provider_is_rejected(tmp_path):
    with pytest.raises(ValidationError) as excinfo:
        Config(target_dir=tmp_path, database={"provider": "lancedb"})
    assert MESSAGE_FRAGMENT in str(excinfo.value)
    assert "supports only DuckDB" in str(excinfo.value)
    assert "Delete the existing .lancedb index directory" in str(excinfo.value)


def test_environment_provider_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("CHUNKHOUND_DATABASE__PROVIDER", "lancedb")
    with pytest.raises(ValidationError) as excinfo:
        Config(target_dir=tmp_path)
    assert MESSAGE_FRAGMENT in str(excinfo.value)


def test_unknown_legacy_lancedb_knobs_are_ignored(tmp_path):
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


def test_unknown_legacy_lancedb_env_vars_warn(monkeypatch):
    """Removed LanceDB env vars warn instead of being silently dropped."""
    from chunkhound.core.config.database_config import DatabaseConfig

    monkeypatch.setenv("CHUNKHOUND_DATABASE__LANCEDB_INDEX_TYPE", "ivf_rq")
    with pytest.warns(UserWarning, match="Legacy LanceDB environment"):
        env = DatabaseConfig.load_from_env()
    assert "lancedb_index_type" not in env


def test_duckdb_is_accepted(tmp_path):
    config = Config(target_dir=tmp_path, database={"provider": "duckdb"})
    assert config.database.provider == "duckdb"


def test_non_lancedb_provider_message_is_generic(tmp_path):
    """A typo like 'postgres' must not blame LanceDB or mention .lancedb."""
    with pytest.raises(ValidationError) as excinfo:
        Config(target_dir=tmp_path, database={"provider": "postgres"})
    message = str(excinfo.value)
    assert "Unsupported database provider 'postgres'" in message
    assert "LanceDB support was removed" not in message
    assert ".lancedb" not in message


def test_cli_flag_reaches_the_validator(tmp_path):
    """parse_args must not reject the value; DatabaseConfig must."""
    import argparse

    from chunkhound.core.config.database_config import DatabaseConfig

    parser = argparse.ArgumentParser()
    DatabaseConfig.add_cli_arguments(parser)
    args = parser.parse_args(
        ["--database-provider", "lancedb", "--db", str(tmp_path)]
    )
    assert args.database_provider == "lancedb"

    with pytest.raises(ValidationError) as excinfo:
        Config(target_dir=tmp_path, database={"provider": args.database_provider})
    assert MESSAGE_FRAGMENT in str(excinfo.value)
