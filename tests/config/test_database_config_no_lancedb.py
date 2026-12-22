"""LanceDB settings are gone from the database configuration surface."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from chunkhound.core.config.database_config import DatabaseConfig
from chunkhound.core.exceptions.core import UnsupportedDatabaseError


def test_lancedb_settings_are_not_configurable(tmp_path: Path) -> None:
    config = DatabaseConfig(path=tmp_path, provider="duckdb")
    assert not hasattr(config, "lancedb_index_type")
    assert not hasattr(config, "lancedb_optimize_fragment_threshold")


def test_non_duckdb_provider_is_rejected_at_construction(tmp_path: Path) -> None:
    with pytest.raises(ValidationError) as excinfo:
        DatabaseConfig(path=tmp_path, provider="lancedb")
    errors = excinfo.value.errors()
    assert len(errors) == 1
    assert errors[0]["type"] == "value_error"
    assert isinstance(errors[0]["ctx"]["error"], UnsupportedDatabaseError)


def test_lancedb_environment_settings_are_not_read(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CHUNKHOUND_DATABASE__LANCEDB_INDEX_TYPE", "ivf_rq")
    monkeypatch.setenv(
        "CHUNKHOUND_DATABASE__LANCEDB_OPTIMIZE_FRAGMENT_THRESHOLD", "11"
    )
    with pytest.warns(UserWarning, match="Legacy LanceDB environment"):
        env = DatabaseConfig.load_from_env()
    assert "lancedb_index_type" not in env
    assert "lancedb_optimize_fragment_threshold" not in env
