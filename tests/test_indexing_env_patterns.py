"""Comma-separated include/exclude patterns from the environment."""

from chunkhound.core.config.indexing_config import IndexingConfig


def test_env_patterns_ignore_spaces_around_commas(monkeypatch):
    monkeypatch.setenv("CHUNKHOUND_INDEXING__INCLUDE", "**/*.py, **/*.ts ,")
    monkeypatch.setenv(
        "CHUNKHOUND_INDEXING__EXCLUDE", "**/generated/**, **/fixtures/**"
    )

    overrides = IndexingConfig.load_from_env()

    assert overrides["include"] == ["**/*.py", "**/*.ts"]
    assert overrides["exclude"] == ["**/generated/**", "**/fixtures/**"]
