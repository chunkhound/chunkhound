"""Config contracts for the index_unknown_files feature (issue #277).

The Python bulk-index path is gone, but these remain user-facing config
contracts: flag-off must not widen discovery, flag-on must inject the
wildcard (appending to, not replacing, a custom include), and the CLI flag,
env var and JSON key must all set the same field. The parse-time split for
unknown files is covered separately by
``tests/contracts/test_rust_index_unknown_files.py`` and
``tests/unit/test_process_file_skip_tokens.py``.
"""

from __future__ import annotations

import argparse

import pytest

from chunkhound.core.config.indexing_config import IndexingConfig


class TestDefaultBehaviourPreserved:
    """Flag-off: discovery is not widened."""

    def test_wildcard_not_in_default_include(self) -> None:
        config = IndexingConfig()
        assert "**/*" not in config.include


class TestIndexUnknownFilesFlag:
    """Flag-on: the wildcard is injected, append-only, from every entry point."""

    def test_wildcard_injected_when_flag_on(self) -> None:
        config = IndexingConfig(index_unknown_files=True)
        assert "**/*" in config.include

    def test_wildcard_appended_to_custom_include(self) -> None:
        config = IndexingConfig(index_unknown_files=True, include=["**/*.py"])
        assert "**/*" in config.include
        assert "**/*.py" in config.include

    def test_cli_flag_sets_index_unknown_files(self) -> None:
        parser = argparse.ArgumentParser()
        IndexingConfig.add_cli_arguments(parser)
        args = parser.parse_args(["--index-unknown-files"])
        assert args.index_unknown_files is True

    def test_env_var_sets_index_unknown_files(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CHUNKHOUND_INDEXING__INDEX_UNKNOWN_FILES", "true")
        overrides = IndexingConfig.load_from_env()
        assert overrides.get("index_unknown_files") is True

    def test_json_config_sets_index_unknown_files(self) -> None:
        config = IndexingConfig.model_validate({"index_unknown_files": True})
        assert config.index_unknown_files is True
