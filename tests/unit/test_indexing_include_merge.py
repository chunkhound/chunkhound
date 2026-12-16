"""Contract tests for include-pattern merging.

A user-supplied ``include`` list extends (rather than replaces) the default
pattern set: defaults first, user patterns appended, deduplicated. This is a
user-facing contract: ``--include "*.proto"`` must not silently drop support
for every other indexed language.
"""
import argparse

from chunkhound.core.config.indexing_config import (
    IndexingConfig,
    _get_default_include_patterns,
)


class TestMergeWithDefaults:
    def test_defaults_preserved_when_no_user_include(self):
        config = IndexingConfig()
        assert config.include == _get_default_include_patterns()

    def test_user_include_extends_defaults(self):
        config = IndexingConfig(include=["*.py"])
        defaults = list(_get_default_include_patterns())
        assert config.include[: len(defaults)] == defaults
        assert "*.py" in config.include
        assert len(config.include) == len(defaults) + 1

    def test_merge_deduplicates_patterns_already_in_defaults(self):
        # "**/*.py" is already a default pattern -> must not be duplicated.
        config = IndexingConfig(include=["**/*.py", "docs/**/*.md"])
        assert config.include.count("**/*.py") == 1
        assert config.include.count("docs/**/*.md") == 1

    def test_merge_deduplicates_duplicate_user_patterns(self):
        config = IndexingConfig(include=["*.py", "*.py"])
        assert config.include.count("*.py") == 1

    def test_empty_user_list_falls_back_to_defaults(self):
        config = IndexingConfig(include=[])
        assert config.include == _get_default_include_patterns()

    def test_defaults_stay_first_user_extras_appended(self):
        defaults = list(_get_default_include_patterns())
        config = IndexingConfig(include=["extra/**/*.special"])
        assert config.include[: len(defaults)] == defaults
        assert config.include[len(defaults) :] == ["extra/**/*.special"]


class TestMergeComposesWithUnknownFiles:
    def test_wildcard_injection_after_merge(self):
        config = IndexingConfig(index_unknown_files=True, include=["*.proto"])
        defaults = list(_get_default_include_patterns())
        assert config.include[: len(defaults)] == defaults
        assert "*.proto" in config.include
        assert "**/*" in config.include
        # Injection must not duplicate anything: **/* appears once and the
        # merge is still deduplicated after the wildcard is appended.
        assert config.include.count("**/*") == 1
        assert config.include.count("**/*.py") == 1  # already in defaults
        assert len(config.include) == len(defaults) + 2  # *.proto + **/*

    def test_merge_is_idempotent_under_revalidation(self):
        merged = IndexingConfig(include=["*.proto"]).include
        again = IndexingConfig.model_validate({"include": merged})
        assert again.include == merged


class TestEntryPoints:
    def test_cli_include_merges_on_construction(self):
        parser = argparse.ArgumentParser()
        IndexingConfig.add_cli_arguments(parser)
        args = parser.parse_args(["--include", "*.rs"])
        config = IndexingConfig(**IndexingConfig.extract_cli_overrides(args))
        defaults = list(_get_default_include_patterns())
        assert config.include[: len(defaults)] == defaults
        assert "*.rs" in config.include

    def test_env_include_merges_on_construction(self, monkeypatch):
        monkeypatch.setenv("CHUNKHOUND_INDEXING__INCLUDE", "*.go")
        config = IndexingConfig(**IndexingConfig.load_from_env())
        defaults = list(_get_default_include_patterns())
        assert config.include[: len(defaults)] == defaults
        assert "*.go" in config.include