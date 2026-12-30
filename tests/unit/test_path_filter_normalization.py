"""Unit tests for path filter normalization and LIKE pattern construction.

Tests the pure string-transformation logic of:
  - DuckDBProvider._validate_and_normalize_path_filter()
  - DuckDBProvider._build_path_like_pattern()

No database required — these are pure string functions.
"""

import pytest

from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.utils.path_filter import path_matches_filter


def _normalize(path: str | None) -> str | None:
    """Shorthand to call the static normalize method."""
    return DuckDBProvider._validate_and_normalize_path_filter(path)


def _like(path: str) -> str:
    """Shorthand to call the static LIKE builder."""
    return DuckDBProvider._build_path_like_pattern(path)


class TestNormalizeNoneOrEmpty:
    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_none_or_blank_returns_none(self, value):
        assert _normalize(value) is None


class TestNormalizeSegments:
    """Only the caller can say whether a path must be a directory."""

    @pytest.mark.parametrize(
        "path",
        [
            "src",
            "src/lib",
            "src/Acme.Core",
            ".github",
            ".github/workflows",
            ".vscode",
            "repo_a/",
            "module.py",
            "utils.ts",
            "src/main.ts",
            "Makefile",
            "my.file.tar.gz",
            ".eslintrc.js",
            ".eslintrc.json",
            ".yamllint.yml",
            "config/.secret.toml",
            ".env",
            ".gitignore",
            ".dockerignore",
        ],
    )
    def test_preserves_segments_and_explicit_trailing_slash(self, path):
        assert _normalize("/" + path) == path


def test_explicit_directory_does_not_match_a_file():
    assert path_matches_filter("src/Makefile", "Makefile")
    assert not path_matches_filter("src/Makefile", "Makefile/")
    assert path_matches_filter("src/Makefile/docs.py", "Makefile/")


class TestNormalizeBackslashes:
    @pytest.mark.parametrize(
        "path, expected",
        [
            ("\\repo\\a", "repo/a"),
            ("repo\\a/b", "repo/a/b"),
        ],
    )
    def test_backslashes_normalized_to_forward_slashes(self, path, expected):
        assert _normalize(path) == expected


class TestNormalizeRejectsDangerous:
    @pytest.mark.parametrize(
        "dangerous",
        [
            "..",
            "~",
            "*",
            "?",
            "[",
            "]",
            "\0",
            "\n",
            "\r",
        ],
    )
    def test_rejects_dangerous_pattern(self, dangerous: str) -> None:
        with pytest.raises(ValueError, match="contains forbidden pattern"):
            _normalize(f"src/{dangerous}/file.py")


class TestBuildLikePatterns:
    @pytest.mark.parametrize(
        "path, expected",
        [
            ("src/", "%/src/_%"),
            ("src/lib/", "%/src/lib/_%"),
            (".github/", "%/.github/_%"),
            ("module.py", "%/module.py/%"),
            ("src/main.ts", "%/src/main.ts/%"),
            ("my.file.tar.gz", "%/my.file.tar.gz/%"),
            (".eslintrc.js", "%/.eslintrc.js/%"),
            ("config/.secret.toml", "%/config/.secret.toml/%"),
            ("src/Acme.Core", "%/src/Acme.Core/%"),
            ("Makefile", "%/Makefile/%"),
        ],
    )
    def test_filter_matches_whole_segments(self, path, expected):
        assert _like(path) == expected


class TestBuildLikeSpecialChars:
    """Metacharacters in paths are escaped before pattern construction."""

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("scope_name/", "%/scope\\_name/_%"),
            ("test%dir/", "%/test\\%dir/_%"),
        ],
    )
    def test_metacharacters_are_escaped(self, path, expected):
        assert _like(path) == expected
