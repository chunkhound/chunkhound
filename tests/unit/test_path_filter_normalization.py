"""Unit tests for path filter normalization and LIKE pattern construction.

Tests the pure string-transformation logic of:
  - DuckDBProvider._validate_and_normalize_path_filter()
  - DuckDBProvider._build_path_like_pattern()

No database required — these are pure string functions.
"""

import pytest

from chunkhound.providers.database.duckdb_provider import DuckDBProvider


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


class TestNormalizeClassifiesDirectories:
    """Paths whose final component has no extension (or is a hidden dir) get
    a trailing slash, making them directory patterns in LIKE queries.
    """

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("src", "src/"),
            ("src/lib", "src/lib/"),
            (".github", ".github/"),
            (".github/workflows", ".github/workflows/"),
            (".vscode", ".vscode/"),
            ("/repo_a", "repo_a/"),
            ("repo_a/", "repo_a/"),
        ],
    )
    def test_directory_paths_get_trailing_slash(self, path, expected):
        assert _normalize(path) == expected


class TestNormalizeClassifiesFiles:
    """Paths whose final component has a non-leading dot are treated as files
    (no trailing slash), producing right-anchored LIKE patterns.
    """

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("module.py", "module.py"),
            ("utils.ts", "utils.ts"),
            ("src/main.ts", "src/main.ts"),
            ("Makefile", "Makefile/"),
            ("my.file.tar.gz", "my.file.tar.gz"),
            (".eslintrc.js", ".eslintrc.js"),
            (".eslintrc.json", ".eslintrc.json"),
            (".yamllint.yml", ".yamllint.yml"),
            ("config/.secret.toml", "config/.secret.toml"),
        ],
    )
    def test_file_paths_have_no_trailing_slash(self, path, expected):
        assert _normalize(path) == expected


class TestNormalizeHiddenFilesWithoutExtension:
    """Hidden files WITHOUT an extension (.env, .gitignore) start with a dot
    but have no second dot, so they are conservatively classified as directories.
    This is a documented trade-off: the primary use case is directory scoping,
    and source code indexing rarely targets bare dotfiles.
    """

    @pytest.mark.parametrize(
        "path, expected",
        [
            (".env", ".env/"),
            (".gitignore", ".gitignore/"),
            (".dockerignore", ".dockerignore/"),
        ],
    )
    def test_hidden_dotfiles_classified_as_directories(self, path, expected):
        assert _normalize(path) == expected


class TestNormalizeBackslashes:
    @pytest.mark.parametrize(
        "path, expected",
        [
            ("\\repo\\a", "repo/a/"),
            ("repo\\a/b", "repo/a/b/"),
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


class TestBuildLikeDirectoryPatterns:
    """Directory patterns (trailing /) get wildcards on both sides."""

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("src/", "%/src/%"),
            ("src/lib/", "%/src/lib/%"),
            (".github/", "%/.github/%"),
        ],
    )
    def test_directory_patterns_wildcarded_both_sides(self, path, expected):
        assert _like(path) == expected


class TestBuildLikeFilePatterns:
    """File patterns (no trailing /) are right-anchored to prevent false
    positives like module.py matching module.py.bak.
    """

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("module.py", "%/module.py"),
            ("src/main.ts", "%/src/main.ts"),
            ("my.file.tar.gz", "%/my.file.tar.gz"),
            (".eslintrc.js", "%/.eslintrc.js"),
            ("config/.secret.toml", "%/config/.secret.toml"),
        ],
    )
    def test_file_patterns_right_anchored(self, path, expected):
        assert _like(path) == expected


class TestBuildLikeSpecialChars:
    """Metacharacters in paths are escaped before pattern construction."""

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("scope_name/", "%/scope\\_name/%"),
            ("test%dir/", "%/test\\%dir/%"),
        ],
    )
    def test_metacharacters_are_escaped(self, path, expected):
        assert _like(path) == expected
