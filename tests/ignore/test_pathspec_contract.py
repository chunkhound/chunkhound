"""ChunkHound reads pathspec's compiled patterns to decide re-includes as git does.

pathspec has no upper version bound. If its pattern objects change shape, the
rules degrade to pathspec's own matching (no pruning, no git-exact re-includes)
and log a warning. These tests use the installed pathspec, so they guard
whichever version is installed (0.12 and 1.x spell a pattern's regex
differently). The first checks the git-exact directory decisions read from the
compiled patterns; the second checks that a plain file pattern leaves ignored
directories pruned.
"""

from __future__ import annotations

from pathlib import Path

from pathspec import PathSpec
from pathspec.patterns.gitwildmatch import GitWildMatchPattern

from chunkhound.utils.gitignore_rules import _spec_excludes_dir, _spec_rules

# git ignores dir/keep.py (a file under an excluded directory cannot be
# re-included) and contents/sub/x.py (!contents/sub/ re-includes only the
# directory); pathspec alone re-includes both.
_GITIGNORE_LINES = ["dir/", "!dir/keep.py", "contents/**", "!contents/sub/"]


def test_spec_rules_read_the_installed_pathspec() -> None:
    spec = PathSpec.from_lines(GitWildMatchPattern, _GITIGNORE_LINES)
    rules = _spec_rules(spec)

    # If pathspec's compiled patterns changed shape, _spec_rules degrades and
    # directories are never pruned; a failure here means the contract drifted.
    assert rules.degraded is False, "pathspec's compiled patterns changed shape"

    # `dir/` excludes the directory itself, so git never re-includes anything
    # beneath it (not even via `!dir/keep.py`): the subtree can be pruned.
    assert _spec_excludes_dir(rules, "dir") is True

    # `contents/**` covers the directory's contents, but `!contents/sub/`
    # re-includes a directory below it, so git keeps walking `contents` and
    # decides each file on its own.
    assert _spec_excludes_dir(rules, "contents") is False
    assert _spec_excludes_dir(rules, "contents/sub") is False


def test_a_plain_file_pattern_keeps_ignored_directories_pruned(tmp_path: Path) -> None:
    """A .gitignore that names a file (Thumbs.db) beside node_modules/.

    The file pattern must not stop the ``node_modules/`` directory pattern from
    pruning: the walk skips node_modules while every other file is decided on
    its own. A config ``**/dist/**`` exclude covers all contents, so the
    matcher can prune that directory too when there are no negations.
    """
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    (root / ".gitignore").write_text(
        "Thumbs.db\n*.log\nnode_modules/\n", encoding="utf-8"
    )
    from chunkhound.utils.ignore_engine import build_repo_aware_ignore_engine

    engine = build_repo_aware_ignore_engine(
        root, ["gitignore"], ["**/dist/**", "generated/** "]
    )

    assert engine.matches(root / "node_modules", is_dir=True) is not None
    assert engine.matches(root / "pkg" / "node_modules", is_dir=True) is not None
    assert engine.matches(root / "web" / "dist", is_dir=True) is not None
    assert engine.matches(root / "generated", is_dir=True) is not None
    assert engine.matches(root / "web" / "dist" / "bundle.js", is_dir=False) is not None
    assert engine.matches(root / "src", is_dir=True) is None
    assert engine.matches(root / "src" / "Thumbs.db", is_dir=False) is not None
    assert engine.matches(root / "src" / "debug.log", is_dir=False) is not None
    assert engine.matches(root / "src" / "app.py", is_dir=False) is None
