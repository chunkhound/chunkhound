"""Tests for the dev-only shadow comparison (Phase 3, Rust ignore-matcher migration).

The shadow hook runs the Python ignore engine and the native matcher over the
same tree and reports every disagreement. These tests cover the env gate, the
no-disagreement case, and that a real known gap is actually detected — so the
tool cannot silently report "all clear" when the two implementations differ.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from chunkhound.utils import ignore_shadow
from chunkhound.utils.ignore_shadow import SHADOW_ENV, compare_tree, shadow_enabled
from tests.ignore._git_oracle import run_git, write_file


def test_shadow_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SHADOW_ENV, raising=False)
    assert shadow_enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", "TRUE"])
def test_shadow_enabled_by_truthy_value(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(SHADOW_ENV, value)
    assert shadow_enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", ""])
def test_shadow_disabled_by_falsey_value(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(SHADOW_ENV, value)
    assert shadow_enabled() is False


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    assert run_git(["init"], path).returncode == 0
    return path


def test_compare_tree_reports_no_disagreement_on_plain_layout(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    write_file(repo, ".gitignore", "*.log\nbuild/\n")
    for rel in ("a.log", "keep.txt", "build/x.txt", "src/m.py"):
        write_file(repo, rel)

    report = compare_tree(repo, backend="python")

    assert report.compared > 0
    assert report.agrees, [d.describe() for d in report.disagreements]


def test_compare_tree_detects_known_libgit2_gap(tmp_path: Path) -> None:
    """The libgit2 ``!keep.log`` re-include gap must show up as a disagreement.

    Python's libgit2 evaluator re-ignores ``sub/keep.log`` (a known Python bug,
    Phase 1 xfail item 1); the native matcher matches git and admits it. A shadow
    tool that missed this would be worthless, so assert it is found.
    """
    repo = _init_repo(tmp_path / "repo")
    write_file(repo, ".gitignore", "*.log\n")
    write_file(repo, "sub/.gitignore", "!keep.log\n")
    write_file(repo, "sub/keep.log")
    write_file(repo, "sub/other.log")

    report = compare_tree(repo, backend="libgit2")

    found = {d.relpath: d for d in report.disagreements}
    assert "sub/keep.log" in found, [d.describe() for d in report.disagreements]
    assert found["sub/keep.log"].python_ignored is True
    assert found["sub/keep.log"].rust_ignored is False


def test_compare_tree_can_raise_on_disagreement(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    write_file(repo, ".gitignore", "*.log\n")
    write_file(repo, "sub/.gitignore", "!keep.log\n")
    write_file(repo, "sub/keep.log")

    with pytest.raises(AssertionError, match="sub/keep.log"):
        compare_tree(repo, backend="libgit2", raise_on_disagreement=True)


def test_import_is_inert_without_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Importing the module never touches the environment or builds engines."""
    monkeypatch.delenv(SHADOW_ENV, raising=False)
    assert ignore_shadow.shadow_enabled() is False
