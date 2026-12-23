"""Cross-path consistency: the native scanner vs the matcher's ``should_index``.

Phase 3 of the Rust ignore-matcher migration (wiki "Rust Ignore-Matcher Migration
— Design"). Batch discovery enumerates candidate files with the native scanner
and filters them with the ignore engine; the realtime path asks the matcher
``should_index`` for every event. A file indexed by one path and skipped by the
other is the exact failure this migration exists to prevent, so the two must
agree on every matrix path.

The scanner was rebuilt on the matcher in Phase 5 (for native backends), so the
two now agree on every matrix layout and the former xfails are gone.

Only the Rust matcher exposes ``should_index`` (the Python engine has ``matches``
only), so this suite runs on the two Rust backends.
"""

from __future__ import annotations

import os
from pathlib import Path

from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher
from chunkhound_native import scan_files_with_errors
from tests.ignore._git_oracle import run_git, write_file


def _scan_files_admitted(
    root: Path, backend: str, config_exclude: tuple[str, ...] = ()
) -> set[Path]:
    """Mirror the batch walker: the native scanner on the matcher.

    The backend name selects the matcher's mode, and the native scanner filters
    through ``IgnoreMatcher`` for every backend since the Phase 6 cutover. Pass
    the same config excludes and backend the matcher gets, so the cross-path
    comparison isolates the two *wiring* paths, not config.
    """
    raw, _errors = scan_files_with_errors(
        str(root),
        [],
        exclude_patterns=list(config_exclude) or None,
        include_all=True,
        sources=["gitignore"],
        gitignore_backend=backend,
    )
    return {Path(p).resolve() for p in raw}


def _matcher(
    root: Path, backend: str, config_exclude: tuple[str, ...] = ()
) -> RustIgnoreMatcher:
    return RustIgnoreMatcher(
        root,
        sources=["gitignore"],
        config_exclude=list(config_exclude),
        backend=backend,
    )


def _all_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        out.extend(Path(dirpath) / name for name in filenames)
    return out


def _disagreements(
    root: Path, backend: str, config_exclude: tuple[str, ...] = ()
) -> list[str]:
    """Paths where ``scan_files_with_errors`` membership and ``should_index`` differ."""
    admitted = _scan_files_admitted(root, backend, config_exclude)
    matcher = _matcher(root, backend, config_exclude)
    bad = [
        p.relative_to(root).as_posix()
        for p in _all_files(root)
        if (p.resolve() in admitted) != matcher.should_index(p.resolve())
    ]
    return sorted(bad)


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    assert run_git(["init"], path).returncode == 0
    return path


def test_scan_files_and_should_index_agree_on_plain_gitignore(
    tmp_path: Path, backend: str
) -> None:
    """The common layouts (anchored, negated, nested .gitignore, nested repo) agree."""
    repo = _init_repo(tmp_path / "repo")
    write_file(repo, ".gitignore", "*.log\n!keep.log\nbuild/\n/root.txt\n")
    for rel in (
        "a.log",
        "keep.log",
        "build/x.txt",
        "root.txt",
        "d/root.txt",
        "src/m.py",
    ):
        write_file(repo, rel)
    nested = _init_repo(repo / "vendor" / "lib")
    write_file(nested, "s.log")
    write_file(nested, "s.txt")
    # Only libgit2 mode admits files in a repo below a gitignored ancestor.
    inner = _init_repo(repo / "build" / "deep" / "inner")
    write_file(inner, "app.py")

    assert _disagreements(repo, backend) == []


def test_scan_files_and_should_index_agree_on_config_excludes(
    tmp_path: Path, backend: str
) -> None:
    """Config excludes are passed to both sides, so they agree."""
    repo = _init_repo(tmp_path / "repo")
    write_file(repo, ".gitignore", "*.log\n")
    for rel in ("a.log", "keep.txt", "gen/f.py", "src/m.py"):
        write_file(repo, rel)

    assert _disagreements(repo, backend, config_exclude=("**/gen/**",)) == []

    # From the workspace, /cache/** applies relative to the outer repo in
    # python mode. Its nested repo still admits app.py.
    inner = _init_repo(repo / "cache" / "inner")
    write_file(inner, "app.py")
    assert _disagreements(tmp_path, backend, config_exclude=("/cache/**",)) == []


def test_scan_files_and_should_index_agree_on_a_negated_config_exclude(
    tmp_path: Path, backend: str
) -> None:
    """A negation can admit a file beneath a matching config directory."""
    repo = _init_repo(tmp_path / "repo")
    for rel in ("gen/keep.py", "gen/drop.py", "src/m.py"):
        write_file(repo, rel)

    assert _matcher(repo, backend, ("gen/", "!gen/keep.py")).should_index(
        repo / "gen" / "keep.py"
    )
    assert _disagreements(repo, backend, config_exclude=("gen/", "!gen/keep.py")) == []


def test_scan_files_matches_should_index_for_info_exclude(
    tmp_path: Path, backend: str
) -> None:
    """``.git/info/exclude`` is now honored by ``scan_files_with_errors`` too.

    libgit2 mode reads ``.git/info/exclude`` (the matcher ignores
    ``secret/k.key``); Phase 5 rebuilt ``scan_files_with_errors`` on the matcher, so it
    ignores the file as well and the two agree.
    """
    repo = _init_repo(tmp_path / "repo")
    write_file(repo, ".gitignore", "*.log\n")
    (repo / ".git" / "info" / "exclude").write_text("secret/\n", encoding="utf-8")
    write_file(repo, "secret/k.key")
    write_file(repo, "src/m.py")

    assert _disagreements(repo, backend) == []


def test_scan_files_matches_should_index_for_nonrepo_overlay(
    tmp_path: Path, backend: str
) -> None:
    """The non-repo root-only gitignore overlay is honored by the scanner.

    Python mode honors a workspace-root ``.gitignore`` for non-repo trees (the
    matcher ignores ``a.tmp``); Phase 5 rebuilt the scanner on the matcher, so it
    applies the same root-only overlay gate. libgit2 mode has no overlay, so
    both admit it.
    """
    plain = tmp_path / "plain"
    plain.mkdir()
    write_file(plain, ".gitignore", "*.tmp\n")
    write_file(plain, "a.tmp")
    write_file(plain, "b.txt")

    assert _disagreements(plain, backend) == []


def test_should_index_and_matches_agree(tmp_path: Path, backend: str) -> None:
    """The matcher's two entry points never contradict each other.

    ``should_index`` is the batch/realtime predicate and ``matches`` is the
    richer per-path query; they must return the same verdict for a file.
    """
    repo = _init_repo(tmp_path / "repo")
    write_file(repo, ".gitignore", "*.log\nbuild/\n")
    for rel in ("a.log", "keep.txt", "build/x.txt", "src/m.py"):
        write_file(repo, rel)

    matcher = _matcher(repo, backend)
    for path in _all_files(repo):
        resolved = path.resolve()
        assert matcher.should_index(resolved) == (
            matcher.matches(resolved, is_dir=False) is None
        ), path.relative_to(repo).as_posix()
