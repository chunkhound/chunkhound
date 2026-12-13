"""Cross-path consistency: native ``scan_files`` vs the matcher's ``should_index``.

Phase 3 of the Rust ignore-matcher migration (wiki "Rust Ignore-Matcher Migration
— Design"). Batch discovery enumerates candidate files with the native
``scan_files`` walker and filters them with the ignore engine; the realtime path
asks the matcher ``should_index`` for every event. A file indexed by one path and
skipped by the other is the exact failure this migration exists to prevent, so
the two must agree on every matrix path.

``scan_files`` is **not** rebuilt on the matcher until Phase 5, so today it does
its own (simpler) gitignore walk. Where the two cannot yet agree, the divergence
is a strict, named xfail that records the concrete difference and points at the
fix. Once Phase 5 rebuilds ``scan_files`` on the matcher, those xfails flip to
XPASS and must be removed.

Only the Rust matcher exposes ``should_index`` (the Python engine has ``matches``
only), so this suite runs on the two Rust backends.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from chunkhound.utils.file_patterns import _fnmatch_to_gitignore
from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher
from chunkhound_native import scan_files
from tests.ignore._backends import RUST_BACKENDS
from tests.ignore._git_oracle import run_git, write_file


def _native_backend(name: str) -> str:
    """Map a test backend name to the native mode the wrapper expects."""
    return "libgit2" if name == "rust-libgit2" else "python"


def _scan_files_admitted(root: Path, config_exclude: tuple[str, ...] = ()) -> set[Path]:
    """Mirror the batch walker: native ``scan_files`` with the config excludes.

    Production passes the config excludes to ``scan_files`` as gitignore
    patterns (``file_patterns``), so the cross-path comparison must too; passing
    none would manufacture a config-exclude disagreement that never happens.
    """
    patterns = [_fnmatch_to_gitignore(p) for p in config_exclude] or None
    raw = scan_files(str(root), [], exclude_patterns=patterns, include_all=True)
    return {Path(p).resolve() for p in raw}


def _matcher(
    root: Path, backend: str, config_exclude: tuple[str, ...] = ()
) -> RustIgnoreMatcher:
    return RustIgnoreMatcher(
        root,
        sources=["gitignore"],
        chignore_file=".chignore",
        config_exclude=list(config_exclude),
        backend=_native_backend(backend),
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
    """Paths where ``scan_files`` membership and ``should_index`` differ."""
    admitted = _scan_files_admitted(root, config_exclude)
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


@pytest.mark.parametrize("backend", RUST_BACKENDS)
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

    assert _disagreements(repo, backend) == []


@pytest.mark.parametrize("backend", RUST_BACKENDS)
def test_scan_files_and_should_index_agree_on_config_excludes(
    tmp_path: Path, backend: str
) -> None:
    """Config excludes are passed to both sides, so they agree."""
    repo = _init_repo(tmp_path / "repo")
    write_file(repo, ".gitignore", "*.log\n")
    for rel in ("a.log", "keep.txt", "gen/f.py", "src/m.py"):
        write_file(repo, rel)

    assert _disagreements(repo, backend, config_exclude=("**/gen/**",)) == []


@pytest.mark.parametrize("backend", RUST_BACKENDS)
def test_scan_files_matches_should_index_for_info_exclude(
    tmp_path: Path, backend: str, request: pytest.FixtureRequest
) -> None:
    """``.git/info/exclude`` is a known scan_files gap in libgit2 mode.

    libgit2 mode reads ``.git/info/exclude`` (the matcher ignores ``secret/k.key``);
    the native ``scan_files`` walker does not read it, so it keeps the file. Phase
    5 rebuilds ``scan_files`` on the matcher and closes this.
    """
    repo = _init_repo(tmp_path / "repo")
    write_file(repo, ".gitignore", "*.log\n")
    (repo / ".git" / "info" / "exclude").write_text("secret/\n", encoding="utf-8")
    write_file(repo, "secret/k.key")
    write_file(repo, "src/m.py")

    if backend == "rust-libgit2":
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "scan_files does not read .git/info/exclude, but libgit2-mode "
                    "should_index does: it keeps secret/k.key while the matcher "
                    "ignores it (scan_files is rebuilt on the matcher in Phase 5)"
                ),
            )
        )
    assert _disagreements(repo, backend) == []


@pytest.mark.parametrize("backend", RUST_BACKENDS)
def test_scan_files_matches_should_index_for_nonrepo_overlay(
    tmp_path: Path, backend: str, request: pytest.FixtureRequest
) -> None:
    """The non-repo root-only gitignore overlay is a known scan_files gap.

    Python mode honors a workspace-root ``.gitignore`` for non-repo trees (the
    matcher ignores ``a.tmp``); ``scan_files`` applies ``.gitignore`` the same way
    but does not implement the root-only overlay gate, so it keeps the file.
    libgit2 mode has no overlay, so both admit it.
    """
    plain = tmp_path / "plain"
    plain.mkdir()
    write_file(plain, ".gitignore", "*.tmp\n")
    write_file(plain, "a.tmp")
    write_file(plain, "b.txt")

    if backend == "rust":
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "scan_files does not apply the non-repo root-only gitignore "
                    "overlay, but python-mode should_index does: it keeps a.tmp "
                    "while the matcher ignores it (Phase 5 rebuilds scan_files)"
                ),
            )
        )
    assert _disagreements(plain, backend) == []


@pytest.mark.parametrize("backend", RUST_BACKENDS)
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
