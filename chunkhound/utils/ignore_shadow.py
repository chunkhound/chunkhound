"""Dev-only shadow comparison between the Python ignore engine and the native matcher.

Phase 3 tool for the Rust ignore-matcher migration (see the wiki page
"Rust Ignore-Matcher Migration — Design"). It runs BOTH implementations over the
same tree and reports every path where they disagree, so gaps the test matrix
does not cover can be found on real repositories.

This module is development-only:

* Nothing in production imports it. Phases 4-5 switch the realtime and batch
  paths onto the native matcher; this hook is deleted before that switchover
  merges (the design explicitly rejects keeping it as a release escape hatch).
* It is inert unless the environment variable ``CHUNKHOUND_IGNORE_SHADOW`` is
  set to a truthy value: importing the module costs nothing at runtime, and
  :func:`compare_tree` refuses to run (raises ``RuntimeError``) while the flag
  is off.

Usage::

    CHUNKHOUND_IGNORE_SHADOW=1 python -c "from pathlib import Path; \
        from chunkhound.utils.ignore_shadow import compare_tree; \
        print(compare_tree(Path('.')))"
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from chunkhound.utils.ignore_engine import RepoAwareIgnoreEvaluator
    from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher

#: Environment variable that turns the shadow comparison on.
SHADOW_ENV = "CHUNKHOUND_IGNORE_SHADOW"

_FALSEY = ("", "0", "false", "no", "off")


def shadow_enabled() -> bool:
    """True when the shadow comparison is switched on via the environment."""
    return os.environ.get(SHADOW_ENV, "").strip().lower() not in _FALSEY


@dataclass(frozen=True)
class Disagreement:
    """One path where the two implementations disagree about being ignored."""

    relpath: str
    is_dir: bool
    python_ignored: bool
    rust_ignored: bool

    def describe(self) -> str:
        return (
            f"{self.relpath}{'/' if self.is_dir else ''}: "
            f"python={'ignore' if self.python_ignored else 'keep'} "
            f"rust={'ignore' if self.rust_ignored else 'keep'}"
        )


@dataclass
class ShadowReport:
    """Result of one shadow comparison over a tree."""

    root: Path
    backend: str
    compared: int = 0
    disagreements: list[Disagreement] = field(default_factory=list)

    @property
    def agrees(self) -> bool:
        return not self.disagreements

    def summary(self) -> str:
        return (
            f"ignore shadow: backend={self.backend} root={self.root} "
            f"compared={self.compared} disagreements={len(self.disagreements)}"
        )


def _iter_entries(root: Path) -> Iterator[tuple[Path, bool]]:
    """Yield ``(path, is_dir)`` for every entry under ``root``, skipping ``.git``."""
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        # Never descend into git metadata: it is neither indexed nor matched.
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in dirnames:
            yield base / name, True
        for name in filenames:
            yield base / name, False


def _python_engine(
    root: Path,
    sources: list[str],
    chignore_file: str,
    config_exclude: list[str],
    backend: str,
    workspace_root_only_gitignore: bool | None,
) -> RepoAwareIgnoreEvaluator:
    from chunkhound.utils.ignore_engine import build_repo_aware_ignore_engine

    return build_repo_aware_ignore_engine(
        root,
        sources=sources,
        chignore_file=chignore_file,
        config_exclude=config_exclude,
        backend=backend,
        workspace_root_only_gitignore=workspace_root_only_gitignore,
    )


def _rust_engine(
    root: Path,
    sources: list[str],
    chignore_file: str,
    config_exclude: list[str],
    backend: str,
    workspace_root_only_gitignore: bool | None,
) -> RustIgnoreMatcher:
    from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher

    # The native matcher speaks the two Python mode names, not the test names.
    native_backend = "libgit2" if backend in ("libgit2", "rust-libgit2") else "python"
    return RustIgnoreMatcher(
        root,
        sources=sources,
        chignore_file=chignore_file,
        config_exclude=config_exclude,
        backend=native_backend,
        workspace_root_only_gitignore=workspace_root_only_gitignore,
    )


def compare_tree(
    root: Path,
    *,
    backend: str = "python",
    sources: Iterable[str] = ("gitignore",),
    chignore_file: str = ".chignore",
    config_exclude: Iterable[str] = (),
    workspace_root_only_gitignore: bool | None = None,
    raise_on_disagreement: bool = False,
) -> ShadowReport:
    """Compare the Python engine and the native matcher over every entry in ``root``.

    ``backend`` is a Python-mode name (``python`` or ``libgit2``). The report
    lists one :class:`Disagreement` per path where the two implementations
    differ, which is what a developer reads to decide whether the difference is
    a Rust bug to fix or a known Python bug to document.

    Raises :class:`RuntimeError` unless ``CHUNKHOUND_IGNORE_SHADOW`` is truthy.
    This is the module's one entry point, so the flag genuinely gates the hook
    instead of being decorative.
    """
    if not shadow_enabled():
        raise RuntimeError(
            f"{SHADOW_ENV} is not set to a truthy value; the shadow comparison "
            f"is off. Set {SHADOW_ENV}=1 to enable it."
        )
    root = Path(root).resolve()
    src = list(sources)
    cfg = list(config_exclude)
    py_eng = _python_engine(
        root, src, chignore_file, cfg, backend, workspace_root_only_gitignore
    )
    rust_eng = _rust_engine(
        root, src, chignore_file, cfg, backend, workspace_root_only_gitignore
    )

    report = ShadowReport(root=root, backend=backend)
    for path, is_dir in _iter_entries(root):
        report.compared += 1
        py_ignored = py_eng.matches(path, is_dir=is_dir) is not None
        rust_ignored = rust_eng.matches(path, is_dir=is_dir) is not None
        if py_ignored != rust_ignored:
            report.disagreements.append(
                Disagreement(
                    relpath=path.relative_to(root).as_posix(),
                    is_dir=is_dir,
                    python_ignored=py_ignored,
                    rust_ignored=rust_ignored,
                )
            )

    if report.disagreements:
        for d in report.disagreements:
            logger.warning("ignore shadow disagreement: {}", d.describe())
        if raise_on_disagreement:
            first = report.disagreements[0].describe()
            raise AssertionError(f"{report.summary()}: first disagreement {first}")
    return report
