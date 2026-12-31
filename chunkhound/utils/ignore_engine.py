"""Repo-root detection and gitwildmatch helpers for the native ignore matcher.

After the Phase 6 cutover the Python ignore engine (``IgnoreEngine``,
``RepoAwareIgnoreEvaluator``, ``RepoAwareLibgit2Evaluator`` and their
``build_ignore_engine`` factory) is gone: every ``gitignore_backend`` name is
served by the native ``IgnoreMatcher`` (see ``rust_ignore_matcher.py``). What
remains here is the repo-root detector (``detect_repo_roots``) used by the
indexing coordinator and the CLI, plus the small gitwildmatch helpers the
detector needs to prune ignored directories, and the native factory
(``build_repo_aware_ignore_engine`` / ``..._from_roots``).
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from chunkhound.utils.gitignore_rules import (
    _spec_excludes_dir,
    _spec_rules,
    _SpecRules,
)

if TYPE_CHECKING:
    from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher

try:
    from pathspec import PathSpec
    from pathspec.patterns.gitwildmatch import GitWildMatchPattern
except Exception:  # pragma: no cover - import error surfaced at runtime
    PathSpec = None  # type: ignore
    GitWildMatchPattern = None  # type: ignore


@dataclass
class MatchInfo:
    matched: bool
    source: Path | None = None
    pattern: str | None = None


# A transformed .gitignore line: the root-relative pattern, and whether the
# .gitignore wrote it as a directory pattern ("foo/", emitted as "foo/**").
_GitignoreLine = tuple[str, bool]


@dataclass(frozen=True)
class _GitignorePruneState:
    patterns: tuple[_GitignoreLine, ...]
    spec: PathSpec | None
    rules: _SpecRules | None = None


def _empty_gitignore_prune_state() -> _GitignorePruneState:
    return _GitignorePruneState(patterns=(), spec=None)


def _compile_gitwildmatch(patterns: Iterable[str]) -> PathSpec:
    if PathSpec is None or GitWildMatchPattern is None:
        raise RuntimeError(
            "pathspec is required for repo-root detection; please add "
            "dependency 'pathspec'"
        )
    return PathSpec.from_lines(GitWildMatchPattern, patterns)


def _compile_gitignore_lines(
    lines: Sequence[_GitignoreLine],
) -> tuple[PathSpec, _SpecRules]:
    """Compile transformed .gitignore lines, keeping which were dir patterns."""
    spec = _compile_gitwildmatch([pattern for pattern, _dir_only in lines])
    return spec, _spec_rules(spec, [dir_only for _pattern, dir_only in lines])


def global_gitignore_excludes() -> list[str]:
    """Global gitignore patterns that are safe in a flat exclude list.

    Negations are dropped because a flat list cannot invert, and so are
    catch-all wildcards, which would exclude everything without them.
    """
    catch_all = ("*", "**/*", "**/**", "**")
    patterns = []
    for pattern in _collect_global_gitignore_patterns():
        if pattern in catch_all:
            logger.debug(f"Skipping overly broad global gitignore pattern: {pattern}")
        elif not pattern.startswith("!"):
            patterns.append(pattern)
    return patterns


def _collect_global_gitignore_patterns() -> list[str]:
    """Collect patterns from the global gitignore file.

    Reads core.excludesFile from git config or checks default locations.
    Global patterns apply at any directory level (no transformation needed).
    """
    from chunkhound.utils.git_safe import get_global_excludes_file

    global_file = get_global_excludes_file()
    if not global_file:
        return []

    try:
        lines = global_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception as e:
        logger.debug(f"Failed to read global gitignore {global_file}: {e}")
        return []

    patterns: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # Global patterns match anywhere, so prefix with **/ if not already anchored
        if line.startswith("/"):
            # Anchored to root - keep as is (rare in global gitignore)
            patterns.append(line)
        elif line.startswith("**/") or line.startswith("!"):
            # Already has recursive prefix or is negation
            patterns.append(line)
        else:
            # Make pattern match anywhere in tree
            patterns.append(f"**/{line}")
    return patterns


def _read_transformed_gitignore_patterns(
    root: Path, dir_path: Path
) -> list[_GitignoreLine]:
    """Load a directory's .gitignore and transform it to root-relative patterns."""
    gi = dir_path / ".gitignore"
    if not gi.exists():
        return []

    try:
        lines = gi.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []

    try:
        rel_from_root = dir_path.relative_to(root)
    except ValueError:
        return []
    dir_rel = "." if str(rel_from_root) == "." else rel_from_root.as_posix()

    out: list[_GitignoreLine] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        out.extend(_transform_gitignore_line(dir_rel, line))
    return out


def _extend_gitignore_prune_state(
    root: Path,
    dir_path: Path,
    parent_state: _GitignorePruneState | None,
) -> _GitignorePruneState | None:
    """Build prune state for a directory from inherited + local .gitignore rules."""
    base_state = parent_state or _empty_gitignore_prune_state()
    inherited = base_state.patterns

    local_patterns = _read_transformed_gitignore_patterns(root, dir_path)
    if not local_patterns:
        return base_state

    combined = inherited + tuple(local_patterns)
    spec, rules = _compile_gitignore_lines(combined)
    return _GitignorePruneState(patterns=combined, spec=spec, rules=rules)


def _detect_repo_roots(
    root: Path,
    pre_exclude_spec: PathSpec | None = None,
    *,
    prune_ignored_gitfile_roots: bool = False,
    workspace_root_only_gitignore: bool = False,
) -> list[Path]:
    """Detect Git repository roots under root by looking for .git dir or file.

    Prunes excluded subtrees using pre_exclude_spec (e.g., node_modules) and,
    when enabled, prunes directories ignored by the active repo's .gitignore
    rules or the workspace-root non-repo overlay while preserving direct child
    repo boundaries.
    """
    roots: list[Path] = []
    root = root.resolve()
    ignored_cache: dict[tuple[str, str], bool] = {}
    gitignore_state_by_dir: dict[Path, _GitignorePruneState | None] = {}

    git_available = False
    git_check_ignored_fn = None
    if prune_ignored_gitfile_roots:
        try:
            git_available = shutil.which("git") is not None
        except Exception as e:
            git_available = False
            logger.debug(
                "Worktree ignore pruning: failed to check git availability: {}",
                e,
            )
        if git_available:
            try:
                from chunkhound.utils.git_safe import (
                    git_check_ignored as _git_check_ignored,
                )

                git_check_ignored_fn = _git_check_ignored
            except Exception as e:
                git_check_ignored_fn = None
                logger.debug(
                    "Worktree ignore pruning: failed to import git_check_ignored: {}",
                    e,
                )
        if (
            (root / ".git").is_dir()
            or (root / ".git").is_file()
            or workspace_root_only_gitignore
        ):
            gitignore_state_by_dir[root] = _extend_gitignore_prune_state(
                root,
                root,
                None,
            )
    for dirpath, dirnames, filenames in os.walk(root, topdown=True):
        dpath = Path(dirpath)
        dpath_resolved = dpath.resolve()
        current_gitignore_state = gitignore_state_by_dir.get(dpath_resolved)

        # Prune excluded dirs
        if pre_exclude_spec is not None:
            rel_base = "." if dpath == root else dpath.relative_to(root).as_posix()
            to_remove = []
            for dn in dirnames:
                child = dn if rel_base == "." else f"{rel_base}/{dn}"
                if pre_exclude_spec.match_file(child) or pre_exclude_spec.match_file(
                    child + "/"
                ):
                    to_remove.append(dn)
            for dn in to_remove:
                dirnames.remove(dn)

        # When gitignore is an active ignore source, avoid descending into
        # gitignored directories during repo-root detection. This closes the
        # gap where backend selection scans large ignored trees before actual
        # file discovery starts.
        if (
            current_gitignore_state is not None
            and current_gitignore_state.spec is not None
        ):
            rel_base = "." if dpath == root else dpath.relative_to(root).as_posix()
            to_remove = []
            for dn in dirnames:
                child_path = dpath / dn
                child_resolved = child_path.resolve()
                # Preserve direct child repo / worktree boundaries even when
                # the parent repo ignores the directory name.
                if (child_resolved / ".git").is_dir() or (
                    child_resolved / ".git"
                ).is_file():
                    continue
                child = dn if rel_base == "." else f"{rel_base}/{dn}"
                if current_gitignore_state.rules is not None and _spec_excludes_dir(
                    current_gitignore_state.rules, child
                ):
                    to_remove.append(dn)
            for dn in to_remove:
                dirnames.remove(dn)

        # Propagate gitignore prune state to directories that remain after
        # pruning. Repo boundaries start a fresh state from that repository's
        # own .gitignore lineage so parent rules do not leak into nested repos.
        if prune_ignored_gitfile_roots:
            for dn in dirnames:
                child_logical_path = dpath / dn
                if child_logical_path.is_symlink():
                    continue
                child_resolved = child_logical_path.resolve()
                child_is_repo = (child_resolved / ".git").is_dir() or (
                    child_resolved / ".git"
                ).is_file()
                if child_is_repo:
                    gitignore_state_by_dir[
                        child_resolved
                    ] = _extend_gitignore_prune_state(
                        root,
                        child_logical_path,
                        None,
                    )
                elif current_gitignore_state is not None:
                    gitignore_state_by_dir[
                        child_resolved
                    ] = _extend_gitignore_prune_state(
                        root,
                        child_logical_path,
                        current_gitignore_state,
                    )

        # Repo root if .git dir exists or .git file exists (worktree/submodule)
        git_dir = (dpath / ".git").is_dir()
        git_file = (dpath / ".git").is_file()
        if git_dir or git_file:
            if git_dir:
                # Full nested repos remain strict boundaries: do not consult parent
                # ignore rules here (by design; see repo boundary tests).
                roots.append(dpath)
                continue

            # `.git` file (linked worktree/submodule): optional guard. When enabled,
            # if this repo root directory is ignored by an ancestor repo's gitignore
            # rules, do NOT treat it as a boundary.
            if (
                not prune_ignored_gitfile_roots
                or (not git_available)
                or git_check_ignored_fn is None
            ):
                roots.append(dpath)
                continue

            # This avoids surprising discovery behavior when a parent repo ignores
            # a subtree (e.g. `.gitignored/`) that contains linked worktrees.
            parent: Path | None = None
            for rr in sorted(roots, key=lambda p: len(p.as_posix()), reverse=True):
                try:
                    dpath.resolve().relative_to(rr.resolve())
                    parent = rr
                    break
                except (ValueError, OSError):
                    continue

            if parent is not None:
                try:
                    try:
                        rel = dpath.resolve().relative_to(parent.resolve()).as_posix()
                    except (ValueError, OSError):
                        rel = ""
                    if rel:
                        try:
                            parent_key = str(parent.resolve())
                        except OSError:
                            parent_key = str(parent)
                        key = (parent_key, rel)
                        ign = ignored_cache.get(key)
                        if ign is None:
                            ign = git_check_ignored_fn(
                                repo_root=parent,
                                rel_path=rel,
                                timeout_s=5.0,
                                on_error=lambda e,
                                _dpath=dpath,
                                _parent=parent: logger.debug(
                                    "Worktree ignore pruning: git check failed "
                                    "for {} (parent={}): {}",
                                    _dpath,
                                    _parent,
                                    e,
                                ),
                            )
                            ignored_cache[key] = ign
                        if ign:
                            # Prune traversal below this directory as well.
                            dirnames[:] = []
                            continue
                except Exception as e:
                    logger.debug(
                        "Worktree ignore pruning: unexpected failure for {} "
                        "(parent={}): {}",
                        dpath,
                        parent,
                        e,
                    )

            roots.append(dpath)
    # Sort deepest first for nearest-ancestor selection convenience later
    roots.sort(key=lambda p: len(p.as_posix()))
    return roots


def _transform_gitignore_line(dir_rel: str, line: str) -> list[_GitignoreLine]:
    """Transform a .gitignore pattern from a directory into root-relative patterns.

    Handles negation (!), anchored (/), and directory-only (trailing /) forms by
    emitting patterns that constrain the match to the originating subtree.
    Each pattern comes with whether it was a directory pattern: "foo/" is
    emitted as "foo/**", which matches the same files, and the flag lets
    directory decisions tell it from a "foo/**" the .gitignore wrote.
    """
    neg = False
    if line.startswith("!"):
        neg = True
        line = line[1:]

    # Directory-only patterns (ending with '/')
    is_dir_pat = line.endswith("/")
    if is_dir_pat:
        line = line[:-1]

    # Build base (relative to root) for anchored vs unanchored
    parts: list[_GitignoreLine] = []

    def add(p: str) -> None:
        if is_dir_pat:
            p = f"{p}/**"
        if neg:
            p = "!" + p
        parts.append((p, is_dir_pat))

    # Resolve directory prefix with Git semantics
    # Rules (simplified from gitignore docs):
    # - Leading '/' anchors to the directory containing the .gitignore.
    # - A pattern that contains a '/' (after trimming trailing '/') is
    #   anchored to that directory.
    # - A pattern without any '/' matches in any directory under the
    #   .gitignore directory.
    core = line
    has_slash = "/" in core

    if dir_rel == ".":
        # Root-level .gitignore
        if core.startswith("/"):
            # Anchored to root; keep leading slash to prevent filename-only matches
            add(core)
        elif has_slash:
            # Contains '/', anchored to root
            add(core)
        else:
            # No '/', match anywhere (root and nested)
            add(core)
            add(f"**/{core}")
    else:
        # Subdirectory .gitignore
        if core.startswith("/"):
            # Anchored to this directory
            add(f"{dir_rel}/{core[1:]}")
        elif has_slash:
            # Contains '/', anchored to this directory
            add(f"{dir_rel}/{core}")
        else:
            # No '/', match anywhere under this directory (direct and nested)
            add(f"{dir_rel}/{core}")
            add(f"{dir_rel}/**/{core}")

    return parts


def detect_repo_roots(
    root: Path,
    config_exclude: Iterable[str] | None = None,
    *,
    prune_ignored_gitfile_roots: bool = False,
    workspace_root_only_gitignore: bool = False,
) -> list[Path]:
    """Public helper to detect repo roots under a workspace root.

    Applies pruning using config_exclude (gitwildmatch semantics) to avoid
    descending into heavy trees (e.g., node_modules) while scanning. When
    ``prune_ignored_gitfile_roots`` is enabled, directories ignored by the
    active repo's .gitignore rules or the workspace-root non-repo overlay are
    also pruned during the scan.
    """
    pre_spec = _compile_gitwildmatch(config_exclude or []) if config_exclude else None
    return _detect_repo_roots(
        root,
        pre_spec,
        prune_ignored_gitfile_roots=prune_ignored_gitfile_roots,
        workspace_root_only_gitignore=workspace_root_only_gitignore,
    )


# ``gitignore_backend`` value -> native matcher mode. After the Phase 6 cutover
#: every backend name is served by the native matcher; the mode names survive
#: because ``gitignore_backend`` is user-visible and keeps its meaning, which is
#: now *semantics only* (python-mode vs libgit2-mode rules), not implementation.
#: ``rust`` / ``rust-libgit2`` are the migration's pre-cutover names for the same
#: two modes; they stay as aliases because the setting reaches users (CI
#: publishes untagged alphas, and the name is settable through the config file
#: and ``CHUNKHOUND_INDEXING__GITIGNORE_BACKEND``), so dropping them would move a
#: ``rust-libgit2`` user to python-mode rules without a word — losing
#: ``core.excludesFile`` and ``.git/info/exclude``.
NATIVE_BACKEND_MODES: dict[str, str] = {
    "python": "python",
    "libgit2": "libgit2",
    "rust": "python",
    "rust-libgit2": "libgit2",
}


def native_backend_mode(backend: str) -> str:
    """Return the matcher mode ``backend`` selects.

    ``"libgit2"`` (and its pre-cutover alias ``"rust-libgit2"``) selects
    libgit2-mode semantics; ``"python"``, the alias ``"rust"`` and the default
    select python-mode semantics. An unrecognised name is never rejected — the
    pre-cutover code did not reject one either — but it is no longer silent: it
    is warned about and served python-mode rules.
    """
    mode = NATIVE_BACKEND_MODES.get(backend)
    if mode is None:
        logger.warning(
            f"Unknown gitignore_backend {backend!r}; serving python-mode rules. "
            f"Expected one of {sorted(NATIVE_BACKEND_MODES)}."
        )
        return "python"
    return mode


def _build_native_matcher(
    root: Path,
    sources: Iterable[str] | None,
    config_exclude: Iterable[str] | None,
    native_mode: str,
    workspace_root_only_gitignore: bool | None,
) -> RustIgnoreMatcher:
    """Build the shared native matcher. Both factories construct it here, so the
    two paths cannot drift apart."""
    from chunkhound.utils.rust_ignore_matcher import RustIgnoreMatcher

    return RustIgnoreMatcher(
        root,
        sources=list(sources) if sources is not None else ["gitignore"],
        config_exclude=list(config_exclude or []),
        backend=native_mode,
        workspace_root_only_gitignore=workspace_root_only_gitignore,
    )


def build_repo_aware_ignore_engine(
    root: Path,
    sources: list[str],
    config_exclude: Iterable[str] | None = None,
    backend: str = "python",
    workspace_root_only_gitignore: bool | None = None,
) -> RustIgnoreMatcher:
    """Build the repo-aware native matcher for ``root``.

    One implementation: every backend name is served by the shared native
    matcher. ``backend`` selects only the matcher's *mode* (python-mode or
    libgit2-mode rules); the Python engine this factory used to return for
    ``"python"`` / ``"libgit2"`` was deleted in the Phase 6 cutover.
    """
    return _build_native_matcher(
        root,
        sources,
        config_exclude,
        native_backend_mode(backend),
        workspace_root_only_gitignore,
    )


def build_repo_aware_ignore_engine_from_roots(
    root: Path,
    repo_roots: list[Path],
    sources: list[str],
    config_exclude: Iterable[str] | None = None,
    backend: str = "python",
    workspace_root_only_gitignore: bool | None = None,
) -> RustIgnoreMatcher:
    """Build a repo-aware evaluator from a precomputed list of repo roots.

    Avoids re-scanning the entire workspace per worker when running in parallel.
    """
    # Same implementation as build_repo_aware_ignore_engine, so a parallel
    # worker's engine is the one the serial path uses. The matcher detects repo
    # roots itself, so the precomputed list is unused (kept in the signature so
    # the parallel worker's call site does not have to know that).
    return _build_native_matcher(
        root,
        sources,
        config_exclude,
        native_backend_mode(backend),
        workspace_root_only_gitignore,
    )


__all__ = [
    "MatchInfo",
    "build_repo_aware_ignore_engine",
    "build_repo_aware_ignore_engine_from_roots",
    "detect_repo_roots",
]
