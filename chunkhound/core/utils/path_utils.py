"""Path utility functions for ChunkHound."""

import os
from pathlib import Path


def resolve_path_for_relative(path: Path, base_dir: Path) -> tuple[Path, Path]:
    """Resolve path and base_dir for relative_to() computation.

    Preserves symlink logical paths (git worktree support).
    Resolves regular files (Windows 8.3 short names, macOS /var -> /private/var).

    Args:
        path: File path to resolve
        base_dir: Base directory for relative path calculation

    Returns:
        Tuple of (path_to_use, base_to_use) ready for relative_to()
    """
    if path.is_symlink():
        # Keep both unresolved: on macOS /var -> /private/var resolution would
        # make the unresolved symlink path incompatible with a resolved base.
        return path, base_dir
    return path.resolve(), base_dir.resolve()


def get_relative_path_safe(path: Path, base_dir: Path) -> Path:
    """Get relative path, handling symlinks and platform quirks.

    Preserves symlink logical paths (git worktree support).
    Resolves regular files (Windows 8.3 short names, macOS /var -> /private/var).

    Args:
        path: File path (absolute)
        base_dir: Base directory for relative path calculation

    Returns:
        Relative path from base_dir to path

    Raises:
        ValueError: If path is not under base_dir, or if preserving its logical
            symlink spelling would require an unresolved parent traversal.
    """
    path_to_use, base_to_use = resolve_path_for_relative(path, base_dir)
    try:
        relative_path = path_to_use.relative_to(base_to_use)
    except ValueError:
        # Preserve logical children of symlinked directories. A lexical prefix
        # alone is not containment: relative_to() also accepts "base/../outside".
        relative_path = path.relative_to(base_dir)
    if ".." in relative_path.parts:
        raise ValueError(f"Path {path} escapes base directory {base_dir}")
    return relative_path


def cleanup_scope_for(directory: Path, base_directory: Path) -> str | None:
    """Return the DB-path prefix a run of *directory* may delete rows under.

    The Rust differ's orphan removal is global over the database; the Python
    bulk path scoped it to the directory being processed. This restores that
    scoping: ``None`` means "the whole index" (the run covers
    *base_directory*), and a non-empty string is the POSIX-relative prefix
    (e.g. ``"pkg"``) under which rows may be removed.

    This fails closed: an out-of-base *directory* (or a symlink escape) must
    not silently degrade to ``None``, because ``None`` authorises global
    orphan deletion. Callers get the original ``ValueError`` and must either
    abort the run or skip cleanup.

    The scope is decided from the *logical* (unresolved) path first. A
    directory lexically inside the base is a subtree run even when a
    symlink/junction makes it resolve back to the base: resolving first would
    let such an alias claim whole-index cleanup authority and delete sibling
    rows. ``Path.resolve()`` equality is only consulted in the other direction
    (platform normalization such as macOS ``/var`` -> ``/private/var``, where
    the same root is spelled differently).

    Args:
        directory: The directory this indexing run processes.
        base_directory: The provider's base directory (the DB key namespace).

    Raises:
        ValueError: If *directory* is not inside *base_directory*.
    """
    directory = Path(directory)
    base_directory = Path(base_directory)

    # A lexically-inside directory is a scoped run, alias or not. Decide this
    # before resolving aliases so an alias back to the root cannot widen the
    # cleanup to the whole index.
    try:
        logical_relative = directory.relative_to(base_directory)
    except ValueError:
        logical_relative = None

    if logical_relative is not None:
        if ".." in logical_relative.parts:
            raise ValueError(
                f"Path {directory} escapes base directory {base_directory}"
            )
        return "/".join(logical_relative.parts) or None

    # Not lexically under the base: it may still be the same root reached via
    # platform normalization, which is a genuine whole-index run.
    if directory.resolve() == base_directory.resolve():
        return None

    relative = get_relative_path_safe(directory, base_directory)
    return "/".join(relative.parts) or None


def path_in_cleanup_scope(path: str, cleanup_scope: str | None) -> bool:
    """Whether a DB path may be removed by this run (mirrors differ.rs).

    ``None`` and an all-``/`` scope mean the whole index. Kept here beside
    :func:`cleanup_scope_for` so the Python scope producer and consumer are a
    single implementation the Rust ``path_in_cleanup_scope`` can be diffed
    against.
    """
    if cleanup_scope is None:
        return True
    scope = cleanup_scope.strip("/")
    return scope == "" or path == scope or path.startswith(f"{scope}/")


def normalize_path_for_lookup(
    input_path: str | Path, base_dir: Path | None = None
) -> str:
    """Normalize path for database lookup operations.

    Converts absolute paths to relative paths using base directory,
    and ensures forward slash normalization for cross-platform compatibility.

    Resolves regular files to handle platform quirks (Windows 8.3 short names,
    /var -> /private/var on macOS), but preserves symlink logical paths to
    support git worktrees where symlinks may point outside the base directory.

    Args:
        input_path: Path to normalize (can be absolute or relative)
        base_dir: Base directory for relative path calculation
            (required for absolute paths)

    Returns:
        Normalized relative path with forward slashes

    Raises:
        ValueError: If absolute path is provided without base_dir, or if path
            is not under base_dir
    """
    path_obj = Path(input_path)

    # If path is already relative, just normalize slashes
    if not path_obj.is_absolute():
        return path_obj.as_posix()

    # For absolute paths, base_dir is REQUIRED
    if base_dir is None:
        raise ValueError(
            f"Cannot normalize absolute path without base_dir: {input_path}. "
            "This indicates a bug - base directory should always be available "
            "from config."
        )

    try:
        return get_relative_path_safe(path_obj, base_dir).as_posix()
    except ValueError:
        # Path is not under base_dir - this should not happen in normal operation
        raise ValueError(
            f"Path {input_path} is not under base directory {base_dir}. "
            f"This indicates a configuration or indexing issue."
        )


def normalize_realtime_path(
    input_path: str | Path, base_dir: Path | None = None
) -> Path:
    """Normalize realtime paths while preserving logical project children.

    Realtime events may arrive under a logical project surface that resolves
    outside the root via a symlink or directory junction. When the path still
    belongs to the logical project tree, keep that logical spelling instead of
    collapsing to the physical target.
    """

    path_obj = Path(input_path).expanduser()
    if base_dir is not None:
        logical_base = Path(base_dir).expanduser()
        if not path_obj.is_absolute():
            path_obj = logical_base / path_obj
        try:
            relative_path = get_relative_path_safe(path_obj, logical_base)
        except ValueError:
            pass
        else:
            return logical_base / relative_path

    return path_obj.resolve()


def lexical_absolute_path(path: str | Path) -> Path:
    """Expand ``~`` and make absolute without resolving links.

    An absolute path keeps its spelling: collapsing ``..`` after a link would
    name a different directory. Letter case and Windows 8.3 short names are kept
    too. Use ``normalize_realtime_path`` for the path a row is stored under.
    """
    expanded = Path(path).expanduser()
    return expanded if expanded.is_absolute() else Path(os.path.abspath(expanded))
