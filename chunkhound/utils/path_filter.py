"""Shared path-filter semantics for database and transient search.

Database providers translate a normalized filter into a SQL ``LIKE`` pattern;
transient (in-memory) search uses :func:`path_matches_filter`. Both must agree
so ``vector_source="both"`` filters diff and indexed results identically.
"""

_FORBIDDEN_PATTERNS = ("..", "~", "*", "?", "[", "]", "\0", "\n", "\r")


def normalize_path_filter(path_filter: str | None) -> str | None:
    """Validate and normalize a user-provided path filter.

    Separators become ``/`` and leading slashes are removed. Only a trailing
    slash supplied by the caller restricts matching to directories.

    Args:
        path_filter: User-provided path filter.

    Returns:
        The normalized filter, or ``None`` when no filter applies.

    Raises:
        ValueError: If the filter contains traversal or wildcard patterns.
    """
    if path_filter is None:
        return None

    normalized = path_filter.strip()
    if not normalized:
        return None

    for pattern in _FORBIDDEN_PATTERNS:
        if pattern in normalized:
            raise ValueError(f"Path filter contains forbidden pattern: {pattern}")

    normalized = normalized.replace("\\", "/").lstrip("/")

    return normalized or None


def path_matches_filter(file_path: str, normalized_filter: str) -> bool:
    """Return whether ``file_path`` matches a filter from normalize_path_filter.

    Match whole segments anywhere in the path, including its last segment
    unless the caller explicitly requested a directory.
    """
    candidate = "/" + file_path.replace("\\", "/").lstrip("/")
    if normalized_filter.endswith("/"):
        return f"/{normalized_filter}" in candidate
    return f"/{normalized_filter}/" in candidate + "/"
