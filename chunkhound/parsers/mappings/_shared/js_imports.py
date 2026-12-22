"""Shared import resolution for JS-family mappings (JS/JSX/TS/TSX/Vue)."""

import re
from collections.abc import Sequence
from pathlib import Path

# import ... from 'x', export ... from 'x', import 'x', require('x')
_SPECIFIER = re.compile(
    r"""(?:\bfrom\s*|^\s*import\s*|\brequire\s*\(\s*)(['"])(?P<path>.+?)\1"""
)

# A TypeScript file is imported by the name of its compiled output
_COMPILED_SUFFIXES = {
    ".js": (".ts", ".tsx", ".d.ts"),
    ".jsx": (".tsx",),
    ".mjs": (".mts", ".d.mts"),
    ".cjs": (".cts", ".d.cts"),
}


def resolve_js_import(
    import_text: str, source_dir: Path, extensions: Sequence[str]
) -> list[Path]:
    """Resolve a relative module specifier to a file.

    Args:
        import_text: Import, re-export or require statement
        source_dir: Directory of the file containing the statement
        extensions: Extensions to add to the specifier, preferred one first

    Returns:
        The imported file, or an empty list for packages and missing files
    """
    match = _SPECIFIER.search(import_text)
    if not match or not match.group("path").startswith("."):
        return []

    target = (source_dir / match.group("path")).resolve()

    # Append instead of replacing a suffix: `./app.component` has none
    candidates = [target, *(Path(f"{target}{ext}") for ext in extensions)]
    candidates += [
        target.with_suffix(suffix)
        for suffix in _COMPILED_SUFFIXES.get(target.suffix, ())
    ]
    candidates += [target / f"index{ext}" for ext in extensions]

    return next(([path] for path in candidates if path.is_file()), [])
