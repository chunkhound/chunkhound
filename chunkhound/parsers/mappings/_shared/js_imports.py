"""Shared import resolution for JS-family mappings (JS/JSX/TS/TSX/Vue)."""

import re
from collections.abc import Sequence
from pathlib import Path

# import ... from 'x', export ... from 'x', import 'x', require('x')
_SPECIFIER = re.compile(
    r"""(?:\bfrom\s*|^\s*import\s*|\brequire\s*\(\s*)(['"])(?P<path>.+?)\1"""
)

# Extensions tried for a specifier that has none, preferred one first
JS_EXTENSIONS = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx")
TS_EXTENSIONS = (".ts", ".tsx", ".d.ts", ".js", ".jsx", ".mjs", ".cjs")
VUE_EXTENSIONS = (".vue", *TS_EXTENSIONS)

# A TypeScript file is imported by the name of its compiled output
_COMPILED_SUFFIXES = {
    ".js": (".ts", ".tsx", ".d.ts", ".jsx"),
    ".jsx": (".tsx",),
    ".mjs": (".mts", ".d.mts"),
    ".cjs": (".cts", ".d.cts"),
}


def resolve_js_import(
    import_text: str, source_dir: Path, extensions: Sequence[str]
) -> list[Path]:
    """Resolve the relative module specifiers of a statement to files.

    Args:
        import_text: Import, re-export or require statement. One ``const`` can
            require several modules.
        source_dir: Directory of the file containing the statement
        extensions: Extensions to add to a specifier, preferred one first

    Returns:
        The imported files; packages and missing files are left out
    """
    found = (
        _resolve_specifier(match.group("path"), source_dir, extensions)
        for match in _SPECIFIER.finditer(import_text)
    )
    return list(dict.fromkeys(path for path in found if path))


def _resolve_specifier(
    specifier: str, source_dir: Path, extensions: Sequence[str]
) -> Path | None:
    if not specifier.startswith("."):
        return None

    target = (source_dir / specifier).resolve()

    # Append instead of replacing a suffix: `./app.component` has none
    candidates = [target, *(Path(f"{target}{ext}") for ext in extensions)]
    candidates += [
        target.with_suffix(suffix)
        for suffix in _COMPILED_SUFFIXES.get(target.suffix, ())
    ]
    candidates += [target / f"index{ext}" for ext in extensions]

    return next((path for path in candidates if path.is_file()), None)
