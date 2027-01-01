"""Centralized language detection for ChunkHound.

ARCHITECTURE:
- Single source of truth for all language detection
- Multi-stage strategy: content → extension → filename → fallback
- Handles ambiguous extensions (.m for ObjC/MATLAB)

USAGE:
    from chunkhound.core.detection import detect_language
    language = detect_language(file_path)

RATIONALE:
- Prevents scattered detection logic across services
- Makes adding new ambiguous extensions trivial
- Single point of maintenance and testing
"""

import io
import re
from pathlib import Path

from loguru import logger

from chunkhound.core.types.common import Language

# Upper bound on what content detection reads. License headers are a few KB; a data
# dump on one huge line must not be loaded whole.
CONTENT_DETECTION_MAX_BYTES = 1024 * 1024

# An Objective-C directive starts its line and is followed by a name. A bare word
# match would also hit MATLAB function handles such as cellfun(@class, x).
_OBJC_DIRECTIVE = re.compile(
    r"\s*(?:@(?:interface|implementation|protocol|class|import)\s+[A-Za-z_]|#\s*import\b)"
)


def detect_language(file_path: Path) -> Language:
    """Detect programming language with content-based disambiguation.

    Strategy:
    1. Check for ambiguous extensions (.m) → content detection
    2. Check extension mapping
    3. Check filename mapping (Makefile)
    4. Return UNKNOWN for unsupported files

    Args:
        file_path: Path to file

    Returns:
        Detected Language enum
    """
    # Stage 1: Content-based detection for ambiguous extensions
    if _is_ambiguous_extension(file_path):
        content_lang = _detect_from_content(file_path)
        if content_lang:
            return content_lang

    # Stage 2: Extension-based detection (fast path)
    lang = Language.from_file_extension(file_path)
    if lang != Language.UNKNOWN:
        return lang

    # Stage 3: Return UNKNOWN for unsupported files
    return Language.UNKNOWN


def _is_ambiguous_extension(file_path: Path) -> bool:
    """Check if extension requires content-based detection.

    Add extensions here as needed:
    - .m: Objective-C vs MATLAB
    - .h: (future) C vs C++ vs Objective-C headers
    - .pl: (future) Perl vs Prolog
    """
    return file_path.suffix.lower() in {".m"}


def _detect_from_content(file_path: Path) -> Language | None:
    """Detect language by reading file content.

    Currently handles:
    - .m files: Objective-C vs MATLAB

    Future: Could handle other ambiguous extensions

    Args:
        file_path: Path to file

    Returns:
        Detected language, or None if detection failed
    """
    ext = file_path.suffix.lower()

    if ext == ".m":
        return _detect_objc_vs_matlab(file_path)

    return None


def _detect_objc_vs_matlab(file_path: Path) -> Language:
    """Disambiguate .m files between Objective-C and MATLAB.

    Objective-C markers, at the start of a line:
    - @interface, @implementation, @protocol, @class, @import
    - #import (ObjC convention; MATLAB uses %)

    Looks for a marker in the first CONTENT_DETECTION_MAX_BYTES: a license header
    alone is often longer than 1KB.

    Default: MATLAB (more common in wild, predates ObjC .m usage)

    Args:
        file_path: Path to .m file

    Returns:
        Language.OBJC or Language.MATLAB
    """
    try:
        with open(file_path, "rb") as f:
            head = io.BytesIO(f.read(CONTENT_DETECTION_MAX_BYTES))

        # utf-8-sig drops a BOM, which would hide a marker on the first line
        for line in io.TextIOWrapper(head, encoding="utf-8-sig", errors="ignore"):
            if match := _OBJC_DIRECTIVE.match(line):
                logger.debug(
                    f"Detected Objective-C in {file_path.name} "
                    f"via {match.group().strip()!r}"
                )
                return Language.OBJC

        # Default to MATLAB for .m files without Objective-C markers
        # Rationale: MATLAB predates Objective-C's .m extension usage
        return Language.MATLAB

    except OSError as e:
        # If file can't be read, default to MATLAB (backward compatibility)
        logger.debug(
            f"Failed to read {file_path.name} for language detection "
            f"({e}), defaulting to MATLAB"
        )
        return Language.MATLAB
