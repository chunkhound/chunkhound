"""Parsed-file result shared by the realtime writer.

Extracted so the dataclass has a home outside the coordinator.
"""

from dataclasses import dataclass
from pathlib import Path

from chunkhound.core.types.common import Language


@dataclass
class ParsedFileResult:
    """Result from parsing a single file."""

    file_path: Path
    chunks: list[dict]
    language: Language
    file_size: int
    file_mtime: float
    status: str
    error: str | None = None
    content_hash: str | None = None
