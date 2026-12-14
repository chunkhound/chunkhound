"""Shared DuckDB compaction and recovery sidecar path helpers."""

from dataclasses import dataclass
from pathlib import Path


def sidecar_path(db_path: Path | str, suffix: str) -> Path:
    """Append ``suffix`` verbatim to ``db_path`` (matches Rust sidecar naming)."""
    return Path(f"{db_path}{suffix}")


@dataclass(frozen=True)
class DuckDBCompactionPaths:
    """Sidecar paths produced by Rust and legacy Python DuckDB compaction."""

    wal: Path
    swap_intent: Path
    old: Path
    compact: Path
    compact_backup: Path
    compact_new: Path

    @property
    def recovery_markers(self) -> tuple[Path, Path]:
        """Markers indicating an interrupted compaction may be recoverable."""
        return (self.swap_intent, self.compact_backup)


def duckdb_compaction_paths(db_path: Path | str) -> DuckDBCompactionPaths:
    """Return Rust and Python compaction/recovery sidecar paths for ``db_path``."""
    base = Path(db_path)
    return DuckDBCompactionPaths(
        wal=sidecar_path(base, ".wal"),
        swap_intent=sidecar_path(base, ".swap_intent"),
        old=sidecar_path(base, ".old"),
        compact=sidecar_path(base, ".compact"),
        compact_backup=sidecar_path(base, ".compact_backup"),
        compact_new=sidecar_path(base, ".compact_new"),
    )
