"""Contract tests: Python startup recovers Rust compaction swap artifacts.

Rust's ATTACH+INSERT compaction (`src/db/duckdb_backend/compaction.rs`) uses a
3-phase swap protocol with `.swap_intent`, `.old`, and `.compact` (plus `.wal`
sidecars). If compaction crashes mid-swap, `chunks.db` may be missing or empty
while the authoritative database sits at `.old` or `.compact`.

Without cross-engine recovery in Python (`DuckDBConnectionManager`), opening
that database via Python (e.g., `chunkhound mcp`, `chunkhound index --no-rust`,
or `DuckDBProvider.connect()`) silently creates a fresh empty `chunks.db` and
orphans the real data in `.old` / `.compact`.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from chunkhound.api.cli.utils.database import verify_database_exists
from chunkhound.core.config.config import Config
from chunkhound.core.config.database_config import DatabaseConfig
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from tests.contracts.pipeline_harness import chunk_ids_for_path, index_with_rust

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "pipeline"


def _seed_rust_db(db_dir: Path) -> list[int]:
    """Index the pipeline fixture with Rust and return `main.py` chunk IDs."""
    result = index_with_rust(
        FIXTURE_DIR, db_dir, skip_embeddings=True, incremental=True
    )
    assert not result.errors, f"Unexpected Rust index errors: {result.errors}"
    ids = chunk_ids_for_path(db_dir, "main.py")
    assert ids, "fixture file must produce at least one chunk"
    return ids


def _simulate_phase1_crash(
    db_file: Path,
    *,
    intent: str = "phase1",
    leave_empty_live: bool = False,
    leave_partial_compact: bool = True,
) -> None:
    """Move live DB to `.old` and write `.swap_intent` (plus optional `.compact`)."""
    old_file = Path(f"{db_file}.old")
    wal_file = Path(f"{db_file}.wal")
    old_wal = Path(f"{old_file}.wal")
    intent_file = Path(f"{db_file}.swap_intent")
    compact_file = Path(f"{db_file}.compact")

    db_file.rename(old_file)
    if wal_file.exists():
        wal_file.rename(old_wal)
    if leave_empty_live:
        db_file.write_bytes(b"")
    if leave_partial_compact:
        compact_file.write_bytes(b"incomplete compact copy")
    intent_file.write_text(intent, encoding="utf-8")


@pytest.mark.parametrize("intent", ["phase1", "pre-swap"])
def test_python_startup_recovers_phase1_and_preswap_rust_crash(
    tmp_path: Path, intent: str
) -> None:
    """Python open after a Rust phase1/pre-swap crash restores `.old` intact."""
    db_dir = tmp_path / "db"
    expected_ids = _seed_rust_db(db_dir)
    db_file = db_dir / "chunks.db"

    _simulate_phase1_crash(
        db_file,
        intent=intent,
        leave_empty_live=(intent == "phase1"),
        leave_partial_compact=True,
    )

    provider = DuckDBProvider(
        db_file,
        base_directory=tmp_path,
        config=DatabaseConfig(fragmentation_threshold_pct=30.0),
    )
    provider.connect()
    try:
        stats = provider.get_stats()
        assert stats["files"] > 0
        assert stats["chunks"] > 0
    finally:
        provider.disconnect()

    assert not Path(f"{db_file}.swap_intent").exists()
    assert not Path(f"{db_file}.old").exists()
    assert not Path(f"{db_file}.compact").exists()
    assert chunk_ids_for_path(db_dir, "main.py") == expected_ids


def test_python_startup_finishes_phase2_swap_and_drops_stale_live_wal(
    tmp_path: Path,
) -> None:
    """Python open after a Rust phase2 crash promotes `.compact` and drops stale WAL."""
    db_old_dir = tmp_path / "old_seed"
    _seed_rust_db(db_old_dir)

    # Create a distinct compacted DB with an extra file so we can tell `.compact`
    # apart from `.old` after recovery.
    compacted_src = tmp_path / "compacted_src"
    compacted_src.mkdir()
    for p in FIXTURE_DIR.iterdir():
        if p.is_file():
            (compacted_src / p.name).write_bytes(p.read_bytes())
    (compacted_src / "phase2_marker.py").write_text(
        "def phase2_marker():\n    return 42\n"
    )

    db_compact_dir = tmp_path / "compact_seed"
    index_with_rust(
        compacted_src, db_compact_dir, skip_embeddings=True, incremental=True
    )

    db_dir = tmp_path / "live_db"
    db_dir.mkdir()
    db_file = db_dir / "chunks.db"
    old_file = Path(f"{db_file}.old")
    compact_file = Path(f"{db_file}.compact")
    intent_file = Path(f"{db_file}.swap_intent")
    stale_live_wal = Path(f"{db_file}.wal")

    (db_old_dir / "chunks.db").rename(old_file)
    (db_compact_dir / "chunks.db").rename(compact_file)
    stale_live_wal.write_bytes(b"STALE_WAL_MUST_NOT_REPLAY")
    intent_file.write_text("phase2", encoding="utf-8")

    provider = DuckDBProvider(
        db_file,
        base_directory=tmp_path,
        config=DatabaseConfig(fragmentation_threshold_pct=30.0),
    )
    provider.connect()
    try:
        rows = provider.execute_query(
            "SELECT path FROM files WHERE path = 'phase2_marker.py'"
        )
        assert len(rows) == 1
    finally:
        provider.disconnect()

    assert not intent_file.exists()
    assert not old_file.exists()
    assert not compact_file.exists()
    if stale_live_wal.exists():
        assert b"STALE_WAL_MUST_NOT_REPLAY" not in stale_live_wal.read_bytes()


def test_python_startup_recovers_phase2_from_old_when_compact_missing(
    tmp_path: Path,
) -> None:
    """When phase2 has no `.compact` and no live DB, Python restores `.old`."""
    db_dir = tmp_path / "db"
    expected_ids = _seed_rust_db(db_dir)
    db_file = db_dir / "chunks.db"

    _simulate_phase1_crash(
        db_file,
        intent="phase2",
        leave_empty_live=False,
        leave_partial_compact=False,
    )

    provider = DuckDBProvider(
        db_file,
        base_directory=tmp_path,
        config=DatabaseConfig(fragmentation_threshold_pct=30.0),
    )
    provider.connect()
    try:
        assert provider.get_stats()["files"] > 0
    finally:
        provider.disconnect()

    assert not Path(f"{db_file}.swap_intent").exists()
    assert not Path(f"{db_file}.old").exists()
    assert chunk_ids_for_path(db_dir, "main.py") == expected_ids


def test_python_startup_fails_closed_on_unrecognized_or_unreadable_swap_intent(
    tmp_path: Path,
) -> None:
    """Corrupt/unrecognized `.swap_intent` must fail closed without touching `.old`."""
    db_dir = tmp_path / "db"
    _seed_rust_db(db_dir)
    db_file = db_dir / "chunks.db"

    _simulate_phase1_crash(
        db_file,
        intent="unknown_phase",
        leave_empty_live=False,
        leave_partial_compact=False,
    )

    provider = DuckDBProvider(
        db_file,
        base_directory=tmp_path,
        config=DatabaseConfig(fragmentation_threshold_pct=30.0),
    )
    with pytest.raises(RuntimeError, match="unrecognized swap_intent"):
        provider.connect()

    assert not db_file.exists()
    assert Path(f"{db_file}.old").exists()
    assert Path(f"{db_file}.swap_intent").exists()

    # Unreadable intent (directory at `.swap_intent`) also fails closed.
    Path(f"{db_file}.swap_intent").unlink()
    Path(f"{db_file}.swap_intent").mkdir()

    provider2 = DuckDBProvider(
        db_file,
        base_directory=tmp_path,
        config=DatabaseConfig(fragmentation_threshold_pct=30.0),
    )
    with pytest.raises(RuntimeError, match="swap_intent present but unreadable"):
        provider2.connect()

    assert not db_file.exists()
    assert Path(f"{db_file}.old").exists()


def test_python_readonly_startup_does_not_mutate_rust_swap_artifacts(
    tmp_path: Path,
) -> None:
    """Read-only opens must not rename or unlink Rust swap artifacts."""
    db_dir = tmp_path / "db"
    _seed_rust_db(db_dir)
    db_file = db_dir / "chunks.db"

    _simulate_phase1_crash(
        db_file,
        intent="phase1",
        leave_empty_live=False,
        leave_partial_compact=True,
    )

    provider = DuckDBProvider(
        db_file,
        base_directory=tmp_path,
        config=DatabaseConfig(read_only=True),
    )
    with pytest.raises(Exception):
        provider.connect()

    assert not db_file.exists()
    assert Path(f"{db_file}.old").exists()
    assert Path(f"{db_file}.compact").exists()
    assert Path(f"{db_file}.swap_intent").exists()


def test_mcp_startup_surfaces_rust_recovery_warning_on_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP mode prints Rust swap-intent recovery warning to stderr."""
    monkeypatch.setenv("CHUNKHOUND_MCP_MODE", "1")
    db_dir = tmp_path / "db"
    _seed_rust_db(db_dir)
    db_file = db_dir / "chunks.db"

    _simulate_phase1_crash(
        db_file,
        intent="phase1",
        leave_empty_live=False,
        leave_partial_compact=False,
    )

    captured = io.StringIO()
    monkeypatch.setattr("sys.stderr", captured)

    provider = DuckDBProvider(
        db_file,
        base_directory=tmp_path,
        config=DatabaseConfig(fragmentation_threshold_pct=30.0),
    )
    provider.connect()
    provider.disconnect()

    stderr_out = captured.getvalue()
    assert "interrupted Rust compaction" in stderr_out
    assert str(Path(f"{db_file}.old")) in stderr_out


def test_verify_database_exists_allows_writable_rust_crash_recovery(
    tmp_path: Path,
) -> None:
    """CLI `verify_database_exists` permits recovery when `.swap_intent` is present."""
    db_dir = tmp_path / ".chunkhound" / "db"
    db_dir.mkdir(parents=True)
    db_file = db_dir / "chunks.db"
    Path(f"{db_file}.old").write_bytes(b"placeholder")
    Path(f"{db_file}.swap_intent").write_text("phase1", encoding="utf-8")

    writable_cfg = Config(
        target_dir=tmp_path,
        database={"path": db_dir, "provider": "duckdb", "read_only": False},
    )
    assert verify_database_exists(writable_cfg) == db_file

    readonly_cfg = Config(
        target_dir=tmp_path,
        database={"path": db_dir, "provider": "duckdb", "read_only": True},
    )
    with pytest.raises(FileNotFoundError):
        verify_database_exists(readonly_cfg)
