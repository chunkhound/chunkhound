"""process_file must keep the four skip tokens the retired bulk path used.

``Unknown file type``, ``binary_file`` and ``large_config_file`` are exercised
through the public ``process_file`` API (real config gates); the timeout token
is exercised through the real child-process timeout (a 1e-9s wall clock is
shorter than any child startup). The parse-error mapping is driven by a fake at
the parser boundary (``parse_file_callback``), not by replacing the private
``_parse_one_file`` the production code under test calls.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.indexing_coordinator import IndexingCoordinator


def _make_coordinator(tmp_path: Path, **indexing) -> IndexingCoordinator:
    provider = DuckDBProvider(tmp_path / "chunks.db", base_directory=tmp_path)
    provider.connect()
    overrides: dict = {}
    if indexing:
        overrides["indexing"] = indexing
    config = Config(
        target_dir=tmp_path,
        database={"provider": "duckdb", "path": tmp_path / "chunks.db"},
        embeddings_disabled=True,
        **overrides,
    )
    return IndexingCoordinator(
        database_provider=provider, base_directory=tmp_path, config=config
    )


@pytest.fixture
def coordinator(tmp_path: Path):
    coord = _make_coordinator(tmp_path)
    yield coord
    coord._db.disconnect()


def test_unknown_extension_records_the_unknown_file_type_skip(
    coordinator: IndexingCoordinator, tmp_path: Path
) -> None:
    target = tmp_path / "mystery.unknownext"
    target.write_text("not code\n", encoding="utf-8")

    result = asyncio.run(coordinator.process_file(target, skip_embeddings=True))

    assert result["status"] == "skipped"
    assert result["reason"] == "Unknown file type"


def test_binary_unknown_file_records_the_binary_file_skip(
    tmp_path: Path,
) -> None:
    """An opted-in unknown file with a NUL byte is skipped as binary."""
    coord = _make_coordinator(tmp_path, index_unknown_files=True)
    try:
        target = tmp_path / "model.unknownext"
        target.write_bytes(b"\x00\x01\x02" * 1000)

        result = asyncio.run(coord.process_file(target, skip_embeddings=True))

        assert result["status"] == "skipped"
        assert result["reason"] == "binary_file"
    finally:
        coord._db.disconnect()


def test_large_config_file_records_the_large_config_file_skip(
    tmp_path: Path,
) -> None:
    """A structured config over ``config_file_size_threshold_kb`` is skipped."""
    coord = _make_coordinator(tmp_path, config_file_size_threshold_kb=1)
    try:
        target = tmp_path / "big_config.json"
        target.write_text(
            '{"key": "' + "x" * 2048 + '"}', encoding="utf-8"
        )

        result = asyncio.run(coord.process_file(target, skip_embeddings=True))

        assert result["status"] == "skipped"
        assert result["reason"] == "large_config_file"
    finally:
        coord._db.disconnect()


def _stored_row(tmp_path: Path, rel_path: str) -> tuple[str | None, str | None]:
    import duckdb

    conn = duckdb.connect(str(tmp_path / "chunks.db"))
    try:
        return conn.execute(
            "SELECT language, skip_reason FROM files WHERE path = ?", [rel_path]
        ).fetchone()
    finally:
        conn.close()


def test_real_per_file_timeout_is_recorded_as_timeout(tmp_path: Path) -> None:
    """The real child-process timeout path, not a monkeypatched parser.

    A 1e-9s wall clock is shorter than any real child startup, so the parser
    child is terminated and its timeout message mapped to the DB `timeout`
    token. The stored row must also carry the detected language, not unknown.
    """
    coord = _make_coordinator(
        tmp_path, per_file_timeout_seconds=1e-9, per_file_timeout_min_size_kb=0
    )
    try:
        target = tmp_path / "parsed_slowly.py"
        target.write_text("def f():\n    return 1\n", encoding="utf-8")
        result = asyncio.run(coord.process_file(target, skip_embeddings=True))
    finally:
        coord._db.disconnect()

    assert result["status"] == "skipped"
    assert result["reason"] == "timeout"

    language, skip_reason = _stored_row(tmp_path, "parsed_slowly.py")
    assert skip_reason == "timeout"
    assert language == "python", (
        "a timed-out skip row must carry the detected language, not unknown"
    )


def test_missing_file_is_an_error_not_a_skip_row(tmp_path: Path) -> None:
    """A vanished path must error, not be recorded as an unknown skip row.

    With per-file timeouts disabled, the shared parser would otherwise report
    ``Unknown file type`` for a path that was never read, storing a row for a
    file that does not exist.
    """
    coord = _make_coordinator(tmp_path, per_file_timeout_seconds=0)
    try:
        missing = tmp_path / "vanished.xyzunk"
        result = asyncio.run(coord.process_file(missing, skip_embeddings=True))
    finally:
        coord._db.disconnect()

    assert result["status"] == "error"
    assert _stored_row(tmp_path, "vanished.xyzunk") is None, (
        "a file that was never read must not get a DB row"
    )


def test_parse_error_is_reported_as_an_error(
    coordinator: IndexingCoordinator, tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "broken.py"
    target.write_text("def f(:\n", encoding="utf-8")

    from chunkhound import pipeline_bridge

    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    # Fail at the parser boundary _parse_admitted_file uses, so the real
    # _parse_one_file exception handling and error mapping run (admission
    # gates now run before the parser).
    monkeypatch.setattr(pipeline_bridge, "create_parser_for_language", _boom)

    result = asyncio.run(coordinator.process_file(target, skip_embeddings=True))

    assert result["status"] == "error"
    assert result["error"] == "boom"
