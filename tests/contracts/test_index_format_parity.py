"""The Python and native index-format contracts must agree."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from chunkhound.core import index_format

ROOT = Path(__file__).resolve().parents[2]
FORMAT_RS = ROOT / "src" / "db" / "duckdb_backend" / "format.rs"


@pytest.mark.parametrize(
    "name", ["INDEX_FORMAT_VERSION", "LEGACY_INDEX_FORMAT_VERSION"]
)
def test_native_format_constants_match_python(name: str) -> None:
    match = re.search(
        rf"^(?:pub(?:\([a-z]+\))? )?const {name}: i64 = (\d+);",
        FORMAT_RS.read_text(),
        re.MULTILINE,
    )
    assert match is not None, (
        f"{name} not found in format.rs; keep it a plain "
        f"`const {name}: i64 = N;` or update this parity test"
    )
    assert int(match.group(1)) == getattr(index_format, name)


def test_python_provider_stamps_the_current_format_on_a_fresh_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import duckdb

    from chunkhound.providers.database import duckdb_provider
    from chunkhound.providers.database.duckdb_provider import DuckDBProvider

    monkeypatch.setattr(duckdb_provider, "INDEX_FORMAT_VERSION", 7)
    provider = DuckDBProvider(tmp_path / "chunks.db", base_directory=tmp_path)
    provider.connect()
    provider.disconnect()
    with duckdb.connect(str(tmp_path / "chunks.db"), read_only=True) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(7,)]
