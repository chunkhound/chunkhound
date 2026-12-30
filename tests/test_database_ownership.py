"""Contract: an open database provider holds a shared native lease (#758).

A hub install needs the exclusive install lease, which these tests use to see
whether a provider still holds its shared one. Lease semantics themselves are
tested in Rust (#609).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.providers.database.ownership import DatabaseInstallInProgressError
from chunkhound_native import (
    DatabaseBusyError,
    acquire_database_lease,
    acquire_install_lease,
)


def _install_allowed(db: Path) -> bool:
    try:
        acquire_install_lease(str(db), "duckdb").close()
    except DatabaseBusyError:
        return False
    return True


def test_open_provider_blocks_an_install_lease(tmp_path: Path) -> None:
    db = tmp_path / "chunks.db"
    provider = DuckDBProvider(db, tmp_path)
    provider.connect()
    try:
        assert not _install_allowed(db)
    finally:
        provider.close()


def test_lease_is_released_when_the_provider_closes(tmp_path: Path) -> None:
    db = tmp_path / "chunks.db"
    provider = DuckDBProvider(db, tmp_path)
    provider.connect()
    provider.close()

    assert _install_allowed(db)


def test_provider_open_is_refused_while_an_install_lease_is_held(
    tmp_path: Path,
) -> None:
    db = tmp_path / "chunks.db"
    provider = DuckDBProvider(db, tmp_path)
    install = acquire_install_lease(str(db), "duckdb")
    try:
        with pytest.raises(DatabaseInstallInProgressError) as refused:
            provider.connect()
        assert str(db) in str(refused.value)
        assert "hub" in str(refused.value)
    finally:
        install.close()
    try:
        provider.connect()  # the refusal is temporary: the next open succeeds
        assert provider.is_connected
    finally:
        provider.close()


def test_lease_is_released_after_a_failed_open(tmp_path: Path) -> None:
    db = tmp_path / "chunks.db"
    # The lease is taken, then DuckDB fails to open a file that is not a database
    db.write_bytes(b"not a duckdb database" * 100)
    provider = DuckDBProvider(db, tmp_path)
    try:
        with pytest.raises(Exception):  # noqa: B017 - DuckDB's error varies by OS
            provider.connect()
        assert _install_allowed(db)
    finally:
        provider.close()


def test_lock_file_is_created_next_to_the_database(tmp_path: Path) -> None:
    db = tmp_path / "nested" / "chunks.db"
    provider = DuckDBProvider(db, tmp_path)
    provider.connect()
    try:
        assert (db.parent / "chunks.db.chunkhound.lock").is_file()
    finally:
        provider.close()


def test_lease_is_handed_over_to_a_rust_run_and_taken_back(tmp_path: Path) -> None:
    db = tmp_path / "chunks.db"
    provider = DuckDBProvider(db, tmp_path)
    provider.connect()
    try:
        provider.release_for_rust_pipeline()
        rust_lease = acquire_database_lease(str(db))  # what the Rust run takes
        assert not _install_allowed(db)
        rust_lease.close()
        provider.connect()  # reconnecting after the run takes the lease again
        assert provider.is_connected
        assert not _install_allowed(db)
    finally:
        provider.close()
    assert _install_allowed(db)


def test_shared_leases_coexist(tmp_path: Path) -> None:
    db = tmp_path / "chunks.db"
    provider = DuckDBProvider(db, tmp_path)
    other_reader = acquire_database_lease(str(db))  # another ChunkHound user
    try:
        provider.connect()
        assert provider.is_connected
    finally:
        provider.close()
        other_reader.close()


def test_in_memory_database_takes_no_lease(tmp_path: Path) -> None:
    provider = DuckDBProvider(":memory:", tmp_path)
    provider.connect()
    try:
        assert not list(tmp_path.glob("*.chunkhound.lock"))
    finally:
        provider.close()


_HOLD_OPEN = """
import sys
from pathlib import Path
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
provider = DuckDBProvider(Path(sys.argv[1]), Path(sys.argv[2]))
provider.connect()
print("open", flush=True)
sys.stdin.read()
provider.close()
"""


def test_a_provider_in_another_process_blocks_an_install_until_it_exits(
    tmp_path: Path,
) -> None:
    db = tmp_path / "chunks.db"
    child = subprocess.Popen(
        [sys.executable, "-c", _HOLD_OPEN, str(db), str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "open"
        assert not _install_allowed(db)
    finally:
        child.communicate(input="", timeout=60)
    assert child.returncode == 0
    assert _install_allowed(db)
