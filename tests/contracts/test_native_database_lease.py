"""Contract: native database leases exclude each other and install atomically."""

import pytest

import chunkhound_native as native


def test_shared_leases_block_an_install_lease_until_closed(tmp_path):
    target = str(tmp_path / "chunks.db")
    first = native.acquire_database_lease(target)
    second = native.acquire_database_lease(target)

    with pytest.raises(native.DatabaseBusyError):
        native.acquire_install_lease(target, "duckdb")

    first.close()
    second.close()
    native.acquire_install_lease(target, "duckdb").close()


def test_install_lease_replaces_database_and_excludes_openers(tmp_path):
    target = tmp_path / "chunks.db"
    target.write_bytes(b"old")
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "chunks.db").write_bytes(b"new")

    lease = native.acquire_install_lease(str(target), "duckdb")
    with pytest.raises(native.DatabaseBusyError):
        native.acquire_database_lease(str(target))

    assert lease.install(str(stage / "chunks.db")) == []
    assert target.read_bytes() == b"new"
    assert lease.interrupted is False
    lease.close()


def test_pipeline_cancellation_token_reports_cancel():
    token = native.PipelineCancellationToken()
    assert not token.is_cancelled()

    token.cancel()

    assert token.is_cancelled()
