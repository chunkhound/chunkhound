"""Contract: unpacking a hub archive refuses anything unsafe (#764).

Every archive here is a real tar.gz built by ``tests/hub/artifacts.py``.
"""

import gzip
import io
import os
import re
import stat
import sys
import tarfile
import tracemalloc
from pathlib import Path

import pytest

from chunkhound.core.config.hub_config import ArchiveLimits
from chunkhound.hub.artifact import MALFORMED_ARCHIVE, UNSAFE_MEMBER, extract
from chunkhound.hub.errors import HubUnavailable
from tests.hub.artifacts import (
    Member,
    database,
    header,
    pad,
    pax_record,
    tar_bytes,
    with_checksum,
    write_archive,
)


def _extract(
    tmp_path: Path, members: list[Member] | bytes, limits: ArchiveLimits | None = None
) -> Path:
    archive = write_archive(tmp_path / "archive.tar.gz", members)
    stage = tmp_path / "stage"
    stage.mkdir(exist_ok=True)
    return extract(archive, stage, limits=limits or ArchiveLimits())


def _refused(
    tmp_path: Path,
    members: list[Member] | bytes,
    message: str = UNSAFE_MEMBER,
    limits: ArchiveLimits | None = None,
) -> None:
    with pytest.raises(HubUnavailable, match=re.escape(message)):
        _extract(tmp_path, members, limits)
    # Nothing is written outside the stage
    assert {p.name for p in tmp_path.iterdir()} == {"archive.tar.gz", "stage"}


def test_valid_archive_extracts_chunks_db(tmp_path: Path) -> None:
    database_path = _extract(tmp_path, [Member("chunks.db", b"database", mode=0o755)])

    assert database_path == tmp_path / "stage" / "chunks.db"
    assert database_path.read_bytes() == b"database"
    # The publisher's mtime (0) and mode (0o755) are not applied
    assert database_path.stat().st_mtime > 1_000_000_000
    if sys.platform != "win32":
        assert stat.S_IMODE(database_path.stat().st_mode) & 0o111 == 0


@pytest.mark.parametrize(
    "name", ["../chunks.db", "/chunks.db", "C:chunks.db", "C:/chunks.db", "a\\..\\x"]
)
def test_member_escaping_the_target_is_refused(tmp_path: Path, name: str) -> None:
    _refused(tmp_path, [Member(name, b"x")])
    assert not (tmp_path / "chunks.db").exists()


def test_member_under_a_symlinked_parent_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    stage = tmp_path / "stage"
    stage.mkdir()
    try:
        (stage / "chunks.db").symlink_to(outside / "chunks.db")
    except OSError:
        pytest.skip("creating symlinks needs a privilege on this machine")
    archive = write_archive(tmp_path / "archive.tar.gz", [database()])

    with pytest.raises(HubUnavailable, match=re.escape(UNSAFE_MEMBER)):
        extract(archive, stage, limits=ArchiveLimits())
    assert not (outside / "chunks.db").exists()

    with pytest.raises(HubUnavailable, match="not a symlink"):
        extract(archive, stage / "chunks.db", limits=ArchiveLimits())


@pytest.mark.parametrize(
    "member",
    [
        Member("chunks.db", kind=tarfile.SYMTYPE, linkname="/etc/passwd"),
        Member("chunks.db", kind=tarfile.SYMTYPE, linkname="other.db"),
        Member("chunks.db", kind=tarfile.LNKTYPE, linkname="other.db"),
        Member("chunks.db", kind=tarfile.CHRTYPE),
        Member("chunks.db", kind=tarfile.BLKTYPE),
        Member("chunks.db", kind=tarfile.FIFOTYPE),
    ],
    ids=[
        "symlink-out",
        "symlink-in",
        "hardlink",
        "char-device",
        "block-device",
        "fifo",
    ],
)
def test_link_device_and_fifo_members_are_refused(
    tmp_path: Path, member: Member
) -> None:
    _refused(tmp_path, [member])


@pytest.mark.parametrize("mode", [0o4644, 0o2644, 0o1644])
def test_setuid_setgid_and_sticky_members_are_refused(
    tmp_path: Path, mode: int
) -> None:
    _refused(tmp_path, [Member("chunks.db", b"x", mode=mode)])


def test_sparse_members_are_refused(tmp_path: Path) -> None:
    # A GNU sparse member (type S), and a PAX sparse map (GNU sparse 0.x/1.0)
    gnu_sparse = header("chunks.db", kind=tarfile.GNUTYPE_SPARSE, size=0)
    _refused(tmp_path, gnu_sparse + bytes(1024))
    (tmp_path / "archive.tar.gz").unlink()
    _refused(
        tmp_path, [Member("chunks.db", b"x", pax_headers={"GNU.sparse.map": "0,1"})]
    )


@pytest.mark.parametrize("name", ["CON", "nul.db", "COM1.tar.gz", "aux .db", "LPT¹"])
def test_windows_reserved_names_are_refused(tmp_path: Path, name: str) -> None:
    _refused(tmp_path, [Member(name, b"x")])


@pytest.mark.parametrize(
    "second",
    [Member("CHUNKS.DB", b"y"), Member("Chunks.db/inside", b"y"), database()],
    ids=["other-case", "implicit-parent", "same-name"],
)
def test_names_colliding_after_casefold_are_refused(
    tmp_path: Path, second: Member
) -> None:
    _refused(tmp_path, [database(), second])


@pytest.mark.parametrize(
    "members",
    [
        [Member("other.db", b"x")],
        [Member("data/chunks.db", b"x")],
        [Member("chunks.db", kind=tarfile.DIRTYPE)],
        [database(), Member("notes.txt", b"x")],
    ],
    ids=["other-name", "nested", "directory", "extra-entry"],
)
def test_only_chunks_db_is_accepted_at_the_top_level(
    tmp_path: Path, members: list[Member]
) -> None:
    _refused(tmp_path, members)


def test_archive_without_chunks_db_is_refused(tmp_path: Path) -> None:
    _refused(tmp_path, [], "does not contain chunks.db")


@pytest.mark.parametrize(
    ("limit", "value", "members"),
    [
        ("max_members", 1, [database(), Member("notes.txt", b"x")]),
        ("max_path_depth", 1, [Member("a/chunks.db", b"x")]),
        ("max_path_bytes", 8, [database()]),
        ("max_total_path_bytes", 8, [database()]),
        ("max_extracted_bytes", 10, [database(b"eleven bytes")]),
        ("max_decompressed_bytes", 1024, [Member("chunks.db", zeros=4096)]),
    ],
)
def test_each_archive_limit_is_enforced(
    tmp_path: Path, limit: str, value: int, members: list[Member]
) -> None:
    limits = ArchiveLimits(**{limit: value})

    _refused(tmp_path, members, f"hub.archive_limits.{limit}", limits)


def test_gzip_bomb_stops_at_the_decompressed_limit(tmp_path: Path) -> None:
    # 64 MiB of zeros compress to about 64 KiB
    limits = ArchiveLimits(max_decompressed_bytes=1024 * 1024)

    _refused(
        tmp_path,
        [Member("chunks.db", zeros=64 * 1024 * 1024)],
        "hub.archive_limits.max_decompressed_bytes",
        limits,
    )
    written = tmp_path / "stage" / "chunks.db"
    assert not written.exists() or written.stat().st_size <= 1024 * 1024


def test_oversized_pax_header_is_refused_before_it_is_buffered(tmp_path: Path) -> None:
    # A PAX header with 64 MiB of metadata that is really there: tarfile alone
    # would read all of it into memory before parsing a record.
    claimed = 64 * 1024 * 1024
    archive = tmp_path / "archive.tar.gz"
    with gzip.open(archive, "wb") as output:
        output.write(header("PaxHeader", kind=tarfile.XHDTYPE, size=claimed))
        for _ in range(claimed // (1024 * 1024)):
            output.write(b"a" * (1024 * 1024))
        output.write(tar_bytes([database()]))
    stage = tmp_path / "stage"
    stage.mkdir()

    tracemalloc.start()
    try:
        with pytest.raises(HubUnavailable, match=re.escape(MALFORMED_ARCHIVE)):
            extract(archive, stage, limits=ArchiveLimits())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 * 1024 * 1024


def _pax_chain(length: int) -> bytes:
    payload = pax_record("comment", "x")
    extension = header("PaxHeader", kind=tarfile.XHDTYPE, size=len(payload))
    return (extension + pad(payload)) * length + tar_bytes([database()])


def test_long_extension_header_chain_is_refused(tmp_path: Path) -> None:
    _refused(tmp_path, _pax_chain(33), MALFORMED_ARCHIVE)


def test_extension_header_chain_at_the_cap_is_accepted(tmp_path: Path) -> None:
    assert _extract(tmp_path, _pax_chain(32)).read_bytes() == b"a duckdb file"


def test_corrupt_or_truncated_header_is_refused_not_treated_as_eof(
    tmp_path: Path,
) -> None:
    valid = tar_bytes([database(), Member("notes.txt", b"x")])
    with tarfile.open(fileobj=io.BytesIO(valid)) as tar:
        first = tar.getmembers()[1].offset  # the second member's header
    # Without the header check, tarfile stops quietly at a broken header and
    # the archive looks like it held only chunks.db.
    broken = bytearray(valid)
    broken[first + 100] ^= 0xFF  # a byte inside the second header
    bad_record = b"not a pax record\n"
    bad_pax = header("PaxHeader", kind=tarfile.XHDTYPE, size=len(bad_record))
    cases = {
        "bad-checksum": bytes(broken),
        "bad-pax-record": valid[:first] + bad_pax + pad(bad_record) + valid[first:],
        "no-end-blocks": valid[:first],
        "cut-in-header": valid[: first + 200],
        "cut-in-data": valid[: first - 600],
    }
    for case, raw in cases.items():
        _refused(tmp_path, raw, MALFORMED_ARCHIVE)
        for leftover in (tmp_path / "archive.tar.gz", tmp_path / "stage" / "chunks.db"):
            leftover.unlink(missing_ok=True)


def test_header_with_a_fixed_checksum_but_an_invalid_size_is_refused(
    tmp_path: Path,
) -> None:
    block = bytearray(header("chunks.db", kind=tarfile.REGTYPE, size=0))
    block[124:136] = b"not octal!!\0"
    _refused(tmp_path, with_checksum(block) + bytes(1024), MALFORMED_ARCHIVE)


def test_extract_writes_no_file_when_the_stage_is_not_a_directory(
    tmp_path: Path,
) -> None:
    archive = write_archive(tmp_path / "archive.tar.gz", [database()])
    stage = tmp_path / "stage"
    stage.write_bytes(b"")

    with pytest.raises(HubUnavailable, match="must be a directory"):
        extract(archive, stage, limits=ArchiveLimits())
    assert os.path.getsize(stage) == 0
