"""Unpack a hub archive into a staging directory, refusing anything unsafe.

A hub archive is a gzip-compressed tar that holds one ChunkHound database,
``chunks.db``. The archive comes from a hub the user chose to trust, but a
trusted hub can still publish a broken or hostile archive, so ``extract``:

- reads the gzip stream with ``gzip.open``, which checks its CRC and length,
  and stops once the decompressed output passes ``max_decompressed_bytes``;
- checks every tar header before ``tarfile`` parses it (``_HeaderGuard``). A
  bad checksum, a truncated stream, a sparse member, an oversized PAX or GNU
  long-name payload, or a chain of more than 32 extension headers is refused,
  so ``tarfile`` never buffers a metadata bomb or reads a broken header as the
  end of the archive;
- checks each member (``_check_member``) with ``tarfile.data_filter`` and
  stricter rules: no links, devices, FIFOs, setuid/setgid/sticky modes,
  Windows reserved names or names that collide after ``casefold()``, and
  nothing but a top-level ``chunks.db``;
- writes regular files itself, and never applies the publisher's mode, owner
  or timestamps.
"""

import gzip
import re
import tarfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Protocol, cast

from chunkhound.core.config.hub_config import ArchiveLimits
from chunkhound.hub.errors import HubUnavailable

DATABASE_NAME = "chunks.db"
UNSAFE_MEMBER = "Hub archive contains an unsafe member"
MALFORMED_ARCHIVE = "Hub archive is corrupt, truncated or has oversized headers"

_CHUNK = 1024 * 1024
_BLOCK = 512
_MAX_EXTENSION_CHAIN = 32
# Cap on the PAX and GNU long-name payload before one member, and separately on
# all global PAX headers in the archive, which tarfile keeps for every member.
_MAX_METADATA_BYTES = 1024 * 1024
_PAX_TYPES = frozenset({tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE})
_EXTENSION_TYPES = _PAX_TYPES | {tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK}
_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "123456789¹²³"}
)
_UNPORTABLE = re.compile(r'[\x00-\x1f<>:"\\|?*]')


class _Reader(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...


def _limit_error(name: str, limits: ArchiveLimits) -> HubUnavailable:
    return HubUnavailable(
        f"Hub archive exceeds hub.archive_limits.{name} ({getattr(limits, name)}); "
        "raise it in the hub configuration or with "
        f"CHUNKHOUND_HUB__ARCHIVE_LIMITS__{name.upper()}"
    )


class _BoundedOutput:
    """Pass decompressed bytes on, refusing more than ``max_decompressed_bytes``."""

    def __init__(self, source: _Reader, limits: ArchiveLimits) -> None:
        self._source = source
        self._limits = limits
        self._remaining = limits.max_decompressed_bytes

    def read(self, size: int = -1, /) -> bytes:
        if size == 0:
            return b""
        wanted = _CHUNK if size < 0 else min(size, _CHUNK)
        block = self._source.read(min(wanted, self._remaining + 1))
        self._remaining -= len(block)
        if self._remaining < 0:
            raise _limit_error("max_decompressed_bytes", self._limits)
        return block


def _number(raw: bytes) -> int:
    """Decode a tar numeric field, octal text or base-256; ValueError if invalid."""
    if raw[:1] in (b"\x80", b"\xff"):
        value = int.from_bytes(raw[1:], "big")
        return value - 256 ** (len(raw) - 1) if raw[0] == 0xFF else value
    return int(raw.split(b"\0", 1)[0].strip() or b"0", 8)


def _checksum_matches(header: bytes) -> bool:
    """Whether the header's checksum field matches, read as unsigned or signed."""
    blank = header[:148] + b" " * 8 + header[156:]
    unsigned = sum(blank)
    signed = unsigned - 256 * sum(1 for byte in blank if byte > 127)
    return _number(header[148:156]) in (unsigned, signed)


class _HeaderGuard:
    """Check each tar header before ``tarfile`` reads it; pass the bytes on as-is.

    It follows the 512-byte header blocks of the ustar layout (size at offset
    124, type flag at 156) and skips member data by its size.
    """

    def __init__(self, source: _Reader) -> None:
        self._source = source
        self._pending = bytearray()  # checked header and metadata bytes
        self._data_left = 0  # member data and padding to pass on unchecked
        self._chain = 0
        self._metadata = 0
        self._global_metadata = 0
        self._offset = 0  # bytes read from the source so far
        self.ended = False  # an all-zero block ended the archive
        self.end_offset: int | None = None  # where that block starts

    def read(self, size: int = -1, /) -> bytes:
        wanted = _CHUNK if size < 0 else size
        if wanted == 0:
            return b""
        while not self._pending:
            if self.ended:
                return self._source.read(wanted)
            if self._data_left:
                block = self._source.read(min(wanted, self._data_left))
                if not block:
                    raise HubUnavailable(MALFORMED_ARCHIVE)
                self._data_left -= len(block)
                self._offset += len(block)
                return block
            self._check_next_header()
        block = bytes(self._pending[:wanted])
        del self._pending[:wanted]
        return block

    def _check_next_header(self) -> None:
        start = self._offset
        header = self._read_exactly(_BLOCK)
        if not any(header):
            self.ended = True
            self.end_offset = start
            self._pending += header
            return
        try:
            size = _number(header[124:136])
            intact = _checksum_matches(header) and size >= 0
        except ValueError:
            size, intact = 0, False
        if not intact:
            raise HubUnavailable(MALFORMED_ARCHIVE)
        kind = header[156:157]
        padded = -(-size // _BLOCK) * _BLOCK
        if kind == tarfile.GNUTYPE_SPARSE:
            raise HubUnavailable(UNSAFE_MEMBER)
        if kind in _EXTENSION_TYPES:
            self._pending += header + self._read_metadata(kind, size, padded)
            return
        self._chain = self._metadata = 0
        self._pending += header
        self._data_left = padded

    def _read_metadata(self, kind: bytes, size: int, padded: int) -> bytes:
        self._chain += 1
        self._metadata += size
        if kind == tarfile.XGLTYPE:
            self._global_metadata += size
        if (
            self._chain > _MAX_EXTENSION_CHAIN
            or self._metadata > _MAX_METADATA_BYTES
            or self._global_metadata > _MAX_METADATA_BYTES
        ):
            raise HubUnavailable(MALFORMED_ARCHIVE)
        payload = self._read_exactly(padded)
        # GNU sparse 0.x and 1.0 are declared through PAX keys.
        if kind in _PAX_TYPES and b"GNU.sparse." in payload:
            raise HubUnavailable(UNSAFE_MEMBER)
        return payload

    def _read_exactly(self, size: int) -> bytes:
        data = bytearray()
        while len(data) < size:
            block = self._source.read(size - len(data))
            if not block:
                raise HubUnavailable(MALFORMED_ARCHIVE)
            data += block
        self._offset += len(data)
        return bytes(data)


@dataclass
class _Usage:
    """What the members so far have used of the limits."""

    members: int = 0
    total_path_bytes: int = 0
    extracted_bytes: int = 0
    # casefolded path, including implicit parents -> (spelling, is a directory)
    paths: dict[str, tuple[str, bool]] = field(default_factory=dict)


def _portable(parts: tuple[str, ...]) -> bool:
    """Whether every path part is a plain name that is valid and distinct on Windows."""
    for part in parts:
        if (
            part in ("", ".", "..")
            or part != part.rstrip(" .")
            or _UNPORTABLE.search(part)
        ):
            return False
        if part.split(".")[0].rstrip(" ").upper() in _RESERVED_NAMES:
            return False
    return True


def _record_path(parts: tuple[str, ...], is_dir: bool, usage: _Usage) -> None:
    """Refuse a path that collides with an earlier one after ``casefold()``.

    Implicit parent directories count, so ``A/x`` and ``a/y`` collide.
    """
    for depth in range(1, len(parts) + 1):
        prefix = "/".join(parts[:depth])
        entry = (prefix, depth < len(parts) or is_dir)
        known = usage.paths.get(prefix.casefold())
        if known is None:
            usage.paths[prefix.casefold()] = entry
        elif known != entry or not entry[1]:
            # Another spelling, a file where a directory was, or one file twice
            raise HubUnavailable(UNSAFE_MEMBER)


def _check_member(
    member: tarfile.TarInfo, stage: Path, limits: ArchiveLimits, usage: _Usage
) -> tuple[str, ...]:
    """Check one member against the limits and the safety rules.

    Returns the member's path parts. Limits are checked first, so a limit
    violation is reported as such even for a member the rules would refuse.
    """
    usage.members += 1
    if usage.members > limits.max_members:
        raise _limit_error("max_members", limits)
    name_bytes = len(member.name.encode("utf-8"))
    if name_bytes > limits.max_path_bytes:
        raise _limit_error("max_path_bytes", limits)
    usage.total_path_bytes += name_bytes
    if usage.total_path_bytes > limits.max_total_path_bytes:
        raise _limit_error("max_total_path_bytes", limits)
    parts = tuple(member.name.removesuffix("/").split("/"))
    if len(parts) > limits.max_path_depth:
        raise _limit_error("max_path_depth", limits)
    # data_filter allows links that stay inside the stage and only strips
    # setuid/setgid/sticky bits, so both are refused here first.
    if not (member.isfile() or member.isdir()) or member.mode & 0o7000:
        raise HubUnavailable(UNSAFE_MEMBER)
    if not _portable(parts):
        raise HubUnavailable(UNSAFE_MEMBER)
    try:
        tarfile.data_filter(member, str(stage))
    except tarfile.FilterError:
        raise HubUnavailable(UNSAFE_MEMBER) from None
    _record_path(parts, member.isdir(), usage)
    if parts != (DATABASE_NAME,) or not member.isfile():
        raise HubUnavailable(UNSAFE_MEMBER)
    return parts


def _write_member(
    tar: tarfile.TarFile,
    member: tarfile.TarInfo,
    destination: Path,
    limits: ArchiveLimits,
    usage: _Usage,
) -> None:
    """Copy a regular file's bytes; never apply its mode, owner or mtime."""
    if member.size > limits.max_extracted_bytes - usage.extracted_bytes:
        raise _limit_error("max_extracted_bytes", limits)
    if destination.is_symlink() or destination.exists():
        raise HubUnavailable(UNSAFE_MEMBER)
    source = tar.extractfile(member)
    if source is None:
        raise HubUnavailable(MALFORMED_ARCHIVE)
    with source, destination.open("xb") as output:
        remaining = member.size
        while remaining:
            block = source.read(min(_CHUNK, remaining))
            if not block:
                raise HubUnavailable(MALFORMED_ARCHIVE)
            output.write(block)
            remaining -= len(block)
    usage.extracted_bytes += member.size


def extract(archive: Path, stage: Path, *, limits: ArchiveLimits) -> Path:
    """Unpack the hub archive at ``archive`` into ``stage``.

    Returns ``stage / "chunks.db"``. ``stage`` must be an existing directory,
    not a symlink, that nothing else writes to meanwhile. Raises
    ``HubUnavailable`` when the archive breaks one of ``limits`` (the message
    names the ``hub.archive_limits`` key), is malformed, or holds anything but
    one regular ``chunks.db`` file. On failure, ``stage`` may hold partial
    output; the caller removes it.
    """
    if stage.is_symlink() or not stage.is_dir():
        raise HubUnavailable("Hub extraction stage must be a directory, not a symlink")
    usage = _Usage()
    try:
        with gzip.open(archive, "rb") as decompressed:
            output = _BoundedOutput(decompressed, limits)
            guard = _HeaderGuard(output)
            with tarfile.open(
                fileobj=cast(IO[bytes], guard),
                mode="r|",
                encoding="utf-8",
                errors="strict",
            ) as tar:
                for member in tar:
                    parts = _check_member(member, stage, limits, usage)
                    _write_member(tar, member, stage.joinpath(*parts), limits, usage)
                # tarfile ends quietly at a header it cannot parse (such as a
                # bad PAX record); only stopping at the end-of-archive blocks
                # counts as the end.
                if guard.end_offset is None or tar.offset != guard.end_offset:
                    raise HubUnavailable(MALFORMED_ARCHIVE)
            # Read the rest, so the gzip CRC and length are checked and counted.
            while output.read(_CHUNK):
                pass
    except HubUnavailable:
        raise
    except (tarfile.TarError, OSError, ValueError, EOFError, zlib.error):
        raise HubUnavailable(MALFORMED_ARCHIVE) from None
    database = stage / DATABASE_NAME
    if not database.is_file():
        raise HubUnavailable(f"Hub archive does not contain {DATABASE_NAME}")
    return database
