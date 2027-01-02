"""Builders for valid and malicious hub archives, written as real tar.gz files."""

import gzip
import io
import tarfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Member:
    """One tar member: a header and, for regular files, its bytes."""

    name: str
    data: bytes = b""
    kind: bytes = tarfile.REGTYPE
    mode: int = 0o644
    linkname: str = ""
    zeros: int = 0  # write this many zero bytes instead of ``data``
    pax_headers: dict[str, str] | None = None

    def info(self) -> tarfile.TarInfo:
        info = tarfile.TarInfo(self.name)
        info.type = self.kind
        info.mode = self.mode
        info.linkname = self.linkname
        info.mtime = 0
        info.size = (self.zeros or len(self.data)) if info.isreg() else 0
        if self.pax_headers:
            info.pax_headers = dict(self.pax_headers)
        return info


class _Zeros(io.RawIOBase):
    """A stream of zero bytes, so large members need no memory."""

    def readinto(self, buffer: bytearray) -> int:  # type: ignore[override]
        buffer[:] = bytes(len(buffer))
        return len(buffer)

    def readable(self) -> bool:
        return True


def database(data: bytes = b"a duckdb file") -> Member:
    return Member("chunks.db", data)


def _add(output: io.IOBase, members: list[Member]) -> None:
    with tarfile.open(fileobj=output, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for member in members:
            info = member.info()
            source = _Zeros() if member.zeros else io.BytesIO(member.data)
            tar.addfile(info, source if info.isreg() else None)


def tar_bytes(members: list[Member]) -> bytes:
    """The uncompressed tar, ending with the end-of-archive blocks."""
    buffer = io.BytesIO()
    _add(buffer, members)
    return buffer.getvalue()


def write_archive(path: Path, members: list[Member] | bytes) -> Path:
    """Write members, or raw tar bytes, as a gzip-compressed archive."""
    with gzip.open(path, "wb") as output:
        if isinstance(members, bytes):
            output.write(members)
        else:
            _add(output, members)
    return path


def header(name: str, *, kind: bytes, size: int) -> bytes:
    """A ustar header block with any type and size, and a valid checksum."""
    block = bytearray(tarfile.TarInfo(name).tobuf(tarfile.USTAR_FORMAT))
    block[124:136] = b"%011o\0" % size
    block[156:157] = kind
    return with_checksum(block)


def with_checksum(block: bytearray) -> bytes:
    block[148:156] = b" " * 8
    block[148:156] = b"%06o\0 " % sum(block)
    return bytes(block)


def pax_record(key: str, value: str) -> bytes:
    """One PAX record, ``"<length> key=value\\n"``, with its own length counted."""
    body = f" {key}={value}\n".encode()
    length = len(body) + 1
    while len(str(length)) + len(body) != length:
        length += 1
    return str(length).encode() + body


def pad(data: bytes) -> bytes:
    return data + bytes(-len(data) % 512)
