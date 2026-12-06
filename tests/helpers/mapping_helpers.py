"""Shared helpers for language-mapping tests.

A mapping test asserts that a named construct maps to a chunk that carries its
declaration. These helpers bind such an assertion to that chunk, instead of
matching a substring anywhere in the chunk list, so a construct that stops
being captured (or is captured under a different name/type) fails loudly.
"""

from __future__ import annotations

from collections.abc import Iterable

from chunkhound.core.models.chunk import Chunk
from chunkhound.core.types.common import ChunkType


def find_chunk(
    chunks: Iterable[Chunk],
    chunk_type: ChunkType | None = None,
    symbol: str | None = None,
) -> Chunk:
    """Return the first chunk matching ``chunk_type`` and/or ``symbol``.

    Passing only ``chunk_type`` or only ``symbol`` narrows on that field alone;
    passing neither returns the first chunk. Fails with the actual chunk
    inventory when nothing matches, so a mapping change that renames or retypes
    a construct is easy to diagnose.
    """
    candidates = list(chunks)
    matches = [
        chunk
        for chunk in candidates
        if (chunk_type is None or chunk.chunk_type == chunk_type)
        and (symbol is None or chunk.symbol == symbol)
    ]
    assert matches, (
        f"Expected a chunk with chunk_type={chunk_type} symbol={symbol!r}, got: "
        f"{sorted((str(chunk.chunk_type), chunk.symbol) for chunk in candidates)}"
    )
    return matches[0]


def assert_chunk_contains(
    chunks: Iterable[Chunk],
    text: str,
    chunk_type: ChunkType | None = None,
    symbol: str | None = None,
) -> Chunk:
    """Assert the named chunk exists and its code contains ``text``.

    Returns the matched chunk for follow-up assertions.
    """
    chunk = find_chunk(chunks, chunk_type, symbol)
    assert text in chunk.code, (
        f"Expected {text!r} in the {chunk_type} chunk {symbol!r}, code was: "
        f"{chunk.code!r}"
    )
    return chunk
