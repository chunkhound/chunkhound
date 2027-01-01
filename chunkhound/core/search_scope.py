"""Validation and normalization for chunk and language search filters."""

from collections.abc import Sequence

from chunkhound.core.types.common import ChunkType, Language


def normalize_scope_filters(
    chunk_types: Sequence[str] | None,
    languages: Sequence[str] | None,
    *,
    deduplicate: bool = False,
) -> tuple[list[str] | None, list[str] | None]:
    """Normalize search filters and reject values that cannot match.

    ``deduplicate`` is useful at SQL boundaries, where repeated values have no
    meaning. It defaults to preserving the caller's order and multiplicity so
    callers that pass filters through unchanged retain their existing behavior.
    """

    def normalize(
        name: str,
        values: Sequence[str] | None,
        enum: type[ChunkType] | type[Language],
    ) -> list[str] | None:
        if not values:
            return None

        normalized = [value.strip().lower() for value in values]
        if deduplicate:
            normalized = list(dict.fromkeys(normalized))

        valid = {member.value for member in enum}
        if unknown := sorted(set(normalized) - valid):
            raise ValueError(
                f"Unknown {name}: {', '.join(unknown)}. "
                f"Valid values: {', '.join(sorted(valid))}."
            )
        return normalized

    return normalize("chunk_types", chunk_types, ChunkType), normalize(
        "languages", languages, Language
    )
