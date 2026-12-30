"""Hub settings: the manifest URL, the download deadline and the archive limits.

No command reads this section yet; the hub client uses it once it lands.
"""

import json
import os
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


@dataclass(frozen=True)
class ArchiveLimits:
    """Finite budgets for unpacking a hub archive, taken from ``HubConfig``."""

    max_members: int
    max_path_depth: int
    max_path_bytes: int
    max_total_path_bytes: int
    max_extracted_bytes: int
    max_decompressed_bytes: int


def _limit(default: int, description: str) -> Any:
    return Field(default=default, strict=True, gt=0, description=description)


class HubConfig(BaseModel):
    """Where the hub manifest lives, how long a download may take, and the
    limits for unpacking an archive.

    The archive limits are plain fields rather than a nested model: remote
    config rules only validate keys two levels deep (``hub.<field>``).
    Environment values arrive as text and are decoded before validation, so a
    limit that is not a positive integer is refused like one from a file.
    """

    model_config = ConfigDict(extra="forbid")

    # The URL may carry an access token, so it stays out of repr().
    url: str | None = Field(
        default=None,
        repr=False,
        description="URL of the hub manifest. Unset or blank means no hub.",
    )
    download_timeout_seconds: float = Field(
        default=3600.0,
        strict=True,
        gt=0,
        allow_inf_nan=False,
        description="Seconds a whole archive download may take.",
    )
    archive_max_members: int = _limit(
        100_000, "Most files and directories an archive may contain."
    )
    archive_max_path_depth: int = _limit(
        32, "Most directory levels in one archive member's path."
    )
    archive_max_path_bytes: int = _limit(
        4096, "Longest archive member path, in UTF-8 bytes."
    )
    archive_max_total_path_bytes: int = _limit(
        32 * 1024 * 1024, "Total UTF-8 bytes of all archive member paths."
    )
    archive_max_extracted_bytes: int = _limit(
        32 * 1024**3, "Most bytes an archive may extract to disk."
    )
    archive_max_decompressed_bytes: int = _limit(
        40 * 1024**3, "Most bytes the archive stream may decompress to."
    )

    @field_validator("url", mode="before")
    @classmethod
    def empty_is_missing(cls, value: object) -> object:
        """Treat a blank URL as unset."""
        return None if isinstance(value, str) and not value.strip() else value

    @property
    def archive_limits(self) -> ArchiveLimits:
        """The archive limits as one value for the extraction code."""
        return ArchiveLimits(
            max_members=self.archive_max_members,
            max_path_depth=self.archive_max_path_depth,
            max_path_bytes=self.archive_max_path_bytes,
            max_total_path_bytes=self.archive_max_total_path_bytes,
            max_extracted_bytes=self.archive_max_extracted_bytes,
            max_decompressed_bytes=self.archive_max_decompressed_bytes,
        )

    @classmethod
    def load_from_env(cls) -> dict[str, Any]:
        """Read hub settings from ``CHUNKHOUND_HUB__*`` environment variables."""
        result: dict[str, Any] = {}
        if "CHUNKHOUND_HUB__URL" in os.environ:
            result["url"] = os.environ["CHUNKHOUND_HUB__URL"] or None
        timeout_key = "CHUNKHOUND_HUB__DOWNLOAD_TIMEOUT_SECONDS"
        if timeout_key in os.environ:
            raw_timeout = os.environ[timeout_key]
            try:
                result["download_timeout_seconds"] = json.loads(raw_timeout)
            except ValueError:
                # Keep the text so validation reports the invalid value.
                result["download_timeout_seconds"] = raw_timeout
        for name in cls.model_fields:
            key = f"CHUNKHOUND_HUB__{name.upper()}"
            if not name.startswith("archive_") or key not in os.environ:
                continue
            raw = os.environ[key]
            value: int | str = raw
            # Only plain ASCII digits become an int; anything else stays text
            # so validation refuses it instead of int() accepting "1_000".
            if raw.isascii() and raw.isdecimal():
                try:
                    value = int(raw)
                except ValueError:  # more digits than int() converts
                    value = raw
            result[name] = value
        return result
