"""Hub settings: the manifest URL, the download deadline and the archive limits.

No command reads this section yet; the hub client uses it once it lands.
"""

import json
import os
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ._utils import _parse_env_bool


class ArchiveLimits(BaseModel):
    """Finite budgets for unpacking a hub archive.

    Environment values arrive as text and are decoded before validation, so a
    value that is not a positive integer is refused like one from a file.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_members: int = Field(default=100_000, strict=True, gt=0)
    max_path_depth: int = Field(default=32, strict=True, gt=0)
    max_path_bytes: int = Field(default=4096, strict=True, gt=0)
    max_total_path_bytes: int = Field(default=32 * 1024 * 1024, strict=True, gt=0)
    max_extracted_bytes: int = Field(default=32 * 1024**3, strict=True, gt=0)
    max_decompressed_bytes: int = Field(default=40 * 1024**3, strict=True, gt=0)


class HubConfig(BaseModel):
    """Where the hub manifest lives and how long a download may take."""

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
    allow_insecure_http: bool = Field(
        default=False,
        strict=True,
        description=(
            "Allow cleartext http, and private or internal addresses, for the "
            "configured hub origin only. Off by default: hub traffic must use "
            "https to public addresses, except to loopback."
        ),
    )
    archive_limits: ArchiveLimits = Field(
        default_factory=ArchiveLimits,
        description=(
            "Limits for unpacking a downloaded archive: `max_members`, "
            "`max_path_depth`, `max_path_bytes`, `max_total_path_bytes`, "
            "`max_extracted_bytes` and `max_decompressed_bytes`."
        ),
    )

    @field_validator("url", mode="before")
    @classmethod
    def empty_is_missing(cls, value: object) -> object:
        """Treat a blank URL as unset."""
        return None if isinstance(value, str) and not value.strip() else value

    @classmethod
    def load_from_env(cls) -> dict[str, Any]:
        """Read hub settings from ``CHUNKHOUND_HUB__*`` environment variables."""
        result: dict[str, Any] = {}
        if "CHUNKHOUND_HUB__URL" in os.environ:
            result["url"] = os.environ["CHUNKHOUND_HUB__URL"] or None
        insecure_key = "CHUNKHOUND_HUB__ALLOW_INSECURE_HTTP"
        if insecure_key in os.environ:
            raw_insecure = os.environ[insecure_key]
            parsed = _parse_env_bool(raw_insecure)
            # Keep unrecognized text so validation reports it.
            result["allow_insecure_http"] = raw_insecure if parsed is None else parsed
        timeout_key = "CHUNKHOUND_HUB__DOWNLOAD_TIMEOUT_SECONDS"
        if timeout_key in os.environ:
            raw_timeout = os.environ[timeout_key]
            try:
                result["download_timeout_seconds"] = json.loads(raw_timeout)
            except ValueError:
                # Keep the text so validation reports the invalid value.
                result["download_timeout_seconds"] = raw_timeout
        limits: dict[str, int | str] = {}
        for name in ArchiveLimits.model_fields:
            key = f"CHUNKHOUND_HUB__ARCHIVE_LIMITS__{name.upper()}"
            if key not in os.environ:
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
            limits[name] = value
        if limits:
            result["archive_limits"] = limits
        return result
