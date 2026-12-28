"""New-version notification configuration for ChunkHound."""

import os
from typing import Any

from pydantic import BaseModel, Field


class UpdateCheckConfig(BaseModel):
    """Whether ChunkHound checks PyPI for a newer release and says so.

    Configuration can be provided via:
    - The --no-update-check flag, which can only disable the check
    - Configuration files
    - Environment variables (CHUNKHOUND_UPDATE_CHECK__*)
    - Default values
    """

    enabled: bool = Field(
        default=True,
        description=(
            "Check PyPI at most once a day and tell you when a newer stable "
            "ChunkHound release is available. ChunkHound never upgrades itself"
        ),
    )

    @classmethod
    def load_from_env(cls) -> dict[str, Any]:
        """Load update-check config from environment variables."""
        config: dict[str, Any] = {}
        if enabled := os.getenv("CHUNKHOUND_UPDATE_CHECK__ENABLED"):
            config["enabled"] = enabled.strip().lower() in ("true", "1", "yes")
        return config

    @classmethod
    def extract_cli_overrides(cls, args: Any) -> dict[str, Any]:
        """Extract update-check config from CLI arguments."""
        if getattr(args, "no_update_check", False) is True:
            return {"enabled": False}
        return {}
