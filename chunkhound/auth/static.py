"""Static API-key authentication: today's ``api_key`` mode behind the interface.

:class:`ApiKeyAuth` wraps a fixed key that the user configured. It performs no
network I/O and never refreshes, so it is the safe default that keeps existing
installations behaving exactly as before.
"""

from __future__ import annotations

from pydantic import SecretStr

from chunkhound.auth.base import AuthProvider

__all__ = ["ApiKeyAuth"]


class ApiKeyAuth(AuthProvider):
    """An :class:`AuthProvider` that always returns the configured API key.

    The key is held as a :class:`~pydantic.SecretStr` so it cannot leak through
    ``repr()`` or logs.
    """

    def __init__(self, api_key: str) -> None:
        self._api_key = SecretStr(api_key)

    async def get_token(self) -> str:
        """Return the configured key unchanged; never refreshes, never prompts."""
        return self._api_key.get_secret_value()

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
