"""Abstract device-flow OAuth 2.0 base class.

The interactive-login, provider-specific parts of a device flow are supplied by
subclasses through three async hooks. Everything else -- reading the store,
deciding whether the access token is still fresh, serializing concurrent
refreshes across processes, rotating one-time refresh tokens and failing over
to :class:`AuthRequiredError` -- lives here, once.

A subclass looks like::

    class AcmeSSO(DeviceFlowOAuthProvider):
        name = "acme"

        async def request_device_code(self) -> dict:
            ...  # start the flow, return whatever poll_token needs

        async def poll_token(self, device: dict) -> dict:
            ...  # exchange the device code for tokens

        async def refresh(self, refresh_token: SecretStr) -> dict:
            ...  # renew tokens, bearing a rotating refresh token

Token payloads may be plain mappings or Authlib ``OAuth2Token`` objects; both
are normalised to the canonical record persisted by the store. This keeps the
base class usable whichever token-handling choice a provider settles on.
"""

from __future__ import annotations

import asyncio
import time
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import SecretStr

from chunkhound.auth.base import AuthProvider, AuthRequiredError
from chunkhound.auth.token_store import TokenStore

__all__ = [
    "DeviceFlowOAuthProvider",
    "RefreshTokenRejectedError",
    "EXPIRY_BUFFER_SECONDS",
]

#: Refresh this many seconds before the access token actually expires.
EXPIRY_BUFFER_SECONDS: float = 300.0

#: Keys copied verbatim from a hook payload into the stored record.
_PASSTHROUGH_KEYS = ("access_token", "refresh_token", "token_type", "scope")


class RefreshTokenRejectedError(Exception):
    """Raised by a subclass ``refresh()`` when the refresh token is no longer valid.

    A rejected refresh (expired or revoked token) is turned into
    :class:`AuthRequiredError` by :meth:`DeviceFlowOAuthProvider.get_token`, so
    the user is told to log in again rather than prompted mid-request.
    """


def _coerce_token_payload(payload: Any) -> dict[str, Any]:
    """Normalise a hook's return value into the store's canonical record.

    Accepts any mapping -- including Authlib's ``OAuth2Token``, which is a
    ``dict`` subclass -- as well as plain objects exposing ``__dict__``. Expiry
    is expressed as an absolute ``expires_at`` epoch when possible, derived from
    ``expires_in`` otherwise.
    """
    if isinstance(payload, Mapping):
        raw: dict[str, Any] = dict(payload)
    elif hasattr(payload, "__dict__"):
        raw = {k: v for k, v in vars(payload).items() if not k.startswith("_")}
    else:
        raise TypeError(
            f"Token payload must be a mapping or token object, got {type(payload)!r}"
        )

    record: dict[str, Any] = {}
    for key in _PASSTHROUGH_KEYS:
        value = raw.get(key)
        if value is not None:
            record[key] = str(value)

    expires_at = raw.get("expires_at")
    if expires_at is None:
        expires_in = raw.get("expires_in")
        if expires_in is not None:
            expires_at = time.time() + float(expires_in)
    if expires_at is not None:
        record["expires_at"] = float(expires_at)

    return record


class DeviceFlowOAuthProvider(AuthProvider):
    """Shared device-flow token handling; subclasses supply the three hooks.

    ``name`` is the registry key used to select this provider in configuration.
    """

    name: ClassVar[str]

    def __init__(
        self,
        store: TokenStore,
        *,
        expiry_buffer: float = EXPIRY_BUFFER_SECONDS,
    ) -> None:
        self.store = store
        self._expiry_buffer = float(expiry_buffer)
        self._async_lock: asyncio.Lock | None = None

    @abstractmethod
    async def request_device_code(self) -> Any:
        """Start the device flow and return the value passed to :meth:`poll_token`."""

    @abstractmethod
    async def poll_token(self, device: Any) -> Any:
        """Exchange the device code for a token payload."""

    @abstractmethod
    async def refresh(self, refresh_token: SecretStr) -> Any:
        """Renew tokens using a (one-time-use) refresh token.

        Raise :class:`RefreshTokenRejectedError` when the server rejects the token.
        """

    async def get_token(self) -> str:
        """Return a valid access token, refreshing silently if needed.

        Returns the stored access token when it is valid and outside the expiry
        buffer. Otherwise it takes the in-process and cross-process locks,
        re-reads the store (another process may already have refreshed), and --
        if a refresh is still needed -- performs exactly one refresh and saves
        the result. A rejected refresh raises :class:`AuthRequiredError`; the
        method never prompts.
        """
        token = self._fresh_access_token(self.store.load())
        if token is not None:
            return token

        async with self._lock():
            # Re-read under the lock: a concurrent process may have rotated the
            # token between the first read and acquiring the lock.
            with self.store.lock():
                tokens = self.store.load()
                token = self._fresh_access_token(tokens)
                if token is not None:
                    return token
                return await self._refresh(tokens)

    async def _refresh(self, tokens: dict[str, Any] | None) -> str:
        if not tokens:
            raise AuthRequiredError(
                "No stored credentials for this provider.", provider=self.name
            )

        refresh_token = tokens.get("refresh_token")
        if not refresh_token:
            raise AuthRequiredError(
                "The stored credential has no refresh token.", provider=self.name
            )

        try:
            payload = await self.refresh(SecretStr(str(refresh_token)))
        except RefreshTokenRejectedError:
            raise AuthRequiredError(
                "The refresh token was rejected.", provider=self.name
            ) from None

        record = _coerce_token_payload(payload)
        access = record.get("access_token")
        if not access:
            raise AuthRequiredError(
                "The refresh response contained no access token.", provider=self.name
            )
        # A rotating refresh token replaces the spent one; keep the old value
        # only if the server did not issue a new one.
        if not record.get("refresh_token"):
            record["refresh_token"] = str(refresh_token)
        self.store.save(record)
        return str(access)

    def _fresh_access_token(self, tokens: dict[str, Any] | None) -> str | None:
        """Return the stored access token when it is usable, else ``None``.

        A record without expiry information is treated as non-expiring, since
        nothing indicates it has gone stale.
        """
        if not tokens:
            return None
        access = tokens.get("access_token")
        if not access:
            return None
        expires_at = tokens.get("expires_at")
        if expires_at is None:
            return str(access)
        if time.time() < float(expires_at) - self._expiry_buffer:
            return str(access)
        return None

    def _lock(self) -> asyncio.Lock:
        """Lazily-created in-process lock serialising callers on one event loop."""
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        return self._async_lock
