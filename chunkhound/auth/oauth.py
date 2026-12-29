"""Abstract device-flow OAuth 2.0 base class.

The interactive-login, provider-specific parts of a device flow are supplied by
subclasses through three async hooks. Everything else -- reading the store,
deciding whether the access token is still fresh, serializing concurrent
refreshes across processes, rotating one-time refresh tokens and failing over
to :class:`AuthRequiredError` -- lives here, once.

A subclass looks like::

    class AcmeSSO(DeviceFlowOAuthProvider):
        name = "acme"
        gateway = "openai"

        async def request_device_code(self) -> dict:
            ...  # start the flow, return whatever poll_token needs

        async def poll_token(self, device: dict) -> dict:
            ...  # exchange the device code for tokens

        async def refresh(self, refresh_token: SecretStr) -> dict:
            ...  # renew tokens, bearing a rotating refresh token

Token payloads are normalised here regardless of what a subclass returns: a
plain mapping or any object with public attributes becomes the canonical record
persisted by the store. Relative and absolute expiry values are converted to a
float without truncating fractional seconds or treating epoch zero as absent.

Two class attributes describe a provider's token contract:

- ``rotates_refresh_token`` (default ``True``) -- the server issues a new
  refresh token on every refresh, and the old one is spent. A refresh response
  without a replacement token then means the flow is broken, so the provider
  raises :class:`AuthRequiredError` instead of silently reusing a spent token.
- ``allows_non_expiring_tokens`` (default ``False``) -- the server issues
  access tokens with no expiry at all. Without this declaration a stored token
  that carries no ``expires_at`` is treated as stale (refresh, or ask the user
  to log in), never as valid forever.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

import httpx
from pydantic import SecretStr

from chunkhound.auth.base import AuthProvider, AuthRequiredError
from chunkhound.auth.token_store import TokenRecord, TokenStore

__all__ = [
    "DeviceFlowOAuthProvider",
    "RefreshTokenRejectedError",
    "EXPIRY_BUFFER_SECONDS",
]

logger = logging.getLogger(__name__)

#: Refresh this many seconds before the access token actually expires.
EXPIRY_BUFFER_SECONDS: float = 300.0

#: Keys copied verbatim from a hook payload into the stored record.
_PASSTHROUGH_KEYS = ("access_token", "refresh_token", "token_type", "scope")

#: Refresh-token rejections the base class maps onto ``AuthRequiredError`` when
#: a subclass lets the HTTP error escape instead of raising
#: :class:`RefreshTokenRejectedError`.
_REJECTION_STATUS_CODES = frozenset({400, 401, 403})


class RefreshTokenRejectedError(Exception):
    """Raised by a subclass ``refresh()`` when the refresh token is no longer valid.

    A rejected refresh (expired or revoked token) is turned into
    :class:`AuthRequiredError` by :meth:`DeviceFlowOAuthProvider.get_token`, so
    the user is told to log in again rather than prompted mid-request.
    """


def _coerce_token_payload(payload: Any) -> TokenRecord:
    """Normalise a hook's return value into the store's canonical record.

    Accepts any mapping or a plain object exposing public attributes. Relative
    expiry is resolved once here, preserving fractional seconds; an explicit
    ``expires_at`` takes precedence and epoch zero remains a valid value.
    """
    if isinstance(payload, Mapping):
        params = dict(payload)
    elif hasattr(payload, "__dict__"):
        params = {k: v for k, v in vars(payload).items() if not k.startswith("_")}
    else:
        raise TypeError(
            f"Token payload must be a mapping or token object, got {type(payload)!r}"
        )

    record = TokenRecord()
    for key in _PASSTHROUGH_KEYS:
        value = params.get(key)
        if value is not None:
            record[key] = str(value)

    expires_at = params.get("expires_at")
    if expires_at is None:
        expires_in = params.get("expires_in")
        if expires_in is not None:
            expires_at = time.time() + float(expires_in)
    if expires_at is not None:
        record["expires_at"] = float(expires_at)

    return record


class DeviceFlowOAuthProvider(AuthProvider):
    """Shared device-flow token handling; subclasses supply the three hooks.

    ``name`` is the registry key and the credential file name; every concrete
    subclass must set it. An intermediate abstract base may leave it for its
    concrete subclasses. ``gateway`` (see :class:`AuthProvider`) names the
    ``llm.provider`` that selects this provider in configuration.
    """

    name: ClassVar[str]

    #: Whether the server rotates the refresh token on every refresh. When true a
    #: refresh response without a replacement token is treated as a broken flow
    #: rather than as permission to reuse the now-spent token.
    rotates_refresh_token: ClassVar[bool] = True

    #: Whether the server issues access tokens that never expire. Off by default,
    #: so a record without ``expires_at`` is treated as stale.
    allows_non_expiring_tokens: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if inspect.isabstract(cls):
            # An intermediate abstract base (for example one that only adds a
            # hook) may leave ``name`` for its concrete subclasses to declare,
            # so only a concrete provider is required to set it.
            return
        name = getattr(cls, "name", None)
        if not isinstance(name, str) or not name:
            raise TypeError(
                f"{cls.__name__} must declare a non-empty string `name` class "
                "attribute; it is the registry key and credential file name."
            )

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

        Raise :class:`RefreshTokenRejectedError` when the server rejects the
        token. An ``httpx.HTTPStatusError`` with a 400/401/403 status is also
        understood as a rejection, so a provider may let it escape.
        """

    async def get_token(self) -> str:
        """Return a valid access token, refreshing silently if needed.

        Returns the stored access token when it is valid and outside the expiry
        buffer. Otherwise it takes the in-process and cross-process locks,
        re-reads the store (another process may already have refreshed), and --
        if a refresh is still needed -- performs exactly one refresh and saves
        the result. A rejected refresh raises :class:`AuthRequiredError`; the
        method never prompts.

        The cross-process lock is acquired asynchronously, so waiting for
        another process never stalls the event loop.
        """
        token = self._fresh_access_token(await asyncio.to_thread(self.store.load))
        if token is not None:
            return token

        async with self._lock():
            # Re-read under the lock: a concurrent process may have rotated the
            # token between the first read and acquiring the lock. The file read
            # runs off the event loop, like the write below, so a slow filesystem
            # never stalls other coroutines.
            async with self.store.async_lock():
                tokens = await asyncio.to_thread(self.store.load)
                token = self._fresh_access_token(tokens)
                if token is not None:
                    return token
                return await self._refresh(tokens)

    def save_login(self, payload: Any) -> None:
        """Persist the token payload an interactive login produced.

        The payload is normalised by :func:`_coerce_token_payload` -- the same
        path a silent refresh uses -- so the CLI does not reach into private
        helpers, and the two writers cannot drift. Takes the store lock through
        :meth:`TokenStore.save`.
        """
        self.store.save(_coerce_token_payload(payload))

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
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in _REJECTION_STATUS_CODES:
                raise
            raise AuthRequiredError(
                "The refresh token was rejected.", provider=self.name
            ) from None

        record = _coerce_token_payload(payload)
        access = record.get("access_token")
        if not access:
            raise AuthRequiredError(
                "The refresh response contained no access token.", provider=self.name
            )
        if not record.get("refresh_token"):
            if self.rotates_refresh_token:
                # The spent token is gone server-side, so reusing it would fail
                # on the next refresh with an opaque error. Ask for a login now.
                raise AuthRequiredError(
                    "The refresh response did not include a new refresh token "
                    "for a rotating provider.",
                    provider=self.name,
                )
            record["refresh_token"] = str(refresh_token)

        # Merge the refreshed fields over the record loaded from the store rather
        # than replacing it: a refresh response normally carries only the access
        # token, so a whole-file overwrite would silently drop fields saved at
        # login (id_token, client metadata, ...). ``expires_at`` is removed from
        # the base first so it always reflects *this* refresh, never the previous
        # token; if the response carries no expiry the record ends up without one
        # (treated as stale unless the provider allows non-expiring tokens).
        merged = dict(tokens)
        merged.pop("expires_at", None)
        merged.update(record)
        # Write without re-locking: the caller already holds the store lock.
        await asyncio.to_thread(self.store.save_unlocked, merged)
        logger.debug(
            "Refreshed the access token for provider %s (expires_at=%s)",
            self.name,
            merged.get("expires_at"),
        )
        return str(access)

    def _fresh_access_token(self, tokens: dict[str, Any] | None) -> str | None:
        """Return the stored access token when it is usable, else ``None``.

        A record with no expiry information is only usable when the provider
        declares :attr:`allows_non_expiring_tokens`; otherwise it is treated as
        stale so the token is refreshed (or the user is asked to log in) rather
        than sent forever.
        """
        if not tokens:
            return None
        access = tokens.get("access_token")
        if not access:
            return None
        expires_at = tokens.get("expires_at")
        if expires_at is None:
            return str(access) if self.allows_non_expiring_tokens else None
        if time.time() < float(expires_at) - self._expiry_buffer:
            return str(access)
        return None

    def _lock(self) -> asyncio.Lock:
        """Lazily-created in-process lock serialising callers on one event loop."""
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        return self._async_lock
