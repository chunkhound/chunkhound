"""Built-in TrueFoundry OAuth 2.0 device-code provider.

TrueFoundry signs a user in with an OAuth 2.0 device-code flow over its own
JSON endpoints (a TrueFoundry gateway behind enterprise SSO cannot use a static
key: access tokens last about seven days and the refresh token rotates on every
use). This module supplies only the three protocol hooks the shared
:class:`~chunkhound.auth.oauth.DeviceFlowOAuthProvider` core asks for; token
storage, freshness, the expiry buffer and refresh serialization stay in the
core.

Two endpoints are used, both relative to the configured control plane:

- ``POST {control_plane}/api/svc/v1/oauth2/device-authorize`` with
  ``{tenantName}`` -- starts the flow.
- ``POST {control_plane}/api/svc/v1/oauth2/token`` with ``grantType`` =
  ``device_code`` or ``refresh_token`` and ``returnJWT: true`` -- exchanges the
  device code, or rotates the tokens.

The control-plane URL, the tenant and the verification hosts are configuration
(``oauth_options``), never constants: the values seen in any one deployment are
environment-specific. Responses are normalised from TrueFoundry's camelCase
keys to the token store's schema here, and an access token that carries no
explicit expiry falls back to its JWT ``exp`` claim so a valid token is not
refreshed on every request.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import webbrowser
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import SecretStr

from chunkhound.auth.base import AuthRequiredError
from chunkhound.auth.oauth import (
    _REJECTION_STATUS_CODES,
    EXPIRY_BUFFER_SECONDS,
    DeviceFlowOAuthProvider,
    RefreshTokenRejectedError,
)
from chunkhound.auth.token_store import TokenStore

__all__ = [
    "DEVICE_AUTHORIZE_PATH",
    "DEFAULT_LOGIN_DEADLINE_SECONDS",
    "DEFAULT_POLL_INTERVAL_SECONDS",
    "DEFAULT_TIMEOUT_SECONDS",
    "TOKEN_PATH",
    "ControlPlaneUnreachableError",
    "DeviceAuthorizationPendingError",
    "TrueFoundryAuth",
    "UnsafeVerificationUrlError",
]

logger = logging.getLogger(__name__)

DEVICE_AUTHORIZE_PATH = "/api/svc/v1/oauth2/device-authorize"
TOKEN_PATH = "/api/svc/v1/oauth2/token"

#: HTTP timeout for the control-plane calls, in seconds.
DEFAULT_TIMEOUT_SECONDS: float = 30.0

#: How long :meth:`TrueFoundryAuth.complete_device_login` polls before giving up.
DEFAULT_LOGIN_DEADLINE_SECONDS: float = 300.0

#: Fallback poll interval when the device-authorize response omits ``interval``.
DEFAULT_POLL_INTERVAL_SECONDS: float = 5.0

#: Never poll faster than this, whatever the server suggests.
MIN_POLL_INTERVAL_SECONDS: float = 1.0

#: HTTP status the token endpoint returns while the user has not yet approved.
PENDING_STATUS = 202

#: TrueFoundry camelCase keys mapped to the token store's schema.
_TOKEN_KEY_MAP = {
    "accessToken": "access_token",
    "refreshToken": "refresh_token",
    "tokenType": "token_type",
}

#: TrueFoundry camelCase device-authorize keys mapped to snake_case.
_DEVICE_KEY_MAP = {
    "deviceCode": "device_code",
    "userCode": "user_code",
    "verificationURIComplete": "verification_uri_complete",
    "verificationUriComplete": "verification_uri_complete",
    "verificationURI": "verification_uri",
    "expiresIn": "expires_in",
}


class DeviceAuthorizationPendingError(Exception):
    """The device flow is not approved yet: the server answered HTTP 202."""


class ControlPlaneUnreachableError(RuntimeError):
    """The TrueFoundry control plane could not be reached (TLS, DNS, timeout).

    Wraps the underlying :class:`httpx.TransportError` (kept as ``__cause__``)
    with the provider name and endpoint, so a TLS failure during login aborts
    with a clear message instead of a bare transport traceback.
    """


class UnsafeVerificationUrlError(ValueError):
    """A verification URL is not https, or its host is not allow-listed."""


def _jwt_expires_at(token: str) -> float | None:
    """Return the ``exp`` claim of a JWT, or ``None`` when it is not readable.

    The signature is not verified -- the key belongs to the identity provider,
    not to us -- so this only reads a hint the server already gave us. A
    malformed token simply yields ``None``.
    """
    parts = token.split(".")
    if len(parts) != 3:
        return None
    payload = parts[1]
    padding = "=" * (-len(payload) % 4)
    try:
        claims = json.loads(base64.urlsafe_b64decode(payload + padding))
    except (ValueError, TypeError):
        return None
    if not isinstance(claims, Mapping):
        return None
    exp = claims.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        return None
    return float(exp)


def _normalise_token_payload(raw: Any) -> dict[str, Any]:
    """Map a TrueFoundry token response onto the token store's schema.

    Prefers an explicit expiry, then a relative ``expiresIn``, then the access
    token's own JWT ``exp`` claim. Leaving ``expires_at`` unset when none is
    available is deliberate: the core then treats the token as stale rather
    than sending it forever.
    """
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"Expected a JSON object from the token endpoint, got {type(raw)!r}"
        )

    record: dict[str, Any] = {}
    for source, target in _TOKEN_KEY_MAP.items():
        value = raw.get(source)
        if value is not None:
            record[target] = str(value)
    # Tolerate a server (or a fake) that already answers in snake_case.
    for key in ("access_token", "refresh_token", "token_type", "scope"):
        if key not in record and raw.get(key) is not None:
            record[key] = str(raw[key])

    expires_at = raw.get("expiresAt", raw.get("expires_at"))
    if expires_at is not None:
        record["expires_at"] = float(expires_at)
    else:
        expires_in = raw.get("expiresIn", raw.get("expires_in"))
        if expires_in is not None:
            record["expires_at"] = time.time() + float(expires_in)
        else:
            access = record.get("access_token")
            if access:
                exp = _jwt_expires_at(access)
                if exp is not None:
                    record["expires_at"] = exp
    return record


def _normalise_device_response(raw: Any) -> dict[str, Any]:
    """Map a TrueFoundry device-authorize response onto snake_case keys."""
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"Expected a JSON object from device-authorize, got {type(raw)!r}"
        )
    device: dict[str, Any] = {}
    for key, value in raw.items():
        device[_DEVICE_KEY_MAP.get(str(key), str(key))] = value
    return device


def _poll_interval(device: Mapping[str, Any]) -> float:
    """Poll interval from a device-authorize response, floored for safety."""
    raw = device.get("interval") if isinstance(device, Mapping) else None
    try:
        interval = float(raw) if raw is not None else DEFAULT_POLL_INTERVAL_SECONDS
    except (TypeError, ValueError):
        interval = DEFAULT_POLL_INTERVAL_SECONDS
    return max(interval, MIN_POLL_INTERVAL_SECONDS)


class TrueFoundryAuth(DeviceFlowOAuthProvider):
    """TrueFoundry's device-code flow as a ChunkHound auth provider.

    Constructed by :func:`chunkhound.auth.resolve.resolve_auth` from the
    ``oauth_options`` of a config section::

        TrueFoundryAuth(
            store,
            control_plane_url="https://ctrl.example.com",
            tenant="my-tenant",
            verification_hosts=["ctrl.example.com"],   # optional
        )

    ``verification_hosts`` defaults to the control plane's own host, because the
    verification URL is served from there. The URL still arrives over the
    network, so it is re-checked (https only, allow-listed host only) before a
    browser is opened.
    """

    name = "truefoundry"
    rotates_refresh_token = True

    def __init__(
        self,
        store: TokenStore,
        *,
        control_plane_url: str | None = None,
        tenant: str | None = None,
        verification_hosts: str | Sequence[str] | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        ssl_verify: bool = True,
        client: httpx.AsyncClient | None = None,
        expiry_buffer: float = EXPIRY_BUFFER_SECONDS,
    ) -> None:
        super().__init__(store, expiry_buffer=expiry_buffer)
        if not control_plane_url:
            raise ValueError(
                "TrueFoundryAuth requires oauth_options.control_plane_url."
            )
        if not tenant:
            raise ValueError("TrueFoundryAuth requires oauth_options.tenant.")
        self._control_plane_url = control_plane_url.rstrip("/")
        self._tenant = tenant
        self._timeout = float(timeout)
        # Honours llm.ssl_verify: False disables verification for a self-signed
        # control plane, and the default (True) uses the platform trust store,
        # which picks up a corporate CA installed via SSL_CERT_FILE.
        self._ssl_verify = bool(ssl_verify)
        self._client = client
        self._verification_hosts = self._resolve_verification_hosts(
            verification_hosts
        )

    def _resolve_verification_hosts(
        self, verification_hosts: str | Sequence[str] | None
    ) -> tuple[str, ...]:
        """Normalise the allow-list, tolerating the string the CLI/env produce.

        ``oauth_options`` is a free-form mapping, so ``--llm-oauth-option
        verification_hosts=sso.acme.io`` and
        ``CHUNKHOUND_LLM_OAUTH_OPTIONS__VERIFICATION_HOSTS`` both arrive as a
        single string. Iterating that string would silently turn the allow-list
        into its characters, so a string is split on commas first. An empty
        result is an error rather than a silent fall-back, because the allow-list
        is the only control on the URL handed to the browser.
        """
        if not verification_hosts:
            control_plane_host = urlparse(self._control_plane_url).hostname
            raw: Sequence[str] = [control_plane_host] if control_plane_host else []
        elif isinstance(verification_hosts, str):
            raw = verification_hosts.split(",")
        else:
            raw = list(verification_hosts)
        hosts = tuple(
            host.strip().lower()
            for host in raw
            if isinstance(host, str) and host.strip()
        )
        if not hosts:
            raise ValueError(
                "oauth_options.verification_hosts must name at least one host."
            )
        return hosts

    # --- verification-URL safety (FR: https only, allow-listed host only) ---

    def validate_verification_url(self, url: str) -> str:
        """Return ``url`` unchanged when it is safe to open, else raise.

        Only ``https`` URLs whose host is on the allow-list are accepted. The
        URL comes from the network, so it is treated as untrusted.
        """
        parsed = urlparse(url)
        if parsed.scheme != "https":
            raise UnsafeVerificationUrlError(
                "Refusing a verification URL that is not https: "
                f"{parsed.scheme or '(no scheme)'}://{parsed.netloc or '?'}."
            )
        # A URL with embedded whitespace or control characters is refused before
        # it reaches the browser: it could smuggle a second argument or a shell
        # fragment into some launchers.
        if any(ord(char) < 0x21 for char in url):
            raise UnsafeVerificationUrlError(
                "Refusing a verification URL containing whitespace or control "
                "characters."
            )
        host = (parsed.hostname or "").lower()
        if not host or host not in self._verification_hosts:
            allowed = ", ".join(self._verification_hosts) or "(none configured)"
            raise UnsafeVerificationUrlError(
                f"Refusing verification URL host {host or '(none)'!r}: not in the "
                f"allow-list ({allowed}). Add it to oauth_options.verification_hosts."
            )
        return url

    def open_verification_url(self, url: str) -> bool:
        """Open an allow-listed https verification URL in the default browser.

        The URL is validated first, then handed to :mod:`webbrowser`, which
        launches the browser without a shell. Returns whether a browser was
        found; a failure to open is never fatal, the user can visit the URL by
        hand.
        """
        safe_url = self.validate_verification_url(url)
        try:
            return webbrowser.open(safe_url)
        except Exception:  # pragma: no cover - platform-specific browser errors
            logger.warning("Could not open the verification URL in a browser.")
            return False

    # --- the three protocol hooks -----------------------------------------

    async def request_device_code(self) -> dict[str, Any]:
        """Start the device flow and return what :meth:`poll_token` needs."""
        response = await self._request(
            DEVICE_AUTHORIZE_PATH, {"tenantName": self._tenant}
        )
        response.raise_for_status()
        return _normalise_device_response(response.json())

    async def poll_token(self, device: Any) -> dict[str, Any]:
        """Exchange a device code for tokens.

        Raises :class:`DeviceAuthorizationPendingError` while the server answers
        HTTP 202, so the caller keeps polling without treating it as an error.
        """
        device_code = None
        if isinstance(device, Mapping):
            device_code = device.get("device_code") or device.get("deviceCode")
        if not device_code:
            raise ValueError(
                "poll_token needs a device_code from request_device_code."
            )

        response = await self._request(
            TOKEN_PATH,
            {
                "grantType": "device_code",
                "deviceCode": device_code,
                "tenantName": self._tenant,
                "returnJWT": True,
            },
        )
        if response.status_code == PENDING_STATUS:
            raise DeviceAuthorizationPendingError()
        response.raise_for_status()
        return _normalise_token_payload(response.json())

    async def refresh(self, refresh_token: SecretStr) -> dict[str, Any]:
        """Rotate the tokens with a (one-time-use) refresh token."""
        response = await self._request(
            TOKEN_PATH,
            {
                "grantType": "refresh_token",
                "refreshToken": refresh_token.get_secret_value(),
                "tenantName": self._tenant,
                "returnJWT": True,
            },
        )
        if response.status_code in _REJECTION_STATUS_CODES:
            raise RefreshTokenRejectedError()
        response.raise_for_status()
        return _normalise_token_payload(response.json())

    # --- interactive login loop (bounded) ----------------------------------

    async def complete_device_login(
        self,
        device: Mapping[str, Any],
        *,
        deadline_seconds: float = DEFAULT_LOGIN_DEADLINE_SECONDS,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> dict[str, Any]:
        """Poll until the user approves, then return the token payload.

        The loop is bounded by ``deadline_seconds``: an always-pending server
        ends in a clear :class:`AuthRequiredError` rather than hanging. The
        interval comes from the device-authorize response, floored at
        :data:`MIN_POLL_INTERVAL_SECONDS` so the server can never make the CLI
        hammer it. ``sleep`` is injectable so tests do not wait in real time.
        """
        interval = _poll_interval(device)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(float(deadline_seconds), 0.0)
        while True:
            try:
                return await self.poll_token(device)
            except DeviceAuthorizationPendingError:
                if loop.time() + interval > deadline:
                    raise AuthRequiredError(
                        "Timed out waiting for the device authorization to be "
                        "approved.",
                        provider=self.name,
                    ) from None
                await sleep(interval)

    # --- transport ---------------------------------------------------------

    async def _request(
        self, path: str, payload: Mapping[str, Any]
    ) -> httpx.Response:
        """POST ``payload`` to the control plane and return the response.

        Uses an injected client when one was supplied (tests pass an
        ``httpx.AsyncClient`` over ``httpx.MockTransport``); otherwise it opens
        a short-lived client per call. A transport failure (TLS, DNS, timeout)
        aborts immediately with a clear message naming the provider and the
        endpoint; the original :class:`httpx.TransportError` is kept as the
        cause. A corporate CA is honored through the default trust store or
        ``llm.ssl_verify``.
        """
        url = f"{self._control_plane_url}{path}"
        try:
            if self._client is not None:
                return await self._client.post(url, json=dict(payload))
            async with httpx.AsyncClient(
                timeout=self._timeout, verify=self._ssl_verify
            ) as client:
                return await client.post(url, json=dict(payload))
        except httpx.TransportError as exc:  # TLS, DNS, connect, timeout
            raise ControlPlaneUnreachableError(
                f"Could not reach the {self.name} control plane at "
                f"{self._control_plane_url}: {exc}"
            ) from exc
