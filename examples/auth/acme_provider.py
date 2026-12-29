"""Worked example: writing your own ChunkHound OAuth 2 provider.

``AcmeSSO`` is a fictional service used in the authentication guide. It is a
real, runnable provider: the device-authorization flow below is the same three
hooks every provider implements, and the module's test
(``tests/auth/test_auth_acme_example.py``) drives ``chunkhound auth login``
against it with a fake control plane.

A provider is a ``DeviceFlowOAuthProvider`` subclass. The base class owns token
storage, freshness, the five-minute expiry buffer, cross-process refresh
serialization and rotation handling; a provider supplies only:

- ``request_device_code`` -- start the flow, return whatever ``poll_token`` needs;
- ``poll_token`` -- exchange the device code for tokens (raise
  ``DeviceAuthorizationPendingError`` while the user has not approved yet);
- ``refresh`` -- rotate the tokens with a one-time-use refresh token.

Everything else -- the verification-URL allow-list, opening the browser, the
bounded login loop -- is the interactive surface ``chunkhound auth login`` calls.

The class declares the gateway it serves: ``gateway = "openai"`` means "the
OpenAI-compatible endpoint at ``llm.base_url``". Register the provider, and an
``llm`` section with that ``provider`` and ``auth_method: "oauth"`` uses it::

    from chunkhound.auth import register_auth_provider
    register_auth_provider(AcmeSSO.name, AcmeSSO)

    # .chunkhound.json
    # { "llm": { "provider": "openai", "base_url": "https://llm.example.com/v1",
    #            "model": "<model>", "auth_method": "oauth",
    #            "oauth_options": { "control_plane_url": "https://sso.example.com",
    #                               "tenant": "<tenant>" } } }

    # chunkhound auth login
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import webbrowser
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import SecretStr

from chunkhound.auth import (
    AuthRequiredError,
    DeviceAuthorizationPendingError,
    DeviceFlowOAuthProvider,
    RefreshTokenRejectedError,
    TokenStore,
)

logger = logging.getLogger(__name__)

DEVICE_AUTHORIZE_PATH = "/api/svc/v1/oauth2/device-authorize"
TOKEN_PATH = "/api/svc/v1/oauth2/token"
DEFAULT_LOGIN_DEADLINE_SECONDS = 300.0
PENDING_STATUS = 202


class AcmeSSO(DeviceFlowOAuthProvider):
    """A minimal device-code provider, following AcmeSSO's JSON protocol."""

    name = "acme"
    gateway = "openai"

    def __init__(
        self,
        store: TokenStore,
        *,
        control_plane_url: str | None = None,
        tenant: str | None = None,
        verification_hosts: str | Sequence[str] | None = None,
        timeout: float = 30.0,
        ssl_verify: bool = True,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(store)
        if not control_plane_url:
            raise ValueError("AcmeSSO requires oauth_options.control_plane_url.")
        if not tenant:
            raise ValueError("AcmeSSO requires oauth_options.tenant.")
        self._control_plane_url = control_plane_url.rstrip("/")
        self._tenant = tenant
        self._timeout = float(timeout)
        self._ssl_verify = bool(ssl_verify)
        self._client = client
        if isinstance(verification_hosts, str):
            hosts = verification_hosts.split(",")
        elif verification_hosts:
            hosts = list(verification_hosts)
        else:
            host = urlparse(self._control_plane_url).hostname
            hosts = [host] if host else []
        self._verification_hosts = tuple(
            host.strip().lower()
            for host in hosts
            if isinstance(host, str) and host.strip()
        )
        if not self._verification_hosts:
            raise ValueError("AcmeSSO needs at least one verification host.")

    # --- the three hooks ----------------------------------------------------

    async def request_device_code(self) -> dict[str, Any]:
        response = await self._post(
            DEVICE_AUTHORIZE_PATH, {"tenantName": self._tenant}
        )
        response.raise_for_status()
        raw = response.json()
        return {
            "device_code": raw["deviceCode"],
            "user_code": raw["userCode"],
            "verification_uri_complete": raw["verificationURIComplete"],
            "interval": raw.get("interval", 5),
        }

    async def poll_token(self, device: Any) -> dict[str, Any]:
        response = await self._post(
            TOKEN_PATH,
            {
                "grantType": "device_code",
                "deviceCode": device["device_code"],
                "tenantName": self._tenant,
                "returnJWT": True,
            },
        )
        if response.status_code == PENDING_STATUS:
            raise DeviceAuthorizationPendingError()
        response.raise_for_status()
        return self._normalise(response.json())

    async def refresh(self, refresh_token: SecretStr) -> dict[str, Any]:
        response = await self._post(
            TOKEN_PATH,
            {
                "grantType": "refresh_token",
                "refreshToken": refresh_token.get_secret_value(),
                "tenantName": self._tenant,
                "returnJWT": True,
            },
        )
        if response.status_code in (400, 401, 403):
            raise RefreshTokenRejectedError()
        response.raise_for_status()
        return self._normalise(response.json())

    # --- the interactive surface the CLI calls ------------------------------

    def validate_verification_url(self, url: str) -> str:
        """Accept only an allow-listed https URL; the value comes from the network."""
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme != "https":
            raise ValueError(f"Refusing a non-https verification URL: {url!r}")
        if any(ord(char) < 0x21 for char in url):
            raise ValueError("Refusing a verification URL with whitespace.")
        if not host or host not in self._verification_hosts:
            raise ValueError(
                f"Refusing verification host {host!r}; add it to "
                "oauth_options.verification_hosts."
            )
        return url

    def open_verification_url(self, url: str) -> bool:
        try:
            return webbrowser.open(self.validate_verification_url(url))
        except Exception:  # pragma: no cover - platform browser errors
            return False

    async def complete_device_login(
        self,
        device: Mapping[str, Any],
        *,
        deadline_seconds: float = DEFAULT_LOGIN_DEADLINE_SECONDS,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> dict[str, Any]:
        """Poll until approval, bounded so an idle server cannot hang the CLI."""
        interval = max(float(device.get("interval") or 5), 1.0)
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

    # --- helpers ------------------------------------------------------------

    def _normalise(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        record: dict[str, Any] = {}
        for source, target in (
            ("accessToken", "access_token"),
            ("refreshToken", "refresh_token"),
            ("tokenType", "token_type"),
            ("scope", "scope"),
        ):
            if raw.get(source) is not None:
                record[target] = str(raw[source])
        # The server answers with a JWT and no explicit lifetime, so fall back to
        # the token's own ``exp`` claim (see the guide). Without an expiry the
        # base class treats the token as stale and refreshes on every request.
        if raw.get("expiresAt") is not None:
            record["expires_at"] = float(raw["expiresAt"])
        elif (exp := self._jwt_expires_at(record.get("access_token"))) is not None:
            record["expires_at"] = exp
        return record

    @staticmethod
    def _jwt_expires_at(token: Any) -> float | None:
        """Read an unsigned JWT's ``exp`` claim, or ``None`` if it is not one."""
        if not isinstance(token, str):
            return None
        parts = token.split(".")
        if len(parts) != 3:
            return None
        try:
            claims = json.loads(
                base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4))
            )
        except (ValueError, TypeError):
            return None
        exp = claims.get("exp") if isinstance(claims, Mapping) else None
        if isinstance(exp, bool) or not isinstance(exp, (int, float)):
            return None
        return float(exp)

    async def _post(self, path: str, payload: Mapping[str, Any]) -> httpx.Response:
        url = f"{self._control_plane_url}{path}"
        if self._client is not None:
            return await self._client.post(url, json=dict(payload))
        async with httpx.AsyncClient(
            timeout=self._timeout, verify=self._ssl_verify
        ) as client:
            return await client.post(url, json=dict(payload))
