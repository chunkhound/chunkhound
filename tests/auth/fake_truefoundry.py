"""A fake TrueFoundry control plane shared by the auth tests.

Only the TrueFoundry server is faked (over ``httpx.MockTransport``); the
provider, the token store and the OAuth core are the real code. The fake speaks
the two JSON endpoints the provider calls and models the parts of the protocol
that matter for correctness: the device-authorize handshake, the ``202``
"pending" poll answer, one-time-use refresh-token rotation, and rejection of a
spent refresh token.

``make_jwt`` builds an unsigned token with an ``exp`` claim, so the provider's
"read the expiry from the JWT" path can be exercised without a real signer.
"""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import httpx

DEVICE_AUTHORIZE_PATH = "/api/svc/v1/oauth2/device-authorize"
TOKEN_PATH = "/api/svc/v1/oauth2/token"


def make_jwt(exp: float, *, sub: str = "user") -> str:
    """Return an unsigned JWT-shaped token carrying ``exp``."""
    header = {"alg": "none", "typ": "JWT"}
    payload = {"sub": sub, "exp": exp}

    def _seg(data: dict[str, Any]) -> str:
        raw = json.dumps(data, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    return f"{_seg(header)}.{_seg(payload)}.signature"


class FakeTrueFoundry:
    """In-memory TrueFoundry control plane for tests.

    Args:
        tenant: the tenant the device-authorize and token calls must name.
        pending_times: how many ``device_code`` polls answer HTTP 202 before
            approval, to model a user still signing in.
        access_ttl: seconds until the issued access token expires. The token is
            a JWT whose ``exp`` the provider reads; ``0`` issues an
            already-expired token.
        rotates: when False, a refresh does not return a new refresh token
            (used to check the rotating-provider contract elsewhere).
    """

    def __init__(
        self,
        *,
        tenant: str = "acme",
        device_code: str = "device-1",
        user_code: str = "USER-1",
        verification_host: str = "ctrl.example.com",
        verification_scheme: str = "https",
        pending_times: int = 0,
        access_ttl: float = 3600.0,
        rotates: bool = True,
    ) -> None:
        self.tenant = tenant
        self.device_code = device_code
        self.user_code = user_code
        self.verification_host = verification_host
        self.verification_scheme = verification_scheme
        self.pending_times = pending_times
        self.access_ttl = access_ttl
        self.rotates = rotates

        self.requests: list[httpx.Request] = []
        self._refresh_counter = 0
        # The device flow issues "refresh-1"; seeding it here too lets a test
        # start from a stored credential without replaying the device handshake.
        self._valid_refresh: str | None = "refresh-1"

    # --- construction ------------------------------------------------------

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self.transport())

    # --- request bookkeeping ----------------------------------------------

    def token_requests(self) -> list[dict[str, Any]]:
        return [
            json.loads(request.content)
            for request in self.requests
            if request.url.path == TOKEN_PATH
        ]

    # --- server behaviour --------------------------------------------------

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == DEVICE_AUTHORIZE_PATH:
            return self._device_authorize(request)
        if request.url.path == TOKEN_PATH:
            return self._token(request)
        return httpx.Response(404, json={"error": "not found"}, request=request)

    def _device_authorize(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("tenantName") != self.tenant:
            return httpx.Response(
                400, json={"error": "unknown tenant"}, request=request
            )
        verification = (
            f"{self.verification_scheme}://{self.verification_host}"
            f"/device?user_code={self.user_code}"
        )
        return httpx.Response(
            200,
            json={
                "deviceCode": self.device_code,
                "userCode": self.user_code,
                "verificationURIComplete": verification,
                "interval": 1,
                "expiresIn": 600,
            },
            request=request,
        )

    def _token(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tenant = body.get("tenantName")
        if not tenant:
            return httpx.Response(
                400,
                json={"statusCode": 400, "message": "Tenant name is required."},
                request=request,
            )
        if tenant != self.tenant:
            return httpx.Response(
                400,
                json={"statusCode": 400, "message": "unknown tenant"},
                request=request,
            )
        grant = body.get("grantType")

        if grant == "device_code":
            if body.get("deviceCode") != self.device_code:
                return httpx.Response(
                    400, json={"error": "bad device code"}, request=request
                )
            if self.pending_times > 0:
                self.pending_times -= 1
                return httpx.Response(202, json={}, request=request)
            self._valid_refresh = "refresh-1"
            return httpx.Response(
                200, json=self._token_payload("access-1"), request=request
            )

        if grant == "refresh_token":
            if body.get("refreshToken") != self._valid_refresh:
                return httpx.Response(
                    401, json={"error": "invalid refresh token"}, request=request
                )
            self._refresh_counter += 1
            if self.rotates:
                self._valid_refresh = f"refresh-{self._refresh_counter + 1}"
            return httpx.Response(
                200,
                json=self._token_payload(f"access-{self._refresh_counter + 1}"),
                request=request,
            )

        return httpx.Response(400, json={"error": "bad grant"}, request=request)

    def _token_payload(self, access_name: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "accessToken": make_jwt(time.time() + self.access_ttl, sub=access_name),
            "tokenType": "Bearer",
        }
        if self.rotates:
            payload["refreshToken"] = self._valid_refresh
        return payload
