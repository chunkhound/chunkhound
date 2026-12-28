"""Contract tests for the built-in TrueFoundry provider (Phase B, step 4).

Everything TrueFoundry-specific is exercised against the shared fake control
plane in ``fake_truefoundry``; the token store and the OAuth core are the real
code. Covered: the device-authorize handshake, the HTTP 202 "pending" poll, an
approved poll, one-time-use refresh-token rotation, a rejected refresh, reading
the expiry from a JWT when the response omits one, the verification-URL
allow-list, the shell-free browser open, a request timeout, and the constructor
guards.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import httpx
import pytest

from chunkhound.auth import (
    AuthRequiredError,
    ControlPlaneUnreachableError,
    DeviceAuthorizationPendingError,
    TokenStore,
    TrueFoundryAuth,
    UnsafeVerificationUrlError,
)
from tests.auth.fake_truefoundry import (
    DEVICE_AUTHORIZE_PATH,
    FakeTrueFoundry,
)


def _provider(
    tmp_path,
    server: FakeTrueFoundry,
    *,
    verification_hosts=None,
    tenant: str = "acme",
    **kwargs,
) -> TrueFoundryAuth:
    store = TokenStore(tmp_path / "truefoundry.json")
    return TrueFoundryAuth(
        store,
        control_plane_url="https://ctrl.example.com",
        tenant=tenant,
        verification_hosts=verification_hosts,
        client=server.client(),
        **kwargs,
    )


# --- device-authorize handshake ---------------------------------------------


async def test_request_device_code_normalises_the_response(tmp_path) -> None:
    """The device-authorize call maps camelCase keys to snake_case."""
    server = FakeTrueFoundry()
    provider = _provider(tmp_path, server)

    device = await provider.request_device_code()

    assert device["device_code"] == "device-1"
    assert device["user_code"] == "USER-1"
    assert device["verification_uri_complete"].startswith("https://ctrl.example.com/")
    assert device["expires_in"] == 600
    assert server.requests[0].url.path == DEVICE_AUTHORIZE_PATH


async def test_request_device_code_raises_on_an_http_error(tmp_path) -> None:
    """A non-2xx device-authorize answer is an error, not a silent empty flow."""
    server = FakeTrueFoundry(tenant="other")
    provider = _provider(tmp_path, server, tenant="acme")

    with pytest.raises(httpx.HTTPStatusError):
        await provider.request_device_code()


# --- pending (202) then success ---------------------------------------------


async def test_poll_token_raises_pending_until_approved(tmp_path) -> None:
    """HTTP 202 means 'keep polling'; the next call returns the tokens."""
    server = FakeTrueFoundry(pending_times=1)
    provider = _provider(tmp_path, server)
    device = await provider.request_device_code()

    with pytest.raises(DeviceAuthorizationPendingError):
        await provider.poll_token(device)

    tokens = await provider.poll_token(device)

    assert tokens["access_token"]
    assert tokens["refresh_token"] == "refresh-1"
    # The token endpoint saw device_code with tenantName and returnJWT set.
    assert server.token_requests() == [
        {
            "grantType": "device_code",
            "deviceCode": "device-1",
            "tenantName": "acme",
            "returnJWT": True,
        },
        {
            "grantType": "device_code",
            "deviceCode": "device-1",
            "tenantName": "acme",
            "returnJWT": True,
        },
    ]


async def test_poll_token_requires_a_device_code(tmp_path) -> None:
    """A device payload without a code is a programming error, not a 400."""
    provider = _provider(tmp_path, FakeTrueFoundry())

    with pytest.raises(ValueError):
        await provider.poll_token({})


# --- the stored token is served without a refresh ---------------------------


async def test_valid_token_is_served_from_the_store(tmp_path) -> None:
    """A freshly polled token is used without hitting the token endpoint again."""
    server = FakeTrueFoundry()
    provider = _provider(tmp_path, server)
    device = await provider.request_device_code()
    tokens = await provider.poll_token(device)
    provider.store.save(tokens)

    before = len(server.requests)
    assert await provider.get_token() == tokens["access_token"]
    assert len(server.requests) == before


# --- rotation and rejection -------------------------------------------------


async def test_refresh_rotates_the_refresh_token(tmp_path) -> None:
    """A refresh returns a new access token and a new, stored refresh token."""
    server = FakeTrueFoundry()
    provider = _provider(tmp_path, server)
    provider.store.save(
        {
            "access_token": "expired",
            "refresh_token": "refresh-1",
            "expires_at": time.time() - 1,
        }
    )

    token = await provider.get_token()

    stored = provider.store.load()
    assert stored is not None
    assert token == stored["access_token"]
    assert stored["refresh_token"] == "refresh-2"
    assert server.token_requests()[-1] == {
        "grantType": "refresh_token",
        "refreshToken": "refresh-1",
        "tenantName": "acme",
        "returnJWT": True,
    }


async def test_poll_token_rejects_mismatched_tenant(tmp_path) -> None:
    """The token endpoint rejects device-code polls for the wrong tenant."""
    server = FakeTrueFoundry(tenant="other")
    provider = _provider(tmp_path, server, tenant="acme")

    with pytest.raises(httpx.HTTPStatusError) as excinfo:
        await provider.poll_token({"device_code": "device-1"})

    assert excinfo.value.response.status_code == 400


async def test_refresh_rejects_mismatched_tenant(tmp_path) -> None:
    """The token endpoint rejects refresh calls for the wrong tenant."""
    server = FakeTrueFoundry(tenant="other")
    provider = _provider(tmp_path, server, tenant="acme")
    provider.store.save(
        {
            "access_token": "expired",
            "refresh_token": "refresh-1",
            "expires_at": time.time() - 1,
        }
    )

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.get_token()

    assert "chunkhound auth login truefoundry" in str(excinfo.value)


async def test_rejected_refresh_raises_auth_required(tmp_path) -> None:
    """A spent/unknown refresh token means the user must log in again."""
    server = FakeTrueFoundry()
    provider = _provider(tmp_path, server)
    provider.store.save(
        {
            "access_token": "expired",
            "refresh_token": "spent",
            "expires_at": time.time() - 1,
        }
    )

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.get_token()

    assert "chunkhound auth login truefoundry" in str(excinfo.value)


async def test_missing_credential_raises_auth_required(tmp_path) -> None:
    """No stored credential at all never prompts; it names the login command."""
    provider = _provider(tmp_path, FakeTrueFoundry())

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.get_token()

    assert "chunkhound auth login truefoundry" in str(excinfo.value)


# --- expiry comes from the JWT when the response omits it --------------------


async def test_expiry_is_read_from_the_jwt(tmp_path) -> None:
    """A response with no expiresIn still yields a stored, fresh expiry.

    TrueFoundry answers with a JWT and no explicit lifetime; the provider reads
    the token's own ``exp`` so a valid token is not refreshed on every request.
    """
    server = FakeTrueFoundry(access_ttl=7200)
    provider = _provider(tmp_path, server)
    device = await provider.request_device_code()
    tokens = await provider.poll_token(device)
    provider.store.save(tokens)

    stored = provider.store.load()
    assert stored is not None
    assert "expires_at" in stored
    assert stored["expires_at"] > time.time() + 3600

    before = len(server.requests)
    assert await provider.get_token() == stored["access_token"]
    assert len(server.requests) == before  # no refresh was needed


# --- verification-URL safety ------------------------------------------------


def test_verification_url_allows_https_on_the_control_plane_host(tmp_path) -> None:
    """The control-plane host is allow-listed by default."""
    provider = _provider(tmp_path, FakeTrueFoundry())
    url = "https://ctrl.example.com/device?user_code=USER-1"

    assert provider.validate_verification_url(url) == url


def test_verification_url_refuses_non_https(tmp_path) -> None:
    """A plain-http verification URL is refused before it is opened."""
    provider = _provider(tmp_path, FakeTrueFoundry())

    with pytest.raises(UnsafeVerificationUrlError):
        provider.validate_verification_url("http://ctrl.example.com/device")


def test_verification_url_refuses_a_non_allow_listed_host(tmp_path) -> None:
    """An https URL on an unknown host is still refused."""
    provider = _provider(tmp_path, FakeTrueFoundry())

    with pytest.raises(UnsafeVerificationUrlError):
        provider.validate_verification_url("https://evil.example.com/device")


def test_verification_hosts_override_the_default(tmp_path) -> None:
    """Explicit verification_hosts replace the control-plane default."""
    provider = _provider(
        tmp_path, FakeTrueFoundry(), verification_hosts=["sso.acme.io"]
    )

    assert provider.validate_verification_url("https://sso.acme.io/device")
    with pytest.raises(UnsafeVerificationUrlError):
        provider.validate_verification_url("https://ctrl.example.com/device")


def test_verification_hosts_accepts_the_string_the_cli_produces(tmp_path) -> None:
    """A string allow-list (CLI/env) is one host, not its characters.

    ``--llm-oauth-option verification_hosts=sso.acme.io`` and the nested env var
    can only produce a string; it must not be iterated character by character.
    """
    provider = _provider(tmp_path, FakeTrueFoundry(), verification_hosts="sso.acme.io")

    assert provider._verification_hosts == ("sso.acme.io",)
    assert provider.validate_verification_url("https://sso.acme.io/device")
    with pytest.raises(UnsafeVerificationUrlError):
        provider.validate_verification_url("https://ctrl.example.com/device")
    # A single-character host must not slip through the broken allow-list.
    with pytest.raises(UnsafeVerificationUrlError):
        provider.validate_verification_url("https://c/device")


def test_verification_hosts_comma_separated_string_is_split(tmp_path) -> None:
    """A comma-separated string lists several hosts."""
    provider = _provider(
        tmp_path, FakeTrueFoundry(), verification_hosts="sso.acme.io, idp.acme.io"
    )

    assert provider._verification_hosts == ("sso.acme.io", "idp.acme.io")


def test_empty_verification_hosts_is_rejected(tmp_path) -> None:
    """An allow-list that normalises to nothing is an error, not a fall-back."""
    with pytest.raises(ValueError, match="verification_hosts"):
        _provider(tmp_path, FakeTrueFoundry(), verification_hosts="  ,  ")


def test_verification_url_refuses_embedded_whitespace(tmp_path) -> None:
    """A URL carrying whitespace or control characters is never opened."""
    provider = _provider(tmp_path, FakeTrueFoundry())

    with pytest.raises(UnsafeVerificationUrlError):
        provider.validate_verification_url(
            "https://ctrl.example.com/device\ninjected"
        )


def test_open_verification_url_is_shell_free_and_validated(
    tmp_path, monkeypatch
) -> None:
    """An allow-listed URL is handed to webbrowser; an unsafe one is never opened."""
    opened: list[str] = []
    monkeypatch.setattr(
        "chunkhound.auth.truefoundry.webbrowser.open",
        lambda url: opened.append(url) or True,
    )
    provider = _provider(tmp_path, FakeTrueFoundry())

    assert provider.open_verification_url("https://ctrl.example.com/device") is True
    assert opened == ["https://ctrl.example.com/device"]

    with pytest.raises(UnsafeVerificationUrlError):
        provider.open_verification_url("http://ctrl.example.com/device")
    assert opened == ["https://ctrl.example.com/device"]


# --- timeout ----------------------------------------------------------------


async def test_request_timeout_aborts_with_a_clear_message(tmp_path) -> None:
    """A control-plane timeout surfaces with the provider and endpoint named."""

    def _raise(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("too slow", request=request)

    provider = TrueFoundryAuth(
        TokenStore(tmp_path / "truefoundry.json"),
        control_plane_url="https://ctrl.example.com",
        tenant="acme",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_raise)),
    )

    with pytest.raises(ControlPlaneUnreachableError) as excinfo:
        await provider.request_device_code()

    assert "ctrl.example.com" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, httpx.TimeoutException)


# --- constructor guards -----------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"control_plane_url": None, "tenant": "acme"},
        {"control_plane_url": "https://ctrl.example.com", "tenant": None},
    ],
)
def test_missing_required_options_are_rejected(tmp_path, kwargs) -> None:
    """control_plane_url and tenant are mandatory, with a clear message."""
    with pytest.raises(ValueError):
        TrueFoundryAuth(TokenStore(tmp_path / "t.json"), **kwargs)


def test_provider_repr_never_leaks_token_values(tmp_path) -> None:
    """The provider never exposes the stored token values through repr."""
    provider = _provider(tmp_path, FakeTrueFoundry())
    provider.store.save(
        {"access_token": "access-secret", "refresh_token": "refresh-secret"}
    )

    assert "access-secret" not in repr(provider)
    assert "refresh-secret" not in repr(provider)


# --- R1.6: the login poll loop is bounded -----------------------------------


async def test_complete_device_login_polls_until_approved(tmp_path) -> None:
    """Pending answers are retried at the advertised interval, then succeed."""
    server = FakeTrueFoundry(pending_times=2)
    provider = _provider(tmp_path, server)
    device = await provider.request_device_code()
    slept: list[float] = []

    async def _sleep(seconds: float) -> None:
        slept.append(seconds)

    tokens = await provider.complete_device_login(device, sleep=_sleep)

    assert tokens["refresh_token"] == "refresh-1"
    assert slept == [1.0, 1.0]  # the fake advertises interval=1


async def test_complete_device_login_times_out_on_an_always_pending_server(
    tmp_path,
) -> None:
    """An always-pending server ends in a clear error, never an infinite loop."""
    server = FakeTrueFoundry(pending_times=10_000)
    provider = _provider(tmp_path, server)
    device = await provider.request_device_code()
    slept: list[float] = []

    async def _sleep(seconds: float) -> None:
        slept.append(seconds)

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.complete_device_login(
            device, deadline_seconds=0.0, sleep=_sleep
        )

    assert "chunkhound auth login truefoundry" in str(excinfo.value)
    assert slept == []  # the deadline was already reached; no pointless wait


# --- R1.7: no hard-coded endpoints ------------------------------------------


def test_module_hard_codes_no_real_endpoint() -> None:
    """Every URL literal in the module is a non-secret example placeholder.

    The control-plane URL, gateway URL and tenant are deployment-specific, so
    they must come from configuration, never from a constant.
    """
    source = (
        Path(__file__).resolve().parents[2]
        / "chunkhound"
        / "auth"
        / "truefoundry.py"
    ).read_text(encoding="utf-8")

    urls = re.findall(r"https?://[^\s\"')]+", source)
    for url in urls:
        assert "example" in url, f"non-example URL literal in truefoundry.py: {url}"


async def test_server_advertised_non_https_url_is_refused(tmp_path) -> None:
    """A verification URL the server returns over http is refused, not opened."""
    server = FakeTrueFoundry(verification_scheme="http")
    provider = _provider(tmp_path, server)

    device = await provider.request_device_code()

    with pytest.raises(UnsafeVerificationUrlError):
        provider.open_verification_url(device["verification_uri_complete"])


# --- R1.8: TLS behavior -----------------------------------------------------


def test_ssl_verify_is_threaded_into_the_http_client(tmp_path) -> None:
    """llm.ssl_verify reaches the provider's own HTTP client."""
    provider = _provider(tmp_path, FakeTrueFoundry(), ssl_verify=False)

    assert provider._ssl_verify is False


async def test_tls_failure_aborts_the_request(tmp_path) -> None:
    """A certificate failure aborts immediately with a clear, named message."""

    def _raise(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("certificate verify failed", request=request)

    provider = TrueFoundryAuth(
        TokenStore(tmp_path / "truefoundry.json"),
        control_plane_url="https://ctrl.example.com",
        tenant="acme",
        client=httpx.AsyncClient(transport=httpx.MockTransport(_raise)),
    )

    with pytest.raises(ControlPlaneUnreachableError) as excinfo:
        await provider.request_device_code()

    message = str(excinfo.value)
    assert "truefoundry" in message and "ctrl.example.com" in message
    assert isinstance(excinfo.value.__cause__, httpx.ConnectError)


async def test_production_client_honours_ssl_verify_and_timeout(
    tmp_path, monkeypatch
) -> None:
    """Without an injected client, the built one gets verify and timeout.

    Every other test injects a ``MockTransport`` client, so the production
    branch of ``_request`` (the one that would drop ``verify=`` in a refactor)
    is otherwise never executed.
    """
    captured: dict[str, object] = {}
    real_client = httpx.AsyncClient

    def _factory(**kwargs: object) -> httpx.AsyncClient:
        captured.update(kwargs)
        return real_client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={
                        "deviceCode": "device-1",
                        "userCode": "USER-1",
                        "verificationURIComplete": (
                            "https://ctrl.example.com/device?user_code=USER-1"
                        ),
                        "interval": 1,
                        "expiresIn": 600,
                    },
                    request=request,
                )
            )
        )

    monkeypatch.setattr(httpx, "AsyncClient", _factory)
    provider = TrueFoundryAuth(
        TokenStore(tmp_path / "truefoundry.json"),
        control_plane_url="https://ctrl.example.com",
        tenant="acme",
        ssl_verify=False,
        timeout=12.5,
    )

    device = await provider.request_device_code()

    assert captured == {"timeout": 12.5, "verify": False}
    assert device["device_code"] == "device-1"
