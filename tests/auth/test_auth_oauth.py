"""Contract tests for :class:`DeviceFlowOAuthProvider` (spec FR-13 to FR-23).

Everything provider-specific is faked: the three hooks and the token server are
test doubles, so these tests exercise only the shared core -- freshness, the
expiry buffer, refresh serialization, one-time-use rotation and the
``AuthRequiredError`` fallback -- never a real network.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from pydantic import SecretStr

from chunkhound.auth import (
    ApiKeyAuth,
    AuthProvider,
    AuthRequiredError,
    DeviceFlowOAuthProvider,
    RefreshTokenRejectedError,
    TokenStore,
)

OLD_ACCESS = "old-access"
OLD_REFRESH = "old-refresh"
NEW_ACCESS = "refreshed-access"


class _FakeStore:
    """Stand-in store exposing the same surface the provider uses.

    ``load()`` walks a scripted sequence of payloads so a test can force the
    token to change between the provider's first read and its re-read under the
    lock (the cross-process race in FR-11).
    """

    def __init__(self, loads: list[dict[str, Any] | None]) -> None:
        self._loads = list(loads)
        self.saved: list[dict[str, Any]] = []

    def load(self) -> dict[str, Any] | None:
        if len(self._loads) > 1:
            return self._loads.pop(0)
        return self._loads[0] if self._loads else None

    def save(self, tokens: dict[str, Any]) -> None:
        self.saved.append(tokens)

    @contextmanager
    def lock(self) -> Iterator[None]:
        yield


class _RecordingOAuth(DeviceFlowOAuthProvider):
    """Minimal concrete device-flow provider that records hook calls."""

    name = "recording"

    def __init__(
        self,
        store: TokenStore | _FakeStore,
        *,
        refresh_response: dict[str, Any] | None = None,
        reject_refresh: bool = False,
        refresh_delay: float = 0.0,
        expires_in_seconds: float = 3600.0,
    ) -> None:
        super().__init__(store)  # type: ignore[arg-type]
        self.refresh_calls = 0
        self.request_calls = 0
        self._refresh_response = refresh_response
        self._reject_refresh = reject_refresh
        self._refresh_delay = refresh_delay
        self._expires_in = expires_in_seconds

    async def request_device_code(self) -> Any:
        self.request_calls += 1
        return {"device_code": "device-1"}

    async def poll_token(self, device: Any) -> Any:
        return {"access_token": "polled", "expires_in": self._expires_in}

    async def refresh(self, refresh_token: SecretStr) -> Any:
        self.refresh_calls += 1
        if self._refresh_delay:
            await asyncio.sleep(self._refresh_delay)
        if self._reject_refresh:
            raise RefreshTokenRejectedError()
        if self._refresh_response is not None:
            return self._refresh_response
        return {"access_token": NEW_ACCESS, "expires_in": self._expires_in}


class _RotatingServer:
    """A one-time-use refresh-token server: each refresh rotates the token."""

    def __init__(self) -> None:
        self.valid_refresh = "r1"
        self.next_index = 2

    def refresh(self, refresh_token: SecretStr) -> dict[str, Any]:
        if refresh_token.get_secret_value() != self.valid_refresh:
            raise RefreshTokenRejectedError()
        new_refresh = f"r{self.next_index}"
        self.next_index += 1
        self.valid_refresh = new_refresh
        return {
            "access_token": f"access-{new_refresh}",
            "refresh_token": new_refresh,
            "expires_in": 3600,
        }


class _ServerOAuth(DeviceFlowOAuthProvider):
    name = "server"

    def __init__(self, store: TokenStore, server: _RotatingServer) -> None:
        super().__init__(store)
        self._server = server

    async def request_device_code(self) -> Any:
        return {}

    async def poll_token(self, device: Any) -> Any:
        return {}

    async def refresh(self, refresh_token: SecretStr) -> Any:
        return self._server.refresh(refresh_token)


def _store_with(tmp_path, payload: dict[str, Any] | None) -> TokenStore:
    store = TokenStore(tmp_path / "tokens.json")
    if payload is not None:
        store.save(payload)
    return store


# --- FR-16: a valid token is returned without any refresh -------------------


async def test_valid_token_is_returned_without_refresh(tmp_path) -> None:
    """AC-6: a far-future token is served straight from the store."""
    store = _store_with(
        tmp_path,
        {"access_token": OLD_ACCESS, "expires_at": time.time() + 3600},
    )
    provider = _RecordingOAuth(store)

    assert await provider.get_token() == OLD_ACCESS
    assert provider.refresh_calls == 0


# --- FR-17: the 5-minute expiry buffer --------------------------------------


@pytest.mark.parametrize(
    ("offset", "expect_refresh"),
    [(299, True), (-1, True), (301, False), (3600, False)],
)
async def test_expiry_buffer(tmp_path, offset: float, expect_refresh: bool) -> None:
    """AC-7: a token within 5 minutes of expiry triggers exactly one refresh."""
    store = _store_with(
        tmp_path,
        {
            "access_token": OLD_ACCESS,
            "refresh_token": OLD_REFRESH,
            "expires_at": time.time() + offset,
        },
    )
    provider = _RecordingOAuth(
        store, refresh_response={"access_token": NEW_ACCESS, "expires_in": 3600}
    )

    token = await provider.get_token()

    assert provider.refresh_calls == (1 if expect_refresh else 0)
    assert token == (NEW_ACCESS if expect_refresh else OLD_ACCESS)


# --- FR-18: concurrent callers refresh exactly once -------------------------


async def test_concurrent_get_token_refreshes_once(tmp_path) -> None:
    """AC-8: N concurrent callers on an expired token produce one refresh."""
    store = _store_with(
        tmp_path,
        {
            "access_token": OLD_ACCESS,
            "refresh_token": OLD_REFRESH,
            "expires_at": time.time() - 10,
        },
    )
    provider = _RecordingOAuth(
        store,
        refresh_delay=0.05,
        refresh_response={"access_token": NEW_ACCESS, "expires_in": 3600},
    )

    results = await asyncio.gather(*(provider.get_token() for _ in range(12)))

    assert set(results) == {NEW_ACCESS}
    assert provider.refresh_calls == 1


# --- FR-19: one-time-use refresh tokens rotate ------------------------------


async def test_refresh_rotates_refresh_token(tmp_path) -> None:
    """AC-9: the new refresh token is stored; the spent one is rejected."""
    store = _store_with(
        tmp_path,
        {
            "access_token": OLD_ACCESS,
            "refresh_token": "r1",
            "expires_at": time.time() - 1,
        },
    )
    server = _RotatingServer()
    provider = _ServerOAuth(store, server)

    token = await provider.get_token()

    assert token == "access-r2"
    stored = store.load()
    assert stored is not None
    assert stored["refresh_token"] == "r2"
    assert stored["access_token"] == "access-r2"
    with pytest.raises(RefreshTokenRejectedError):
        server.refresh(SecretStr("r1"))


# --- FR-20: a rejected refresh means the user must log in -------------------


async def test_rejected_refresh_raises_auth_required_without_prompting(
    tmp_path, monkeypatch
) -> None:
    """AC-10: rejection raises AuthRequiredError carrying the login hint, no prompt."""
    store = _store_with(
        tmp_path,
        {
            "access_token": OLD_ACCESS,
            "refresh_token": OLD_REFRESH,
            "expires_at": time.time() - 1,
        },
    )
    provider = _RecordingOAuth(store, reject_refresh=True)

    prompted = {"input": False}
    monkeypatch.setattr(
        "builtins.input", lambda *a, **k: prompted.__setitem__("input", True)
    )

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.get_token()

    assert "chunkhound auth login" in str(excinfo.value)
    assert prompted["input"] is False


async def test_missing_credentials_raise_auth_required(tmp_path) -> None:
    """A provider with nothing stored asks the user to log in rather than prompting."""
    provider = _RecordingOAuth(_store_with(tmp_path, None))

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.get_token()

    assert "chunkhound auth login" in str(excinfo.value)
    assert provider.refresh_calls == 0


# --- FR-11: the store is re-read after the lock is taken --------------------


async def test_store_is_reread_after_taking_the_lock() -> None:
    """AC-11: a token rotated before the lock is seen on re-read, so no refresh."""
    expired = {
        "access_token": OLD_ACCESS,
        "refresh_token": OLD_REFRESH,
        "expires_at": time.time() - 5,
    }
    rotated_by_other_process = {
        "access_token": NEW_ACCESS,
        "expires_at": time.time() + 3600,
    }
    store = _FakeStore([expired, rotated_by_other_process])
    provider = _RecordingOAuth(store)

    assert await provider.get_token() == NEW_ACCESS
    assert provider.refresh_calls == 0


# --- FR-22: tokens never appear in repr -------------------------------------


def test_token_values_do_not_leak_in_repr() -> None:
    """AC-12: provider repr contains no token value."""
    provider = _RecordingOAuth(_FakeStore([]))
    assert OLD_ACCESS not in repr(provider)
    assert OLD_REFRESH not in repr(provider)


# --- API key auth -----------------------------------------------------------


async def test_api_key_auth_returns_key_and_no_refresh() -> None:
    """AC-1/FR-5: the static provider returns the key and performs no I/O."""
    auth = ApiKeyAuth("k")
    assert await auth.get_token() == "k"
    assert await auth.get_token() == "k"
    assert isinstance(auth, AuthProvider)


# --- AC-16: providers are independent per role ------------------------------


async def test_providers_coexist_with_separate_stores(tmp_path) -> None:
    """AC-16: two static keys and one device-flow provider use separate state."""
    first = ApiKeyAuth("key-a")
    second = ApiKeyAuth("key-b")
    store = _store_with(
        tmp_path, {"access_token": OLD_ACCESS, "expires_at": time.time() + 3600}
    )
    device = _RecordingOAuth(store)

    assert await first.get_token() == "key-a"
    assert await second.get_token() == "key-b"
    assert await device.get_token() == OLD_ACCESS
    assert device.refresh_calls == 0
