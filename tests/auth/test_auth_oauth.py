"""Contract tests for :class:`DeviceFlowOAuthProvider` (spec FR-13 to FR-23).

Everything provider-specific is faked: the three hooks and the token server are
test doubles, so these tests exercise only the shared core -- freshness, the
expiry buffer, refresh serialization, one-time-use rotation and the
``AuthRequiredError`` fallback -- never a real network. Two tests do use real
subprocesses, because the cross-process guarantees (a single refresh, and an
event loop that keeps running while another process holds the lock) cannot be
shown with an in-process fake.
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import httpx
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
from chunkhound.auth.oauth import _coerce_token_payload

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

    def save_unlocked(self, tokens: dict[str, Any]) -> None:
        self.saved.append(tokens)

    @contextmanager
    def lock(self) -> Iterator[None]:
        yield

    @asynccontextmanager
    async def async_lock(self) -> AsyncIterator[None]:
        yield


class _RecordingOAuth(DeviceFlowOAuthProvider):
    """Minimal concrete device-flow provider that records hook calls.

    By default it models a non-rotating server (``rotates_refresh_token =
    False``), because most tests only care about the freshness logic. The
    rotation contract has dedicated tests below.
    """

    name = "recording"
    rotates_refresh_token = False

    def __init__(
        self,
        store: TokenStore | _FakeStore,
        *,
        refresh_response: dict[str, Any] | None = None,
        reject_refresh: bool = False,
        raise_http_status: int | None = None,
        refresh_delay: float = 0.0,
        expires_in_seconds: float = 3600.0,
    ) -> None:
        super().__init__(store)  # type: ignore[arg-type]
        self.refresh_calls = 0
        self.request_calls = 0
        self._refresh_response = refresh_response
        self._reject_refresh = reject_refresh
        self._raise_http_status = raise_http_status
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
        if self._raise_http_status is not None:
            request = httpx.Request("POST", "https://example.test/token")
            response = httpx.Response(self._raise_http_status, request=request)
            raise httpx.HTTPStatusError(
                "refresh failed", request=request, response=response
            )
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


def _expired_payload(**extra: Any) -> dict[str, Any]:
    payload = {
        "access_token": OLD_ACCESS,
        "refresh_token": OLD_REFRESH,
        "expires_at": time.time() - 1,
    }
    payload.update(extra)
    return payload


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


# --- FR-17: a record without expiry metadata is never treated as immortal ----


async def test_missing_expiry_is_treated_as_stale(tmp_path) -> None:
    """A stored token with no expiry is refreshed, not returned forever."""
    store = _store_with(
        tmp_path, {"access_token": OLD_ACCESS, "refresh_token": OLD_REFRESH}
    )
    provider = _RecordingOAuth(
        store, refresh_response={"access_token": NEW_ACCESS, "expires_in": 3600}
    )

    assert await provider.get_token() == NEW_ACCESS
    assert provider.refresh_calls == 1


async def test_missing_expiry_without_refresh_token_requires_login(tmp_path) -> None:
    """A token with no expiry and no way to refresh asks for an interactive login."""
    store = _store_with(tmp_path, {"access_token": OLD_ACCESS})
    provider = _RecordingOAuth(store)

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.get_token()

    assert "chunkhound auth login" in str(excinfo.value)
    assert provider.refresh_calls == 0


async def test_non_expiring_tokens_can_be_declared_explicitly(tmp_path) -> None:
    """A provider may declare that its tokens never expire."""
    store = _store_with(tmp_path, {"access_token": OLD_ACCESS})

    class _TimelessOAuth(_RecordingOAuth):
        name = "timeless"
        allows_non_expiring_tokens = True

    provider = _TimelessOAuth(store)

    assert await provider.get_token() == OLD_ACCESS
    assert provider.refresh_calls == 0


# --- FR-18: concurrent callers refresh exactly once -------------------------


async def test_concurrent_get_token_refreshes_once(tmp_path) -> None:
    """AC-8: N concurrent callers on an expired token produce one refresh."""
    store = _store_with(tmp_path, _expired_payload())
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


async def test_rotating_provider_rejects_incomplete_rotation(tmp_path) -> None:
    """FR-19: a rotating server must send a new refresh token, not a spent one."""

    class _RotatingOAuth(_RecordingOAuth):
        name = "rotating"
        rotates_refresh_token = True

    store = _store_with(tmp_path, _expired_payload())
    provider = _RotatingOAuth(store)

    assert provider.rotates_refresh_token is True

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.get_token()

    assert "refresh token" in str(excinfo.value)
    # The spent token must not be written back to the store.
    stored = store.load()
    assert stored is not None
    assert stored["access_token"] == OLD_ACCESS


async def test_non_rotating_provider_keeps_the_refresh_token(tmp_path) -> None:
    """A provider that opts out of rotation reuses its refresh token."""
    store = _store_with(tmp_path, _expired_payload())
    provider = _RecordingOAuth(
        store, refresh_response={"access_token": NEW_ACCESS, "expires_in": 3600}
    )

    assert await provider.get_token() == NEW_ACCESS

    stored = store.load()
    assert stored is not None
    assert stored["refresh_token"] == OLD_REFRESH


# --- FR-20: a rejected refresh means the user must log in -------------------


async def test_rejected_refresh_raises_auth_required_without_prompting(
    tmp_path, monkeypatch
) -> None:
    """AC-10: rejection raises AuthRequiredError carrying the login hint, no prompt."""
    store = _store_with(tmp_path, _expired_payload())
    provider = _RecordingOAuth(store, reject_refresh=True)

    prompted = {"input": False}
    monkeypatch.setattr(
        "builtins.input", lambda *a, **k: prompted.__setitem__("input", True)
    )

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.get_token()

    assert "chunkhound auth login" in str(excinfo.value)
    assert prompted["input"] is False


async def test_http_rejection_is_mapped_to_auth_required(tmp_path) -> None:
    """FR-20: an escaping 401 from a hook still means "log in again"."""
    store = _store_with(tmp_path, _expired_payload())
    provider = _RecordingOAuth(store, raise_http_status=401)

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.get_token()

    assert "chunkhound auth login" in str(excinfo.value)


async def test_other_http_errors_propagate(tmp_path) -> None:
    """A 500 from the token endpoint is a server fault, not a login problem."""
    store = _store_with(tmp_path, _expired_payload())
    provider = _RecordingOAuth(store, raise_http_status=500)

    with pytest.raises(httpx.HTTPStatusError):
        await provider.get_token()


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
    rotated_by_other_process = {
        "access_token": NEW_ACCESS,
        "expires_at": time.time() + 3600,
    }
    store = _FakeStore([_expired_payload(), rotated_by_other_process])
    provider = _RecordingOAuth(store)

    assert await provider.get_token() == NEW_ACCESS
    assert provider.refresh_calls == 0


# --- Token payload expiry normalisation ------------------------------------


async def test_mapping_token_payload_is_normalised(tmp_path) -> None:
    """A plain mapping with expires_in becomes a canonical stored record."""
    store = _store_with(tmp_path, _expired_payload())
    provider = _RecordingOAuth(
        store,
        refresh_response={
            "access_token": NEW_ACCESS,
            "refresh_token": "r2",
            "token_type": "Bearer",
            "expires_in": 3600,
        },
    )

    assert await provider.get_token() == NEW_ACCESS

    stored = store.load()
    assert stored is not None
    assert stored["access_token"] == NEW_ACCESS
    assert stored["refresh_token"] == "r2"
    assert stored["token_type"] == "Bearer"
    assert stored["expires_at"] > time.time() + 3000


def test_expiry_normalisation_preserves_fractional_seconds_and_epoch_zero(
    monkeypatch,
) -> None:
    """Expiry conversion must retain precision and distinguish explicit zero."""
    monkeypatch.setattr("chunkhound.auth.oauth.time.time", lambda: 1000.25)

    relative = _coerce_token_payload({"access_token": NEW_ACCESS, "expires_in": 1.75})
    absolute = _coerce_token_payload({"access_token": NEW_ACCESS, "expires_at": 0})

    assert relative["expires_at"] == 1002.0
    assert absolute["expires_at"] == 0.0


async def test_refresh_merges_into_the_stored_record(tmp_path) -> None:
    """A refresh keeps login-time fields instead of replacing the whole record.

    The refresh response normally carries only an access token, so an overwrite
    would drop ``id_token`` and other fields saved at login. The refreshed
    fields replace their old values; everything else is preserved.
    """
    store = _store_with(
        tmp_path,
        _expired_payload(id_token="id-1", scope="openid profile", client_id="c-1"),
    )
    provider = _RecordingOAuth(
        store, refresh_response={"access_token": NEW_ACCESS, "expires_in": 3600}
    )

    assert await provider.get_token() == NEW_ACCESS

    stored = store.load()
    assert stored is not None
    assert stored["access_token"] == NEW_ACCESS
    assert stored["id_token"] == "id-1"
    assert stored["scope"] == "openid profile"
    assert stored["client_id"] == "c-1"
    assert stored["refresh_token"] == OLD_REFRESH
    assert stored["expires_at"] > time.time() + 3000


# --- FR-22 / AC-12: tokens never appear in repr or logs ---------------------


def test_token_values_do_not_leak_in_repr(tmp_path) -> None:
    """AC-12: neither the provider nor a loaded record reveals a token value."""
    store = _store_with(tmp_path, _expired_payload())
    provider = _RecordingOAuth(store)

    assert OLD_ACCESS not in repr(provider)
    assert OLD_REFRESH not in repr(provider)

    loaded = store.load()
    assert loaded is not None
    assert OLD_ACCESS not in repr(loaded)
    assert OLD_ACCESS not in str(loaded)
    assert OLD_REFRESH not in repr(loaded)
    assert OLD_REFRESH not in str(loaded)
    assert "***" in repr(loaded)


async def test_no_token_value_reaches_the_logs(tmp_path, caplog) -> None:
    """AC-12: the refresh and save paths log progress without token values."""
    store = _store_with(tmp_path, _expired_payload())
    provider = _RecordingOAuth(
        store, refresh_response={"access_token": NEW_ACCESS, "expires_in": 3600}
    )

    with caplog.at_level(logging.DEBUG, logger="chunkhound.auth"):
        assert await provider.get_token() == NEW_ACCESS

    assert caplog.records, "expected the refresh path to emit a debug record"
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert OLD_ACCESS not in logged
    assert OLD_REFRESH not in logged
    assert NEW_ACCESS not in logged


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


# --- AC-17 / FR-18: real cross-process behaviour ----------------------------

# A worker that counts every refresh it performs through a shared counter file.
# Two workers race on one store, so the counter is only "1" when the file lock
# serializes them and the second worker sees the rotated token on re-read.
_REFRESH_WORKER = """
import asyncio, sys
from pathlib import Path
from chunkhound.auth.oauth import DeviceFlowOAuthProvider
from chunkhound.auth.token_store import TokenStore


class ProcOAuth(DeviceFlowOAuthProvider):
    name = "proc"

    async def request_device_code(self):
        return {}

    async def poll_token(self, device):
        return {}

    async def refresh(self, refresh_token):
        await asyncio.sleep(0.3)
        counter = Path(sys.argv[2])
        counter.write_text(str(int(counter.read_text() or "0") + 1))
        return {
            "access_token": "refreshed-access",
            "refresh_token": "r2",
            "expires_in": 3600,
        }


async def main():
    store = TokenStore(sys.argv[1])
    gate = Path(sys.argv[3])
    deadline = asyncio.get_running_loop().time() + 20
    while not gate.exists():
        if asyncio.get_running_loop().time() > deadline:
            raise SystemExit("gate never opened")
        await asyncio.sleep(0.01)
    Path(sys.argv[4]).write_text(await ProcOAuth(store).get_token())


asyncio.run(main())
"""


async def test_two_processes_racing_refresh_exactly_once(tmp_path) -> None:
    """AC-17/FR-18: two processes on one store perform one refresh between them."""
    store = _store_with(tmp_path, _expired_payload())
    counter = tmp_path / "refresh-count.txt"
    counter.write_text("0")
    gate = tmp_path / "go"
    results = [tmp_path / f"out-{i}.txt" for i in range(2)]

    repo_root = Path(__file__).resolve().parents[2]
    workers = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                _REFRESH_WORKER,
                str(store.path),
                str(counter),
                str(gate),
                str(out),
            ],
            cwd=repo_root,
        )
        for out in results
    ]
    try:
        # Let both workers reach the gate before either takes the lock.
        await asyncio.sleep(1.5)
        gate.write_text("go")
        for worker in workers:
            assert worker.wait(timeout=60) == 0
    finally:
        for worker in workers:
            if worker.poll() is None:  # pragma: no cover - only on failure
                worker.kill()

    assert counter.read_text() == "1"
    assert {path.read_text() for path in results} == {"refreshed-access"}


# A worker that takes the cross-process lock and holds it, so the parent can
# prove that waiting for it does not stall the parent's event loop.
_HOLD_LOCK_WORKER = """
import sys, time
from pathlib import Path
from chunkhound.auth.token_store import TokenStore

store = TokenStore(sys.argv[1])
ctx = store.lock()
ctx.__enter__()
try:
    Path(sys.argv[2]).write_text("locked")
    time.sleep(0.6)
finally:
    ctx.__exit__(None, None, None)
"""


async def test_get_token_does_not_stall_the_event_loop(tmp_path) -> None:
    """FR-10/FR-16: the cross-process lock is awaited, never blocked on."""
    store = _store_with(tmp_path, _expired_payload())
    provider = _RecordingOAuth(
        store, refresh_response={"access_token": NEW_ACCESS, "expires_in": 3600}
    )
    ready = tmp_path / "locked"

    repo_root = Path(__file__).resolve().parents[2]
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK_WORKER, str(store.path), str(ready)],
        cwd=repo_root,
    )
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1

    try:
        deadline = time.time() + 20
        while not ready.exists():
            assert time.time() < deadline, "holder never took the lock"
            await asyncio.sleep(0.01)

        beat = asyncio.create_task(ticker())
        try:
            token = await provider.get_token()
        finally:
            beat.cancel()
        assert token == NEW_ACCESS
        # ~30 scheduled ticks fit in the 0.6 s the holder keeps the lock; a
        # blocking acquire would leave the loop frozen at zero or one.
        assert ticks >= 5, f"event loop stalled while waiting for the lock ({ticks})"
    finally:
        holder.wait(timeout=30)
