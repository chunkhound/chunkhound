"""Tests for the ``chunkhound auth`` CLI surface (Phase C, wiki steps 8-9).

The provider and its fake control plane are the real code used elsewhere in
``tests/auth``; only the CLI's provider-construction seam (``build_oauth_provider``)
is patched so a fake ``httpx`` client can be injected. Covered: login stores the
tokens (mode 0600) and prints no token values, login refuses an unsafe
verification URL, login surfaces a bounded timeout, ``status`` reports expiry and
identity without any network call, ``logout`` is idempotent, and the
non-interactive refresh path never prompts.
"""

from __future__ import annotations

import base64
import json
import stat
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chunkhound.api.cli.commands import auth as auth_cmd
from chunkhound.api.cli.parsers import create_parser
from chunkhound.auth import AuthRequiredError, TokenStore, TrueFoundryAuth
from tests.auth.fake_truefoundry import FakeTrueFoundry, make_jwt

# --- helpers ----------------------------------------------------------------


@pytest.fixture
def cred_path(tmp_path: Path, monkeypatch) -> Path:
    """Point the CLI at a temp credential file so tests never touch $HOME."""
    path = tmp_path / "truefoundry.json"
    monkeypatch.setattr(auth_cmd, "token_store_path", lambda provider: path)
    return path


def _config(*, oauth_provider: str | None = "truefoundry", **llm_kwargs: Any) -> Any:
    """A stand-in ``Config`` carrying only the ``llm`` section the CLI reads."""
    llm = SimpleNamespace(
        oauth_provider=oauth_provider,
        oauth_options=llm_kwargs.pop("oauth_options", {}),
        ssl_verify=llm_kwargs.pop("ssl_verify", None),
        **llm_kwargs,
    )
    return SimpleNamespace(llm=llm)


def _args(**overrides: Any) -> Namespace:
    base = dict(
        command="auth",
        auth_action="login",
        provider="truefoundry",
        auth_oauth_option=None,
        verbose=False,
    )
    base.update(overrides)
    return Namespace(**base)


def _install_fake_provider(monkeypatch, server: FakeTrueFoundry, path: Path):
    """Patch the CLI's build seam to a real provider over the fake transport."""

    def fake_build(name, options=None, *, section="llm", ssl_verify=None):
        provider = TrueFoundryAuth(
            TokenStore(path),
            control_plane_url="https://ctrl.example.com",
            tenant="acme",
            client=server.client(),
        )
        original = provider.complete_device_login

        async def _fast(device, *, deadline_seconds=300.0, sleep=None):
            async def _no_sleep(_seconds: float) -> None:
                return None

            return await original(
                device, deadline_seconds=deadline_seconds, sleep=_no_sleep
            )

        provider.complete_device_login = _fast  # type: ignore[method-assign]
        return provider

    monkeypatch.setattr(auth_cmd, "build_oauth_provider", fake_build)


class _StubProvider:
    """Minimal device-flow provider for the failure paths."""

    def __init__(self, store: TokenStore, *, complete):
        self.store = store
        self._complete = complete
        self.opened: list[str] = []

    async def request_device_code(self) -> dict[str, Any]:
        return {
            "device_code": "device-1",
            "user_code": "USER-1",
            "verification_uri_complete": "https://ctrl.example.com/device?user_code=USER-1",
            "interval": 1,
        }

    async def complete_device_login(self, device, **kwargs):
        return await self._complete()

    def open_verification_url(self, url: str) -> bool:
        self.opened.append(url)
        return True

    def save_login(self, payload) -> None:
        self.store.save(payload)


def _install_stub_provider(monkeypatch, path: Path, *, complete):
    store = TokenStore(path)
    stub = _StubProvider(store, complete=complete)
    monkeypatch.setattr(auth_cmd, "build_oauth_provider", lambda *a, **k: stub)
    return stub


# --- parser -----------------------------------------------------------------


def test_auth_help_lists_the_three_subcommands() -> None:
    parser = create_parser()
    parser.parse_args(["auth", "login", "truefoundry"])
    parser.parse_args(["auth", "status"])
    parser.parse_args(["auth", "logout", "truefoundry"])


def test_auth_login_requires_a_provider_name() -> None:
    parser = create_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["auth", "login"])


# --- login ------------------------------------------------------------------


async def test_login_stores_tokens_privately_and_prints_no_secrets(
    cred_path: Path, monkeypatch, capsys
) -> None:
    server = FakeTrueFoundry(pending_times=1)
    _install_fake_provider(monkeypatch, server, cred_path)
    opened: list[str] = []
    monkeypatch.setattr(
        "chunkhound.auth.truefoundry.webbrowser.open",
        lambda url: opened.append(url) or True,
    )

    await auth_cmd.auth_command(_args(), _config())

    out, err = capsys.readouterr()
    record = TokenStore(cred_path).load()
    assert record is not None
    assert record["access_token"] and record["refresh_token"]
    # The credential file is owner-only.
    assert stat.S_IMODE(cred_path.stat().st_mode) == 0o600
    # The output names the provider and code, but never a token value.
    assert "Signed in to truefoundry" in out
    assert "USER-1" in out
    assert record["access_token"] not in out
    assert record["access_token"] not in err
    assert record["refresh_token"] not in out
    # The (allow-listed) verification URL was handed to the browser.
    assert opened == ["https://ctrl.example.com/device?user_code=USER-1"]


async def test_login_polls_through_pending_then_succeeds(
    cred_path: Path, monkeypatch
) -> None:
    """A 202 'pending' answer is retried, not treated as failure."""
    server = FakeTrueFoundry(pending_times=2)
    _install_fake_provider(monkeypatch, server, cred_path)
    monkeypatch.setattr(
        "chunkhound.auth.truefoundry.webbrowser.open", lambda url: True
    )

    await auth_cmd.auth_command(_args(), _config())

    assert TokenStore(cred_path).load() is not None


async def test_login_refuses_an_unsafe_verification_url(
    cred_path: Path, monkeypatch, capsys
) -> None:
    """A non-https URL from the server is refused before the browser opens."""
    server = FakeTrueFoundry(verification_scheme="http")
    _install_fake_provider(monkeypatch, server, cred_path)
    opened: list[str] = []
    monkeypatch.setattr(
        "chunkhound.auth.truefoundry.webbrowser.open",
        lambda url: opened.append(url) or True,
    )

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(_args(), _config())

    assert excinfo.value.code == 1
    assert "https" in capsys.readouterr().err
    assert opened == []


async def test_login_timeout_exits_nonzero(
    cred_path: Path, monkeypatch, capsys
) -> None:
    """A timed-out device authorization is a clean exit 1, not a traceback."""

    async def _timeout() -> dict[str, Any]:
        raise AuthRequiredError(
            "Timed out waiting for the device authorization to be approved.",
            provider="truefoundry",
        )

    _install_stub_provider(monkeypatch, cred_path, complete=_timeout)

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(_args(), _config())

    assert excinfo.value.code == 1
    assert "chunkhound auth login truefoundry" in capsys.readouterr().err


async def test_login_unknown_provider_lists_registered_names(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(_args(provider="nope"), _config())

    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "Unknown auth provider" in err
    assert "truefoundry" in err


async def test_login_without_a_device_flow_fails_cleanly(
    cred_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        auth_cmd,
        "build_oauth_provider",
        lambda *a, **k: SimpleNamespace(store=TokenStore(cred_path)),
    )

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(_args(), _config())

    assert excinfo.value.code == 1
    assert "interactive login" in capsys.readouterr().err


# --- status -----------------------------------------------------------------


async def test_status_reports_expiry_and_identity_without_tokens(
    cred_path: Path, monkeypatch, capsys
) -> None:
    TokenStore(cred_path).save(
        {
            "access_token": make_jwt(time.time() + 3600, sub="alice@example.com"),
            "refresh_token": "refresh-secret",
            "expires_at": time.time() + 3600,
        }
    )
    args = _args(auth_action="status", provider="truefoundry")

    await auth_cmd.auth_command(args, _config())

    out = capsys.readouterr().out
    assert "Provider:        truefoundry" in out
    assert "alice@example.com" in out
    assert "valid for" in out
    assert "refresh-secret" not in out


async def test_status_defaults_to_the_configured_provider(
    cred_path: Path, capsys
) -> None:
    TokenStore(cred_path).save(
        {"access_token": "access", "expires_at": time.time() + 3600}
    )
    args = _args(auth_action="status", provider=None)

    await auth_cmd.auth_command(args, _config(oauth_provider="truefoundry"))

    assert "truefoundry" in capsys.readouterr().out


async def test_status_not_signed_in_exits_one(cred_path: Path, capsys) -> None:
    args = _args(auth_action="status", provider="truefoundry")

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(args, _config())

    assert excinfo.value.code == 1
    assert "Not signed in to truefoundry" in capsys.readouterr().out


async def test_status_expired_credential_exits_one(cred_path: Path, capsys) -> None:
    TokenStore(cred_path).save(
        {"access_token": "access", "expires_at": time.time() - 60}
    )
    args = _args(auth_action="status", provider="truefoundry")

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(args, _config())

    assert excinfo.value.code == 1
    assert "expired" in capsys.readouterr().out


async def test_status_valid_credential_exits_zero(cred_path: Path, capsys) -> None:
    """A credential with a future expiry returns normally, i.e. exits 0."""
    TokenStore(cred_path).save(
        {"access_token": "access", "expires_at": time.time() + 3600}
    )
    args = _args(auth_action="status", provider="truefoundry")

    await auth_cmd.auth_command(args, _config())

    assert "valid for" in capsys.readouterr().out


@pytest.mark.parametrize(
    "record",
    [
        pytest.param({"access_token": "access"}, id="absent"),
        pytest.param(
            {"access_token": "access", "expires_at": None}, id="null"
        ),
        pytest.param(
            {"access_token": "access", "expires_at": "soon"}, id="string"
        ),
        pytest.param({"access_token": "access", "expires_at": True}, id="bool"),
    ],
)
async def test_status_unknown_expiry_exits_one(
    cred_path: Path, capsys, record: dict[str, Any]
) -> None:
    """An unreadable expiry is not a success.

    The exit code is the contract (0 only for a signed-in, unexpired
    credential), so a credential whose lifetime cannot be read must not report
    success just because it carries an access token.
    """
    TokenStore(cred_path).save(record)
    args = _args(auth_action="status", provider="truefoundry")

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(args, _config())

    assert excinfo.value.code == 1
    assert "unknown" in capsys.readouterr().out


# --- logout -----------------------------------------------------------------


async def test_logout_removes_the_file_and_is_idempotent(
    cred_path: Path, capsys
) -> None:
    TokenStore(cred_path).save({"access_token": "access", "refresh_token": "r"})
    args = _args(auth_action="logout", provider="truefoundry")

    await auth_cmd.auth_command(args, _config())
    assert not cred_path.exists()
    assert "Signed out of truefoundry" in capsys.readouterr().out

    # A second logout succeeds and reports there was nothing to remove.
    await auth_cmd.auth_command(args, _config())
    assert "Not signed in to truefoundry" in capsys.readouterr().out


# --- the runtime (index/mcp) never prompts ----------------------------------


async def test_expired_refresh_never_prompts(tmp_path: Path, monkeypatch) -> None:
    """The runtime path fails with a login hint; it never calls input/print."""
    server = FakeTrueFoundry()
    store = TokenStore(tmp_path / "truefoundry.json")
    store.save(
        {
            "access_token": "expired",
            "refresh_token": "spent",
            "expires_at": time.time() - 1,
        }
    )
    provider = TrueFoundryAuth(
        store,
        control_plane_url="https://ctrl.example.com",
        tenant="acme",
        client=server.client(),
    )

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the runtime path must never prompt")

    monkeypatch.setattr("builtins.input", _boom)
    monkeypatch.setattr("builtins.print", _boom)

    with pytest.raises(AuthRequiredError) as excinfo:
        await provider.get_token()

    assert "chunkhound auth login truefoundry" in str(excinfo.value)


def test_identity_is_read_from_the_jwt_unverified() -> None:
    token = make_jwt(time.time() + 60, sub="carol")
    payload = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "=="))
    assert payload["sub"] == "carol"
    # A non-JWT value simply has no identity.
    assert auth_cmd._identity("not-a-jwt") is None
