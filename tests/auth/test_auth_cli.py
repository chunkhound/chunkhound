"""Tests for the ``chunkhound auth`` CLI surface.

The provider, the token store and the fake control plane are the real code used
elsewhere in ``tests/auth``. The CLI's real ``build_oauth_provider`` and
``token_store_path`` run, except in the one test that deliberately substitutes a
non-device-flow provider to exercise the capability check. Two true external
boundaries are faked: the network (``httpx.AsyncClient`` is redirected onto the
fake control plane's ``MockTransport``) and the filesystem home (``HOME`` is
pointed at ``tmp_path``, so the credential lands in a temp directory). Covered:
login stores the tokens (mode 0600) and prints no token values, login refuses an
unsafe verification URL, login surfaces a bounded timeout, ``status`` reports
expiry and identity without any network call, ``logout`` is idempotent, and the
non-interactive refresh path never prompts.
"""

from __future__ import annotations

import stat
import sys
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from chunkhound.api.cli.commands import auth as auth_cmd
from chunkhound.api.cli.parsers import create_parser
from chunkhound.auth import AuthRequiredError, TokenStore, TrueFoundryAuth
from chunkhound.core.config.config import Config
from tests.auth.fake_truefoundry import FakeTrueFoundry, make_jwt

# --- helpers ----------------------------------------------------------------


@pytest.fixture
def auth_home(tmp_path: Path, monkeypatch) -> Path:
    """Point ``$HOME`` at a temp dir so the real store path is used, not a mock.

    ``token_store_path`` resolves ``Path.home()/.chunkhound/auth/<provider>.json``,
    so overriding ``HOME`` exercises the real path-building code rather than
    patching it away; the credential then lands under ``tmp_path``.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    return tmp_path / ".chunkhound" / "auth" / "truefoundry.json"


@pytest.fixture
def fake_transport(monkeypatch):
    """Redirect every ``httpx.AsyncClient`` onto a chosen fake control plane.

    The provider opens its own client internally (``build_oauth_provider`` passes
    no transport), so the network boundary is patched once here rather than the
    CLI's provider-construction seam. Call the returned setter with the server
    the current test wants; the fake's own client is built from the real
    constructor beforehand, so patching cannot recurse into itself.
    """
    real_client = httpx.AsyncClient
    current: dict[str, FakeTrueFoundry] = {}

    def select(server: FakeTrueFoundry) -> FakeTrueFoundry:
        current["server"] = server
        return server

    def _client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        # A fresh client per call: the provider enters/exits it as a context
        # manager, and a client cannot be reopened once closed. All of them share
        # the one server, so request bookkeeping stays on the fake.
        return real_client(transport=current["server"].transport())

    monkeypatch.setattr(httpx, "AsyncClient", _client)
    return select


def _config(*, provider: str = "truefoundry", **llm_kwargs: Any) -> Any:
    """A stand-in ``Config`` carrying only the ``llm`` section the CLI reads."""
    llm = SimpleNamespace(
        provider=provider,
        oauth_options=llm_kwargs.pop("oauth_options", {}),
        ssl_verify=llm_kwargs.pop("ssl_verify", None),
        **llm_kwargs,
    )
    return SimpleNamespace(llm=llm)


def _args(**overrides: Any) -> Namespace:
    base = dict(
        command="auth",
        auth_action="login",
        auth_provider="truefoundry",
        auth_oauth_option=None,
        verbose=False,
    )
    base.update(overrides)
    return Namespace(**base)


def _truefoundry_options() -> dict[str, Any]:
    """The ``oauth_options`` a real ``truefoundry`` provider needs to build."""
    return {"control_plane_url": "https://ctrl.example.com", "tenant": "acme"}


# --- the provider argument is optional ----------------------------------------


async def test_llm_provider_alone_drives_login_refresh_status_and_logout(
    tmp_path: Path, auth_home: Path, fake_transport, monkeypatch, capsys
) -> None:
    """No provider name anywhere but ``llm.provider``, from login to logout."""
    server = fake_transport(FakeTrueFoundry())
    monkeypatch.setattr("chunkhound.auth.truefoundry.webbrowser.open", lambda url: True)

    async def run(action: str) -> Config:
        args = create_parser().parse_args(["auth", action])
        config = Config(
            args=args,
            target_dir=tmp_path,
            llm={
                "provider": "truefoundry",
                "base_url": "https://gw.example/api/llm",
                "model": "acct/model",
                "auth_method": "oauth",
                "oauth_options": _truefoundry_options(),
            },
        )
        await auth_cmd.auth_command(args, config)
        return config

    config = await run("login")
    store = TokenStore(auth_home)
    signed_in = store.load()
    assert signed_in is not None

    # Once the access token expires, an LLM request refreshes it silently.
    store.save({**signed_in, "expires_at": time.time() - 1})
    assert config.llm is not None
    utility, _ = config.llm.get_provider_configs()
    token = await utility["api_key"]()
    refreshed = store.load()
    assert refreshed is not None
    assert token == refreshed["access_token"]
    assert refreshed["refresh_token"] != signed_in["refresh_token"]
    assert server.token_requests()[-1]["grantType"] == "refresh_token"

    await run("status")
    await run("logout")
    assert not auth_home.exists()
    out = capsys.readouterr().out
    assert "Provider:        truefoundry" in out
    assert "Signed out of truefoundry" in out


@pytest.mark.parametrize("action", ["login", "status", "logout"])
async def test_no_argument_and_no_oauth_gateway_explains_both_fixes(
    action: str, capsys
) -> None:
    """The message names a gateway to configure and the explicit form to run."""
    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(
            _args(auth_action=action, auth_provider=None), _config(provider="openai")
        )

    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "truefoundry" in err
    assert f"chunkhound auth {action} <provider>" in err


async def test_explicit_provider_works_without_a_project_config(
    auth_home: Path, fake_transport, monkeypatch
) -> None:
    """``auth login truefoundry --llm-oauth-option ...`` needs no llm section."""
    fake_transport(FakeTrueFoundry())
    monkeypatch.setattr("chunkhound.auth.truefoundry.webbrowser.open", lambda url: True)
    options = [f"{key}={value}" for key, value in _truefoundry_options().items()]

    await auth_cmd.auth_command(
        _args(auth_oauth_option=options), SimpleNamespace(llm=None)
    )

    assert TokenStore(auth_home).load() is not None


# --- login ------------------------------------------------------------------


async def test_login_stores_tokens_privately_and_prints_no_secrets(
    auth_home: Path, fake_transport, monkeypatch, capsys
) -> None:
    fake_transport(FakeTrueFoundry(pending_times=1))
    opened: list[str] = []
    monkeypatch.setattr(
        "chunkhound.auth.truefoundry.webbrowser.open",
        lambda url: opened.append(url) or True,
    )

    await auth_cmd.auth_command(_args(), _config(oauth_options=_truefoundry_options()))

    out, err = capsys.readouterr()
    record = TokenStore(auth_home).load()
    assert record is not None
    assert record["access_token"] and record["refresh_token"]
    # The credential file is owner-only. POSIX modes are not enforced on
    # Windows, so the check only applies where the mode carries meaning.
    if sys.platform != "win32":
        assert stat.S_IMODE(auth_home.stat().st_mode) == 0o600
    # The output names the provider and code, but never a token value.
    assert "Signed in to truefoundry" in out
    assert "USER-1" in out
    assert record["access_token"] not in out
    assert record["access_token"] not in err
    assert record["refresh_token"] not in out
    # The (allow-listed) verification URL was handed to the browser.
    assert opened == ["https://ctrl.example.com/device?user_code=USER-1"]


async def test_login_polls_through_pending_then_succeeds(
    auth_home: Path, fake_transport, monkeypatch
) -> None:
    """A 202 'pending' answer is retried, not treated as failure."""
    fake_transport(FakeTrueFoundry(pending_times=2))
    monkeypatch.setattr("chunkhound.auth.truefoundry.webbrowser.open", lambda url: True)

    await auth_cmd.auth_command(_args(), _config(oauth_options=_truefoundry_options()))

    assert TokenStore(auth_home).load() is not None


async def test_login_refuses_an_unsafe_verification_url(
    auth_home: Path, fake_transport, monkeypatch, capsys
) -> None:
    """A non-https URL from the server is refused before the browser opens."""
    fake_transport(FakeTrueFoundry(verification_scheme="http"))
    opened: list[str] = []
    monkeypatch.setattr(
        "chunkhound.auth.truefoundry.webbrowser.open",
        lambda url: opened.append(url) or True,
    )

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(
            _args(), _config(oauth_options=_truefoundry_options())
        )

    assert excinfo.value.code == 1
    assert "https" in capsys.readouterr().err
    assert opened == []


async def test_login_timeout_exits_nonzero(
    auth_home: Path, fake_transport, monkeypatch, capsys
) -> None:
    """A timed-out device authorization is a clean exit 1, not a traceback.

    The real provider's poll loop runs against a server that never approves. The
    deadline is shortened and the sleep is stubbed so the bounded timeout is
    exercised without waiting in real time; ``complete_device_login`` is the real
    method, only its clock is controlled.
    """
    fake_transport(FakeTrueFoundry(pending_times=10_000))
    original = TrueFoundryAuth.complete_device_login

    async def _fast_timeout(
        self: TrueFoundryAuth,
        device: Any,
        *,
        deadline_seconds: float = 300.0,
        sleep: Any = None,
    ) -> Any:
        async def _no_sleep(_seconds: float) -> None:
            return None

        return await original(self, device, deadline_seconds=0.01, sleep=_no_sleep)

    monkeypatch.setattr(TrueFoundryAuth, "complete_device_login", _fast_timeout)

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(
            _args(), _config(oauth_options=_truefoundry_options())
        )

    assert excinfo.value.code == 1
    assert "chunkhound auth login truefoundry" in capsys.readouterr().err


async def test_login_unknown_provider_lists_registered_names(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(_args(auth_provider="nope"), _config())

    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "Unknown auth provider" in err
    assert "truefoundry" in err


async def test_login_without_a_device_flow_fails_cleanly(
    auth_home: Path, capsys
) -> None:
    """A registered OAuth provider with no device flow cannot be logged in.

    The provider is registered for real (the registry is the extension point a
    plugin would use) and built through the real ``build_oauth_provider``; it
    implements ``get_token`` alone, so the CLI's capability check — not a
    hand-rolled stub — is what refuses the login.
    """
    from chunkhound.auth import AuthProvider, registry

    class _TokenOnlyProvider(AuthProvider):
        name = "tokenonly"

        def __init__(self, store: Any, **_options: Any) -> None:
            self.store = store

        async def get_token(self) -> str:  # pragma: no cover - never called
            return "token"

    saved = dict(registry._REGISTRY)
    registry._REGISTRY[_TokenOnlyProvider.name] = _TokenOnlyProvider

    try:
        with pytest.raises(SystemExit) as excinfo:
            await auth_cmd.auth_command(_args(auth_provider="tokenonly"), _config())
    finally:
        registry._REGISTRY.clear()
        registry._REGISTRY.update(saved)

    assert excinfo.value.code == 1
    assert "interactive login" in capsys.readouterr().err


# --- status -----------------------------------------------------------------


async def test_status_reports_expiry_and_identity_without_tokens(
    auth_home: Path, capsys
) -> None:
    TokenStore(auth_home).save(
        {
            "access_token": make_jwt(time.time() + 3600, sub="alice@example.com"),
            "refresh_token": "refresh-secret",
            "expires_at": time.time() + 3600,
        }
    )
    args = _args(auth_action="status", auth_provider="truefoundry")

    await auth_cmd.auth_command(args, _config())

    out = capsys.readouterr().out
    assert "Provider:        truefoundry" in out
    assert "alice@example.com" in out
    assert "valid for" in out
    assert "refresh-secret" not in out


async def test_status_not_signed_in_exits_one(auth_home: Path, capsys) -> None:
    args = _args(auth_action="status", auth_provider="truefoundry")

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(args, _config())

    assert excinfo.value.code == 1
    assert "Not signed in to truefoundry" in capsys.readouterr().out


async def test_status_expired_credential_exits_one(auth_home: Path, capsys) -> None:
    TokenStore(auth_home).save(
        {"access_token": "access", "expires_at": time.time() - 60}
    )
    args = _args(auth_action="status", auth_provider="truefoundry")

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(args, _config())

    assert excinfo.value.code == 1
    assert "expired" in capsys.readouterr().out


async def test_status_valid_credential_exits_zero(auth_home: Path, capsys) -> None:
    """A credential with a future expiry returns normally, i.e. exits 0."""
    TokenStore(auth_home).save(
        {"access_token": "access", "expires_at": time.time() + 3600}
    )
    args = _args(auth_action="status", auth_provider="truefoundry")

    await auth_cmd.auth_command(args, _config())

    assert "valid for" in capsys.readouterr().out


@pytest.mark.parametrize(
    "record",
    [
        pytest.param({"access_token": "access"}, id="absent"),
        pytest.param({"access_token": "access", "expires_at": None}, id="null"),
        pytest.param({"access_token": "access", "expires_at": "soon"}, id="string"),
        pytest.param({"access_token": "access", "expires_at": True}, id="bool"),
    ],
)
async def test_status_unknown_expiry_exits_one(
    auth_home: Path, capsys, record: dict[str, Any]
) -> None:
    """An unreadable expiry is not a success.

    The exit code is the contract (0 only for a signed-in, unexpired
    credential), so a credential whose lifetime cannot be read must not report
    success just because it carries an access token.
    """
    TokenStore(auth_home).save(record)
    args = _args(auth_action="status", auth_provider="truefoundry")

    with pytest.raises(SystemExit) as excinfo:
        await auth_cmd.auth_command(args, _config())

    assert excinfo.value.code == 1
    assert "unknown" in capsys.readouterr().out


# --- logout -----------------------------------------------------------------


async def test_logout_removes_the_file_and_is_idempotent(
    auth_home: Path, capsys
) -> None:
    TokenStore(auth_home).save({"access_token": "access", "refresh_token": "r"})
    args = _args(auth_action="logout", auth_provider="truefoundry")

    await auth_cmd.auth_command(args, _config())
    assert not auth_home.exists()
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
    """``_identity`` reads the display claim from a JWT without verifying it."""
    token = make_jwt(time.time() + 60, sub="carol")
    assert auth_cmd._identity(token) == "carol"
    # A non-JWT value simply has no identity.
    assert auth_cmd._identity("not-a-jwt") is None
    # A JWT with no recognised claim has no identity either.
    assert auth_cmd._identity(make_jwt(time.time() + 60, sub="")) is None


def test_auth_login_parse_does_not_override_the_embedding_provider(
    tmp_path: Path,
) -> None:
    """A real parse of ``auth login <provider>`` must not leak into embedding config.

    Regression test for issue #803: the ``login``/``status``/``logout``
    subparsers and ``EmbeddingConfig.extract_cli_overrides`` both read a bare
    ``args.provider``, so ``chunkhound auth login truefoundry`` turned the
    OAuth provider name into an embedding-provider override and failed config
    validation (``Input should be 'openai' or 'voyageai'``) before the device
    flow could even start.
    """
    parser = create_parser()
    args = parser.parse_args(["auth", "login", "truefoundry"])
    assert args.auth_provider == "truefoundry"
    assert not hasattr(args, "provider")

    config = Config(
        args=args,
        target_dir=tmp_path,
        llm={
            "provider": "truefoundry",
            "base_url": "https://gw.example/api/llm",
            "model": "acct/model",
            "auth_method": "oauth",
        },
    )

    assert config.embedding is None
    assert config.llm is not None
    assert config.llm.provider == "truefoundry"
