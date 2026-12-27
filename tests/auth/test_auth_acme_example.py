"""The worked example must actually run, not just look right.

``examples/auth/acme_provider.py`` is imported by path (it is not part of the
installed package) and driven end to end: the three hooks through
``DeviceFlowOAuthProvider``, and ``chunkhound auth login`` against the same fake
control plane the built-in provider's tests use.
"""

from __future__ import annotations

import importlib.util
import stat
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chunkhound.api.cli.commands import auth as auth_cmd
from chunkhound.auth import (
    AuthProvider,
    DeviceFlowOAuthProvider,
    DeviceFlowProvider,
    TokenStore,
    TrueFoundryAuth,
    register_auth_provider,
    registry,
)
from tests.auth.fake_truefoundry import FakeTrueFoundry

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "examples" / "auth" / "acme_provider.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("acme_provider", EXAMPLE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def acme(monkeypatch):
    """Register the example provider, restoring the registry afterwards."""
    module = _load_example()
    saved = dict(registry._REGISTRY)
    register_auth_provider(module.AcmeSSO.name, module.AcmeSSO)
    yield module.AcmeSSO
    registry._REGISTRY.clear()
    registry._REGISTRY.update(saved)


def test_example_provider_is_a_device_flow_provider(acme) -> None:
    assert issubclass(acme, DeviceFlowOAuthProvider)
    assert issubclass(acme, AuthProvider)
    assert acme.name == "acme"


def test_device_flow_providers_conform_to_the_protocol(tmp_path: Path, acme) -> None:
    """The built-in and example providers satisfy the CLI's Protocol.

    ``DeviceFlowProvider`` is what ``chunkhound auth login`` narrows to, so a
    change to either provider that drops a member must fail here rather than at
    the login call site.
    """
    example = acme(
        TokenStore(tmp_path / "acme.json"),
        control_plane_url="https://ctrl.example.com",
        tenant="acme",
        client=FakeTrueFoundry(tenant="acme").client(),
    )
    builtin = TrueFoundryAuth(
        TokenStore(tmp_path / "truefoundry.json"),
        control_plane_url="https://ctrl.example.com",
        tenant="acme",
        client=FakeTrueFoundry().client(),
    )
    for provider in (example, builtin):
        assert isinstance(provider, DeviceFlowProvider)


async def test_example_hooks_exchange_a_device_code(tmp_path: Path, acme) -> None:
    server = FakeTrueFoundry(tenant="acme")
    provider = acme(
        TokenStore(tmp_path / "acme.json"),
        control_plane_url="https://ctrl.example.com",
        tenant="acme",
        client=server.client(),
    )

    device = await provider.request_device_code()
    payload = await provider.poll_token(device)

    assert payload["access_token"]
    assert payload["refresh_token"]
    # The access token is served from the store without a second poll.
    provider.save_login(payload)
    assert await provider.get_token() == payload["access_token"]


async def test_example_login_through_the_cli(
    tmp_path: Path, acme, monkeypatch, capsys
) -> None:
    """``chunkhound auth login acme`` stores the tokens, mode 0600, no secrets out."""
    path = tmp_path / "acme.json"
    monkeypatch.setattr(auth_cmd, "token_store_path", lambda provider: path)
    server = FakeTrueFoundry(tenant="acme")

    def fake_build(name, options=None, *, section="llm", ssl_verify=None):
        return acme(
            TokenStore(path),
            control_plane_url="https://ctrl.example.com",
            tenant="acme",
            client=server.client(),
        )

    monkeypatch.setattr(auth_cmd, "build_oauth_provider", fake_build)
    monkeypatch.setattr("webbrowser.open", lambda url: True)

    args = Namespace(
        command="auth",
        auth_action="login",
        auth_provider="acme",
        auth_oauth_option=None,
        verbose=False,
    )
    config: Any = SimpleNamespace(
        llm=SimpleNamespace(oauth_provider="acme", oauth_options={}, ssl_verify=None)
    )

    await auth_cmd.auth_command(args, config)

    out = capsys.readouterr().out
    assert "Signed in to acme" in out
    # POSIX modes are not enforced on Windows (NTFS ACLs apply there), so the
    # owner-only check only applies where the mode carries meaning.
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    record = TokenStore(path).load()
    assert record is not None and record["access_token"]
    assert record["access_token"] not in out
