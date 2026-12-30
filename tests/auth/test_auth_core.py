"""Contract tests for the auth interface, static provider and registry.

Covers spec FR-1 to FR-6 (interface + static auth), FR-23 to FR-27 (registry)
and their acceptance criteria. Provider discovery is tested with a fake entry
point so no package needs to be installed.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Any

import pytest

import chunkhound.auth as auth_pkg
import chunkhound.auth.registry as registry_module
from chunkhound.auth import (
    ApiKeyAuth,
    AuthProvider,
    AuthRequiredError,
    DeviceFlowOAuthProvider,
    UnknownAuthProviderError,
    discover_entry_point_providers,
    get_auth_provider,
    register_auth_provider,
    registered_auth_providers,
)


class _DummyAuth(AuthProvider):
    name = "dummy"

    async def get_token(self) -> str:
        return "dummy-token"


@pytest.fixture
def clean_registry():
    """Restore the module-level registry around each test."""
    saved = dict(registry_module._REGISTRY)
    registry_module._REGISTRY.clear()
    yield
    registry_module._REGISTRY.clear()
    registry_module._REGISTRY.update(saved)


# --- Interface and static auth (FR-1 to FR-6) -------------------------------


async def test_api_key_auth_returns_key() -> None:
    """AC-1: ApiKeyAuth returns the configured key unchanged."""
    assert await ApiKeyAuth("k").get_token() == "k"


async def test_api_key_auth_is_an_auth_provider() -> None:
    """FR-1/FR-2: ApiKeyAuth is reachable through the abstract interface."""
    provider: AuthProvider = ApiKeyAuth("k")
    assert await provider.get_token() == "k"


def test_auth_required_error_names_the_login_command() -> None:
    """FR-3: the message tells the user which command to run."""
    named = AuthRequiredError("Token expired.", provider="truefoundry")
    assert "chunkhound auth login truefoundry" in str(named)

    generic = AuthRequiredError("Token expired.")
    assert "chunkhound auth login" in str(generic)
    assert "<provider>" in str(generic)


def test_api_key_never_leaks_in_repr() -> None:
    """AC-12: the key is hidden from repr."""
    auth = ApiKeyAuth("s3cr3t")
    assert "s3cr3t" not in repr(auth)
    assert "s3cr3t" not in str(auth)


def test_auth_package_never_prints() -> None:
    """AC-13: the MCP-safe core contains no print() calls."""
    package_dir = Path(auth_pkg.__file__).parent
    pattern = re.compile(r"(?<![\w.])print\s*\(")
    offenders = [
        path.name
        for path in package_dir.rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


# --- Registry (FR-24 to FR-27) ----------------------------------------------


def test_registered_provider_resolves_by_name(clean_registry) -> None:
    """AC-14: a registered provider resolves by name."""
    register_auth_provider("dummy", _DummyAuth)
    assert get_auth_provider("dummy") is _DummyAuth


def test_unknown_provider_error_lists_registered_names(clean_registry) -> None:
    """AC-15: an unknown name raises an error that lists the registered names."""
    register_auth_provider("alpha", _DummyAuth)
    register_auth_provider("beta", _DummyAuth)

    with pytest.raises(UnknownAuthProviderError) as excinfo:
        get_auth_provider("nope")

    message = str(excinfo.value)
    assert "nope" in message
    assert "alpha" in message
    assert "beta" in message


def test_register_rejects_non_provider(clean_registry) -> None:
    """FR-24: the registered class must be an AuthProvider subclass."""
    with pytest.raises(TypeError):
        register_auth_provider("bad", object)  # type: ignore[arg-type]


def test_entry_point_discovery_registers_provider(clean_registry, monkeypatch) -> None:
    """AC-18: a discovered entry point registers a resolvable provider."""

    class _FakeEntryPoint:
        name = "acme"

        def load(self) -> Any:
            return _DummyAuth

    monkeypatch.setattr(
        registry_module, "_iter_entry_points", lambda: (_FakeEntryPoint(),)
    )

    discovered = discover_entry_point_providers()

    assert discovered == ("acme",)
    assert get_auth_provider("acme") is _DummyAuth
    assert "acme" in registered_auth_providers()


# --- Registration edge cases (FR-24, FR-27) ---------------------------------


def test_registering_a_name_twice_replaces_the_previous_class(
    clean_registry,
) -> None:
    """Re-registration is last-write-wins, so a test double or plugin can override."""

    class _Replacement(_DummyAuth):
        pass

    register_auth_provider("dummy", _DummyAuth)
    register_auth_provider("dummy", _Replacement)

    assert get_auth_provider("dummy") is _Replacement
    assert registered_auth_providers() == ("dummy",)


def test_entry_point_discovery_fails_fast_and_keeps_earlier_registrations(
    clean_registry, monkeypatch
) -> None:
    """FR-27: a broken entry point raises; earlier registrations survive."""

    class _GoodEntryPoint:
        name = "good"

        def load(self) -> Any:
            return _DummyAuth

    class _BrokenEntryPoint:
        name = "broken"

        def load(self) -> Any:
            raise ImportError("missing optional dependency")

    monkeypatch.setattr(
        registry_module,
        "_iter_entry_points",
        lambda: (_GoodEntryPoint(), _BrokenEntryPoint()),
    )

    with pytest.raises(ImportError):
        discover_entry_point_providers()

    assert get_auth_provider("good") is _DummyAuth
    with pytest.raises(UnknownAuthProviderError):
        get_auth_provider("broken")


# --- Device-flow subclasses must declare a registry name (FR-14) ------------


def test_device_flow_subclass_without_a_name_is_rejected() -> None:
    """FR-14: a concrete provider with no ``name`` fails at class definition."""

    with pytest.raises(TypeError) as excinfo:

        class _Nameless(DeviceFlowOAuthProvider):
            async def request_device_code(self) -> Any:
                return {}

            async def poll_token(self, device: Any) -> Any:
                return {}

            async def refresh(self, refresh_token: Any) -> Any:
                return {}

    assert "name" in str(excinfo.value)


def test_device_flow_subclass_with_a_blank_name_is_rejected() -> None:
    """FR-14: the registry key must be a non-empty string."""

    with pytest.raises(TypeError):

        class _BlankName(DeviceFlowOAuthProvider):
            name = ""

            async def request_device_code(self) -> Any:
                return {}

            async def poll_token(self, device: Any) -> Any:
                return {}

            async def refresh(self, refresh_token: Any) -> Any:
                return {}


def test_intermediate_abstract_base_may_omit_a_name() -> None:
    """An abstract base that only shares hooks needs no ``name`` of its own."""

    class _Intermediate(DeviceFlowOAuthProvider):
        async def request_device_code(self) -> Any:
            return {}

    class _Concrete(_Intermediate):
        name = "concrete"

        async def poll_token(self, device: Any) -> Any:
            return {}

        async def refresh(self, refresh_token: Any) -> Any:
            return {}

    assert _Concrete.name == "concrete"
    assert inspect.isabstract(_Intermediate)
    assert not inspect.isabstract(_Concrete)
