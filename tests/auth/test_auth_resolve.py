"""Contract tests for the shared auth-settings validation and resolution.

Phase B, step 6: the mutual-exclusion table from the design. Every
contradictory combination must raise with a message that names the fields and
the fix and never contains the key value; a config that selects exactly one
method must resolve to the matching provider. The check is shared by the
``LLMConfig`` model validator and by ``resolve_auth``, so both paths are
exercised here.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import SecretStr, ValidationError

from chunkhound.auth import (
    ApiKeyAuth,
    AuthConfigurationError,
    DeviceFlowOAuthProvider,
    TrueFoundryAuth,
    resolve_auth,
    token_store_path,
    validate_auth_settings,
)
from chunkhound.core.config.llm_config import LLMConfig

SECRET = "sk-do-not-print-me"


@pytest.fixture(autouse=True)
def _clean_llm_env(monkeypatch) -> None:
    """Keep the ambient environment from deciding these assertions.

    LLMConfig is a BaseSettings model, so a CHUNKHOUND_LLM_* variable left over
    from the shell would change what each test builds.
    """
    for name in list(os.environ):
        if name.upper().startswith("CHUNKHOUND_LLM_"):
            monkeypatch.delenv(name, raising=False)


# --- the shared helper, on its own ------------------------------------------


def test_oauth_with_an_api_key_is_rejected_and_never_prints_the_key() -> None:
    """auth_method=oauth plus a key is an error; the key value never appears."""
    with pytest.raises(AuthConfigurationError) as excinfo:
        validate_auth_settings(
            section="llm",
            auth_method="oauth",
            api_key=SecretStr(SECRET),
            oauth_provider="truefoundry",
        )

    message = str(excinfo.value)
    assert "auth_method" in message and "oauth" in message
    assert "api_key" in message
    assert 'set auth_method to "api_key"' in message
    assert SECRET not in message


def test_api_key_source_is_named_when_known() -> None:
    """The message names the env var the stray key came from."""
    with pytest.raises(AuthConfigurationError) as excinfo:
        validate_auth_settings(
            section="llm",
            auth_method="oauth",
            api_key="sk-x",
            oauth_provider="truefoundry",
            api_key_source="CHUNKHOUND_LLM_API_KEY",
        )

    assert "CHUNKHOUND_LLM_API_KEY" in str(excinfo.value)


def test_api_key_method_with_oauth_provider_is_rejected() -> None:
    """OAuth settings without auth_method=oauth are never guessed at."""
    with pytest.raises(AuthConfigurationError) as excinfo:
        validate_auth_settings(
            section="llm", auth_method="api_key", oauth_provider="truefoundry"
        )

    assert 'set auth_method to "oauth"' in str(excinfo.value)


def test_api_key_method_with_oauth_options_is_rejected() -> None:
    """A stray oauth_options block under api_key mode is an error too."""
    with pytest.raises(AuthConfigurationError) as excinfo:
        validate_auth_settings(
            section="llm", auth_method="api_key", oauth_options={"tenant": "acme"}
        )

    assert "oauth_options" in str(excinfo.value)


def test_oauth_without_a_provider_is_rejected() -> None:
    """oauth_provider is required when auth_method is oauth."""
    with pytest.raises(AuthConfigurationError) as excinfo:
        validate_auth_settings(section="llm", auth_method="oauth")

    assert "oauth_provider" in str(excinfo.value)


def test_oauth_with_an_unregistered_provider_lists_the_registered_names() -> None:
    """An unknown provider fails and tells the user what is registered."""
    with pytest.raises(AuthConfigurationError) as excinfo:
        validate_auth_settings(
            section="llm", auth_method="oauth", oauth_provider="nope"
        )

    message = str(excinfo.value)
    assert "nope" in message
    assert "truefoundry" in message


def test_exactly_one_method_is_accepted() -> None:
    """The two valid shapes pass without raising."""
    validate_auth_settings(section="llm", auth_method="api_key", api_key="sk-x")
    validate_auth_settings(
        section="llm", auth_method="oauth", oauth_provider="truefoundry"
    )


def test_default_method_is_api_key() -> None:
    """An unset auth_method behaves as the api_key method."""
    validate_auth_settings(section="llm", auth_method=None, api_key="sk-x")


def test_unknown_method_is_rejected() -> None:
    """A value outside {api_key, oauth} is a clear error."""
    with pytest.raises(AuthConfigurationError):
        validate_auth_settings(section="llm", auth_method="magic")


# --- the LLMConfig model validator ------------------------------------------


def test_default_config_is_api_key_mode() -> None:
    """Existing configs are unchanged: auth_method defaults to api_key."""
    config = LLMConfig()

    assert config.auth_method == "api_key"
    assert config.oauth_provider is None
    assert config.oauth_options == {}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"auth_method": "oauth", "api_key": SECRET, "oauth_provider": "truefoundry"},
        {"auth_method": "oauth"},
        {"auth_method": "oauth", "oauth_provider": "nope"},
        {"auth_method": "api_key", "oauth_provider": "truefoundry"},
        {"auth_method": "api_key", "oauth_options": {"tenant": "acme"}},
    ],
)
def test_contradictory_configs_fail_at_load(kwargs) -> None:
    """Every contradictory combination raises when the config loads."""
    with pytest.raises(ValidationError) as excinfo:
        LLMConfig(**kwargs)

    assert SECRET not in str(excinfo.value)


def test_cross_layer_conflict_env_key_with_file_oauth(monkeypatch) -> None:
    """A stray CHUNKHOUND_LLM_API_KEY with oauth from a file is an error.

    The key arrives from the environment while the OAuth choice comes from the
    config, exactly the cross-layer case the design calls out.
    """
    monkeypatch.setenv("CHUNKHOUND_LLM_API_KEY", SECRET)

    with pytest.raises(ValidationError) as excinfo:
        LLMConfig(auth_method="oauth", oauth_provider="truefoundry")

    message = str(excinfo.value)
    assert "CHUNKHOUND_LLM_API_KEY" in message
    assert SECRET not in message


def test_oauth_method_is_read_from_the_environment(monkeypatch) -> None:
    """CHUNKHOUND_LLM_AUTH_METHOD follows the existing env pattern."""
    monkeypatch.setenv("CHUNKHOUND_LLM_PROVIDER", "truefoundry")
    monkeypatch.setenv("CHUNKHOUND_LLM_BASE_URL", "https://gw.example/api/llm")
    monkeypatch.setenv("CHUNKHOUND_LLM_MODEL", "acct/model")
    monkeypatch.setenv("CHUNKHOUND_LLM_AUTH_METHOD", "oauth")
    monkeypatch.setenv("CHUNKHOUND_LLM_OAUTH_PROVIDER", "truefoundry")

    config = LLMConfig()

    assert config.auth_method == "oauth"
    assert config.oauth_provider == "truefoundry"


def test_load_from_env_reads_the_auth_fields(monkeypatch) -> None:
    """The explicit env loader also carries the new fields."""
    monkeypatch.setenv("CHUNKHOUND_LLM_AUTH_METHOD", "OAUTH")
    monkeypatch.setenv("CHUNKHOUND_LLM_OAUTH_PROVIDER", "truefoundry")

    loaded = LLMConfig.load_from_env()

    assert loaded["auth_method"] == "oauth"
    assert loaded["oauth_provider"] == "truefoundry"


def test_cli_flags_are_extracted() -> None:
    """--llm-auth-method / --llm-oauth-provider map onto the config fields."""
    args = SimpleNamespace(llm_auth_method="oauth", llm_oauth_provider="truefoundry")

    overrides = LLMConfig.extract_cli_overrides(args)

    assert overrides["auth_method"] == "oauth"
    assert overrides["oauth_provider"] == "truefoundry"


# --- resolve_auth ------------------------------------------------------------


def test_resolve_auth_returns_api_key_auth() -> None:
    """api_key mode resolves to the static provider."""
    config = LLMConfig(provider="openai", api_key=SECRET)

    auth = resolve_auth(config)

    assert isinstance(auth, ApiKeyAuth)


def test_resolve_auth_returns_the_oauth_provider() -> None:
    """oauth mode resolves to the registered provider, built from options."""
    config = LLMConfig(
        provider="truefoundry",
        base_url="https://gw.example/api/llm",
        model="acct/model",
        auth_method="oauth",
        oauth_provider="truefoundry",
        oauth_options={"control_plane_url": "https://ctrl.example", "tenant": "acme"},
    )

    auth = resolve_auth(config)

    assert isinstance(auth, TrueFoundryAuth)
    assert auth.name == "truefoundry"
    assert auth.store.path == token_store_path("truefoundry")


def test_resolve_auth_repeats_the_validation() -> None:
    """A config built outside the loader cannot bypass the check."""
    rogue = SimpleNamespace(
        auth_method="oauth",
        api_key=SecretStr(SECRET),
        oauth_provider="truefoundry",
        oauth_options={},
    )

    with pytest.raises(AuthConfigurationError) as excinfo:
        resolve_auth(cast(LLMConfig, rogue))

    assert SECRET not in str(excinfo.value)


def test_resolve_auth_requires_a_key_in_api_key_mode() -> None:
    """api_key mode without a key is a clear error, not an empty credential."""
    config = LLMConfig(provider="openai")

    with pytest.raises(AuthConfigurationError):
        resolve_auth(config)


def test_token_store_path_is_per_provider() -> None:
    """Each provider gets its own credential file under ~/.chunkhound/auth."""
    path = token_store_path("truefoundry")

    assert path.name == "truefoundry.json"
    assert path.parent.name == "auth"
    assert path.parent.parent.name == ".chunkhound"


# --- R2.4: a test-registered provider resolves from config -------------------


class _DummyOAuth(DeviceFlowOAuthProvider):
    """A minimal device-flow provider registered by a test, not by ChunkHound."""

    name = "dummy-oauth"

    async def request_device_code(self) -> Any:
        return {}

    async def poll_token(self, device: Any) -> Any:
        return {}

    async def refresh(self, refresh_token: Any) -> Any:
        return {}


@pytest.fixture
def _restore_registry():
    """Snapshot the process registry so a test registration does not leak."""
    import chunkhound.auth.registry as registry_module

    saved = dict(registry_module._REGISTRY)
    yield
    registry_module._REGISTRY.clear()
    registry_module._REGISTRY.update(saved)


def test_test_registered_provider_resolves_from_config(
    _restore_registry, tmp_path, monkeypatch
) -> None:
    """A provider registered by a test is selectable via oauth_provider."""
    from dataclasses import replace

    from chunkhound.auth import register_auth_provider
    from chunkhound.core.config import provider_registry

    register_auth_provider(_DummyOAuth.name, _DummyOAuth)
    monkeypatch.setattr(
        "chunkhound.auth.resolve.token_store_path", lambda name: tmp_path / "t.json"
    )
    # Bind the gateway to the test identity provider, so the R2.4 check exercises
    # only registry resolution and not the gateway binding.
    monkeypatch.setitem(
        provider_registry.OPENAI_COMPATIBLE_PROVIDERS,
        "truefoundry",
        replace(
            provider_registry.OPENAI_COMPATIBLE_PROVIDERS["truefoundry"],
            oauth_provider=_DummyOAuth.name,
        ),
    )
    config = LLMConfig(
        provider="truefoundry",
        base_url="https://gw.example/api/llm",
        model="acct/model",
        auth_method="oauth",
        oauth_provider=_DummyOAuth.name,
    )

    auth = resolve_auth(config)

    assert isinstance(auth, _DummyOAuth)


# --- B2: the gateway is bound to its identity provider -----------------------


def test_oauth_token_cannot_target_an_unrelated_gateway() -> None:
    """provider=openai + oauth_provider=truefoundry must not resolve.

    Otherwise a TrueFoundry bearer token would be attached to requests going to
    api.openai.com.
    """
    with pytest.raises(AuthConfigurationError) as excinfo:
        validate_auth_settings(
            section="llm",
            auth_method="oauth",
            oauth_provider="truefoundry",
            provider="openai",
        )

    assert "openai" in str(excinfo.value)


def test_oauth_provider_must_match_the_gateway_binding(_restore_registry) -> None:
    """A registered identity provider that is not the gateway's own is refused."""
    from chunkhound.auth import register_auth_provider

    register_auth_provider(_DummyOAuth.name, _DummyOAuth)

    with pytest.raises(AuthConfigurationError) as excinfo:
        validate_auth_settings(
            section="llm",
            auth_method="oauth",
            oauth_provider=_DummyOAuth.name,
            provider="truefoundry",
        )

    message = str(excinfo.value)
    assert "wrong host" in message and "truefoundry" in message


def test_matching_gateway_binding_is_accepted() -> None:
    """The gateway's own identity provider passes."""
    validate_auth_settings(
        section="llm",
        auth_method="oauth",
        oauth_provider="truefoundry",
        provider="truefoundry",
    )


# --- N2: the provider name is used as a file name ---------------------------


def test_token_store_path_rejects_an_unsafe_provider_name() -> None:
    """A plugin name cannot escape the auth directory."""
    with pytest.raises(ValueError):
        token_store_path("../../etc/passwd")
    with pytest.raises(ValueError):
        token_store_path("Bad Name")


# --- M3: a bad option value is a config error, not a traceback --------------


def test_resolve_auth_wraps_a_bad_option_value(tmp_path, monkeypatch) -> None:
    """A right-named but invalid option becomes AuthConfigurationError."""
    monkeypatch.setattr(
        "chunkhound.auth.resolve.token_store_path", lambda name: tmp_path / "t.json"
    )
    config = LLMConfig(
        provider="truefoundry",
        base_url="https://gw.example/api/llm",
        model="acct/model",
        auth_method="oauth",
        oauth_provider="truefoundry",
        oauth_options={"tenant": "acme"},  # control_plane_url missing
    )

    with pytest.raises(AuthConfigurationError) as excinfo:
        resolve_auth(config)

    message = str(excinfo.value)
    assert "oauth_options" in message and "control_plane_url" in message


# --- R1.8: the section's TLS setting reaches the provider --------------------


def test_resolve_auth_threads_ssl_verify(tmp_path, monkeypatch) -> None:
    """llm.ssl_verify is forwarded to a provider that accepts it."""
    monkeypatch.setattr(
        "chunkhound.auth.resolve.token_store_path", lambda name: tmp_path / "t.json"
    )
    config = LLMConfig(
        provider="truefoundry",
        base_url="https://gw.example/api/llm",
        model="acct/model",
        auth_method="oauth",
        oauth_provider="truefoundry",
        oauth_options={"control_plane_url": "https://ctrl.example", "tenant": "acme"},
        ssl_verify=False,
    )

    auth = resolve_auth(config)

    assert isinstance(auth, TrueFoundryAuth)
    assert auth._ssl_verify is False
