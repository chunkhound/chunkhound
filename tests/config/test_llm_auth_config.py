"""Config-layer contract tests for the LLM auth settings (Phase B, R3.5/R3.8).

These drive the *normal loader* — ``Config`` with its env / file / CLI layers —
rather than constructing ``LLMConfig`` directly, so they prove the new fields
are reachable the way a user reaches them, and that a cross-layer conflict (a
stray ``CHUNKHOUND_LLM_API_KEY`` next to ``auth_method: "oauth"`` from a file)
is caught on the final merged config, before any network call.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from chunkhound.auth import (
    TrueFoundryAuth,
    UnsafeVerificationUrlError,
    resolve_auth,
)
from chunkhound.core.config.config import Config

SECRET = "sk-never-print-this"
OAUTH_LLM = {
    "provider": "truefoundry",
    "base_url": "https://gw.example/api/llm",
    "model": "acct/model",
    "auth_method": "oauth",
    "oauth_provider": "truefoundry",
    "oauth_options": {"control_plane_url": "https://ctrl.example", "tenant": "acme"},
}


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralize CHUNKHOUND_* env vars and point HOME at a scratch dir."""
    for key in list(os.environ):
        if key.startswith("CHUNKHOUND_"):
            monkeypatch.delenv(key, raising=False)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


@pytest.fixture
def proj(tmp_path: Path) -> Path:
    path = tmp_path / "proj"
    path.mkdir()
    return path


# --- default / backward compatibility ---------------------------------------


def test_default_llm_auth_is_api_key(proj: Path) -> None:
    """Existing configs keep loading as api_key mode."""
    config = Config(target_dir=proj, llm={"provider": "openai", "api_key": SECRET})

    assert config.llm is not None
    assert config.llm.auth_method == "api_key"
    assert config.llm.oauth_provider is None
    assert config.llm.oauth_options == {}


# --- env vars ---------------------------------------------------------------


def test_env_populates_auth_fields_and_nested_options(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CHUNKHOUND_LLM_AUTH_METHOD and nested oauth options reach the config."""
    monkeypatch.setenv("CHUNKHOUND_LLM_PROVIDER", "truefoundry")
    monkeypatch.setenv("CHUNKHOUND_LLM_BASE_URL", "https://gw.example/api/llm")
    monkeypatch.setenv("CHUNKHOUND_LLM_MODEL", "acct/model")
    monkeypatch.setenv("CHUNKHOUND_LLM_AUTH_METHOD", "oauth")
    monkeypatch.setenv("CHUNKHOUND_LLM_OAUTH_PROVIDER", "truefoundry")
    monkeypatch.setenv(
        "CHUNKHOUND_LLM_OAUTH_OPTIONS__CONTROL_PLANE_URL", "https://ctrl.example"
    )
    monkeypatch.setenv("CHUNKHOUND_LLM_OAUTH_OPTIONS__TENANT", "acme")

    config = Config(target_dir=proj)

    assert config.llm is not None
    assert config.llm.auth_method == "oauth"
    assert config.llm.oauth_provider == "truefoundry"
    assert config.llm.oauth_options["tenant"] == "acme"
    assert config.llm.oauth_options["control_plane_url"] == "https://ctrl.example"


def test_env_verification_hosts_is_a_single_host_allow_list(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The nested env var sets a string; it must become one host, not chars.

    B1: iterating the string would leave the allow-list as its characters,
    refusing the real host and accepting ``https://c/...``.
    """
    monkeypatch.setenv("CHUNKHOUND_LLM_PROVIDER", "truefoundry")
    monkeypatch.setenv("CHUNKHOUND_LLM_BASE_URL", "https://gw.example/api/llm")
    monkeypatch.setenv("CHUNKHOUND_LLM_MODEL", "acct/model")
    monkeypatch.setenv("CHUNKHOUND_LLM_AUTH_METHOD", "oauth")
    monkeypatch.setenv("CHUNKHOUND_LLM_OAUTH_PROVIDER", "truefoundry")
    monkeypatch.setenv(
        "CHUNKHOUND_LLM_OAUTH_OPTIONS__CONTROL_PLANE_URL", "https://ctrl.example"
    )
    monkeypatch.setenv("CHUNKHOUND_LLM_OAUTH_OPTIONS__TENANT", "acme")
    monkeypatch.setenv(
        "CHUNKHOUND_LLM_OAUTH_OPTIONS__VERIFICATION_HOSTS", "sso.acme.io"
    )

    config = Config(target_dir=proj)
    assert config.llm is not None
    auth = resolve_auth(config.llm)

    assert isinstance(auth, TrueFoundryAuth)
    assert auth._verification_hosts == ("sso.acme.io",)
    assert auth.validate_verification_url("https://sso.acme.io/device")
    with pytest.raises(UnsafeVerificationUrlError):
        auth.validate_verification_url("https://ctrl.example/device")
    with pytest.raises(UnsafeVerificationUrlError):
        auth.validate_verification_url("https://c/device")


def test_cli_verification_hosts_is_a_single_host_allow_list(proj: Path) -> None:
    """The CLI flag produces a string too; the same normalisation applies."""
    args = SimpleNamespace(
        command="index",
        llm_provider="truefoundry",
        llm_base_url="https://gw.example/api/llm",
        llm_synthesis_model="acct/model",
        llm_auth_method="oauth",
        llm_oauth_provider="truefoundry",
        llm_oauth_option=[
            "control_plane_url=https://ctrl.example",
            "tenant=acme",
            "verification_hosts=sso.acme.io",
        ],
    )

    config = Config(args=args, target_dir=proj)
    assert config.llm is not None
    auth = resolve_auth(config.llm)

    assert isinstance(auth, TrueFoundryAuth)
    assert auth._verification_hosts == ("sso.acme.io",)


# --- CLI flags --------------------------------------------------------------


def test_cli_flags_populate_auth_fields(proj: Path) -> None:
    """The CLI flags populate the same fields and options as the env vars."""
    args = SimpleNamespace(
        command="index",
        llm_provider="truefoundry",
        llm_base_url="https://gw.example/api/llm",
        llm_synthesis_model="acct/model",
        llm_auth_method="oauth",
        llm_oauth_provider="truefoundry",
        llm_oauth_option=[
            "control_plane_url=https://ctrl.example",
            "tenant=acme",
        ],
    )

    config = Config(args=args, target_dir=proj)

    assert config.llm is not None
    assert config.llm.auth_method == "oauth"
    assert config.llm.oauth_options == {
        "control_plane_url": "https://ctrl.example",
        "tenant": "acme",
    }


def test_oauth_option_flag_keeps_values_containing_equals(proj: Path) -> None:
    """A URL with a query string survives the KEY=VALUE split."""
    args = SimpleNamespace(
        command="index",
        llm_provider="truefoundry",
        llm_base_url="https://gw.example/api/llm",
        llm_synthesis_model="acct/model",
        llm_auth_method="oauth",
        llm_oauth_provider="truefoundry",
        llm_oauth_option=["control_plane_url=https://ctrl.example?a=1&b=2"],
    )

    config = Config(args=args, target_dir=proj)

    assert config.llm is not None
    assert config.llm.oauth_options["control_plane_url"] == (
        "https://ctrl.example?a=1&b=2"
    )


def test_malformed_oauth_option_flag_is_rejected(proj: Path) -> None:
    """A flag without KEY=VALUE fails loudly instead of being ignored."""
    args = SimpleNamespace(command="index", llm_oauth_option=["no-equals-sign"])

    with pytest.raises(ValueError, match="KEY=VALUE"):
        Config(args=args, target_dir=proj)


# --- the mutual-exclusion matrix, through the loader ------------------------


@pytest.mark.parametrize(
    "llm",
    [
        {**OAUTH_LLM, "api_key": SECRET},
        {"provider": "truefoundry", "auth_method": "oauth"},
        {
            "provider": "truefoundry",
            "auth_method": "oauth",
            "oauth_provider": "nope",
        },
        {"provider": "openai", "oauth_provider": "truefoundry"},
        {"provider": "openai", "oauth_options": {"tenant": "acme"}},
        # B2: the token would go to a gateway that did not issue it.
        {
            "provider": "openai",
            "auth_method": "oauth",
            "oauth_provider": "truefoundry",
        },
    ],
)
def test_contradictory_llm_auth_configs_raise(proj: Path, llm: dict) -> None:
    """Every contradictory combination raises when the config loads."""
    with pytest.raises(ValidationError) as excinfo:
        Config(target_dir=proj, llm=dict(llm))

    assert SECRET not in str(excinfo.value)


def test_cross_layer_env_key_conflicts_with_file_oauth(
    proj: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An env api_key plus oauth from the config is an error, not an override."""
    monkeypatch.setenv("CHUNKHOUND_LLM_API_KEY", SECRET)

    with pytest.raises(ValidationError) as excinfo:
        Config(target_dir=proj, llm=dict(OAUTH_LLM))

    message = str(excinfo.value)
    assert "CHUNKHOUND_LLM_API_KEY" in message
    assert SECRET not in message


def test_oauth_section_cannot_mix_an_api_key_role(proj: Path) -> None:
    """The Phase-1 limit: one section, one method, one provider."""
    llm = {
        **OAUTH_LLM,
        "utility_provider": "openai",
        "utility_model": "gpt-5-nano",
    }

    with pytest.raises(ValidationError) as excinfo:
        Config(target_dir=proj, llm=llm)

    assert "whole llm section" in str(excinfo.value)


def test_oauth_requires_an_oauth_capable_provider(proj: Path) -> None:
    """A provider that cannot carry a bearer token is rejected under oauth."""
    with pytest.raises(ValidationError) as excinfo:
        Config(
            target_dir=proj,
            llm={
                "provider": "anthropic",
                "auth_method": "oauth",
                "oauth_provider": "truefoundry",
            },
        )

    assert "oauth" in str(excinfo.value)


def test_valid_oauth_config_loads(proj: Path) -> None:
    """The good path: exactly one method, an OAuth-capable provider."""
    config = Config(target_dir=proj, llm=dict(OAUTH_LLM))

    assert config.llm is not None
    assert config.llm.auth_method == "oauth"
    assert config.llm.oauth_provider == "truefoundry"


def test_llm_oauth_and_embedding_api_key_coexist(proj: Path) -> None:
    """The rule is per section: an OAuth LLM next to an api-key embedding works.

    This is what keeps the later embedding/rerank OAuth work additive.
    """
    config = Config(
        target_dir=proj,
        llm=dict(OAUTH_LLM),
        embedding={
            "provider": "openai",
            "api_key": SECRET,
            "model": "text-embedding-3-small",
        },
    )

    assert config.llm is not None and config.llm.auth_method == "oauth"
    assert config.embedding is not None
    assert config.embedding.api_key is not None
