"""Contract tests for the LLM wiring of the auth framework (Phase B, step 7).

The provider config carries an async callable in OAuth mode, which the OpenAI
SDK calls per request -- so a rotated bearer token needs no client rebuild.
These tests prove that wiring end to end: the config emits a callable, the
OpenAI-compatible provider accepts it, and the SDK actually sends the *current*
token on each request. They also cover the two other step-7 items: the
``truefoundry`` provider spec and the credential-based availability check.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest
from openai import AsyncOpenAI

from chunkhound.auth import TokenStore, TrueFoundryAuth
from chunkhound.auth.resolve import token_store_path
from chunkhound.core.config.llm_config import LLMConfig
from chunkhound.core.exceptions.core import ConfigurationError
from chunkhound.llm_manager import LLMManager
from chunkhound.providers.llm.openai_compatible_provider import OpenAICompatibleProvider
from tests.auth.fake_truefoundry import FakeTrueFoundry

GATEWAY = "https://gw.example/api/llm"
OAUTH_OPTIONS = {"control_plane_url": "https://ctrl.example", "tenant": "acme"}


def _oauth_config(**overrides) -> LLMConfig:
    base = dict(
        provider="truefoundry",
        base_url=GATEWAY,
        model="acct/model",
        auth_method="oauth",
        oauth_provider="truefoundry",
        oauth_options=OAUTH_OPTIONS,
    )
    base.update(overrides)
    return LLMConfig(**base)


@pytest.fixture(autouse=True)
def _isolate_token_path(tmp_path, monkeypatch) -> Path:
    """Point the credential file at a temp dir so tests never touch $HOME."""
    path = tmp_path / "truefoundry.json"
    monkeypatch.setattr(
        "chunkhound.auth.resolve.token_store_path", lambda provider: path
    )
    return path


@pytest.fixture(autouse=True)
def _clean_llm_env(monkeypatch) -> None:
    import os

    for name in list(os.environ):
        if name.upper().startswith("CHUNKHOUND_LLM_"):
            monkeypatch.delenv(name, raising=False)


# --- config -> provider config ----------------------------------------------


def test_api_key_mode_still_passes_the_static_key() -> None:
    """Default behaviour is unchanged: the key string reaches the provider."""
    config = LLMConfig(provider="openai", api_key="sk-static")

    provider_config = config.build_provider_config(provider="openai", model="gpt-5")

    assert provider_config["api_key"] == "sk-static"


def test_oauth_mode_passes_an_async_callable() -> None:
    """OAuth mode hands the provider a per-request token callable."""
    config = _oauth_config()

    provider_config = config.build_provider_config(
        provider="truefoundry", model="acct/model"
    )

    api_key = provider_config["api_key"]
    assert callable(api_key)
    assert not isinstance(api_key, str)


def test_oauth_mode_rejects_a_non_compatible_provider() -> None:
    """OAuth applies to the whole section; a non-compatible role is refused."""
    config = _oauth_config()

    with pytest.raises(ConfigurationError):
        config.build_provider_config(provider="anthropic", model="claude")


# --- the OpenAI SDK sends the current token ---------------------------------


async def test_openai_sdk_sends_the_current_bearer_token_after_rotation() -> None:
    """The SDK calls the api_key callable per request, so rotation is picked up."""
    sent: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers.get("authorization"))
        body = {
            "id": "1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        return httpx.Response(200, json=body, request=request)

    holder = {"token": "token-1"}

    async def get_token() -> str:
        return holder["token"]

    client = AsyncOpenAI(
        api_key=get_token,
        base_url=GATEWAY,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    await client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "hi"}]
    )
    holder["token"] = "token-2"  # a refresh rotated the token
    await client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "again"}]
    )

    assert sent == ["Bearer token-1", "Bearer token-2"]


def test_openai_compatible_provider_accepts_a_callable_api_key() -> None:
    """Our wrapper forwards the callable to the SDK without rebuilding it."""

    async def get_token() -> str:
        return "token"

    provider = OpenAICompatibleProvider(
        api_key=get_token,
        model="acct/model",
        base_url=GATEWAY,
        provider_name="truefoundry",
    )

    assert provider.name == "truefoundry"


# --- truefoundry provider spec ----------------------------------------------


def test_llm_manager_builds_a_truefoundry_provider_from_config() -> None:
    """The registry spec wires truefoundry end to end through the manager."""
    config = _oauth_config()
    utility, synthesis = config.get_provider_configs()

    manager = LLMManager(utility, synthesis)

    provider = manager.get_synthesis_provider()
    assert provider.name == "truefoundry"
    assert callable(utility["api_key"]) and callable(synthesis["api_key"])


def test_truefoundry_requires_a_base_url() -> None:
    """The gateway URL is configuration, never a default."""
    config = LLMConfig(
        provider="truefoundry",
        model="acct/model",
        auth_method="oauth",
        oauth_provider="truefoundry",
        oauth_options=OAUTH_OPTIONS,
    )
    utility, synthesis = config.get_provider_configs()

    with pytest.raises(ValueError, match="base_url is required"):
        LLMManager(utility, synthesis)


# --- availability check uses the stored credential --------------------------


def test_availability_check_wants_a_stored_credential(
    _isolate_token_path: Path,
) -> None:
    """No login yet: the missing-config list points at the login command."""
    config = _oauth_config()

    missing = config.get_missing_config()

    assert any("chunkhound auth login truefoundry" in item for item in missing)
    assert not any("api_key" in item for item in missing)


def test_availability_check_passes_once_a_credential_exists(
    _isolate_token_path: Path,
) -> None:
    """A stored credential satisfies the check without any network call."""
    TokenStore(_isolate_token_path).save(
        {"access_token": "access", "refresh_token": "refresh"}
    )
    config = _oauth_config()

    missing = config.get_missing_config()

    assert not any("auth login" in item for item in missing)
    assert not any("api_key" in item for item in missing)


def test_api_key_mode_still_requires_the_key() -> None:
    """The static path keeps its existing availability behaviour."""
    config = LLMConfig(provider="openai", model="gpt-5")

    missing = config.get_missing_config()

    assert any("api_key" in item for item in missing)


def test_token_path_helper_is_reachable_from_the_public_package() -> None:
    """token_store_path is part of the auth package's public surface."""
    assert token_store_path("truefoundry").name == "truefoundry.json"


def test_provider_config_is_json_safe_in_api_key_mode() -> None:
    """The api_key mode config stays a plain serialisable dict (no callable)."""
    config = LLMConfig(provider="openai", api_key="sk-static")

    provider_config = config.build_provider_config(provider="openai", model="gpt-5")

    assert json.loads(json.dumps(provider_config))["api_key"] == "sk-static"


# --- R4.3: the availability check never touches the network -----------------


def test_availability_check_makes_no_network_call(
    _isolate_token_path: Path, monkeypatch
) -> None:
    """A stored credential satisfies the check with zero HTTP clients built."""
    TokenStore(_isolate_token_path).save({"access_token": "access"})

    def _boom(*args, **kwargs):
        raise AssertionError("the availability check must not build an HTTP client")

    monkeypatch.setattr(httpx, "AsyncClient", _boom)
    config = _oauth_config()

    missing = config.get_missing_config()

    assert missing == []


# --- R4.5: a request carries the token after a silent refresh ---------------


def _chat_completion_body() -> dict:
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


async def test_llm_request_carries_the_rotated_token(tmp_path) -> None:
    """A stale token is refreshed once, and the request sends the new one."""
    server = FakeTrueFoundry()
    store = TokenStore(tmp_path / "truefoundry.json")
    store.save(
        {
            "access_token": "stale-access",
            "refresh_token": "refresh-1",
            "expires_at": time.time() - 1,
        }
    )
    provider = TrueFoundryAuth(
        store,
        control_plane_url="https://ctrl.example",
        tenant="acme",
        client=server.client(),
    )

    sent: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers.get("authorization"))
        return httpx.Response(200, json=_chat_completion_body(), request=request)

    client = AsyncOpenAI(
        api_key=provider.get_token,
        base_url=GATEWAY,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    await client.chat.completions.create(
        model="m", messages=[{"role": "user", "content": "hi"}]
    )

    refreshed = store.load()
    assert refreshed is not None
    assert refreshed["refresh_token"] == "refresh-2"
    assert sent == [f"Bearer {refreshed['access_token']}"]
    refresh_calls = [
        call
        for call in server.token_requests()
        if call["grantType"] == "refresh_token"
    ]
    assert len(refresh_calls) == 1
