"""OpenAI-compatible provider-managed output-cap wire contracts."""

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from openai import AsyncOpenAI

from chunkhound.core.config.llm_config import LLMConfig
from chunkhound.interfaces.llm_provider import (
    PROVIDER_MANAGED_OUTPUT,
    OutputLimitCapability,
)
from chunkhound.llm_manager import LLMManager
from chunkhound.providers.llm.openai_compatible_provider import OpenAICompatibleProvider
from tests.fixtures.openai_compatible_server import (
    ChatCompletionScript,
    OpenAICompatibleTestServer,
)


@contextmanager
def _server(marker: str) -> Iterator[OpenAICompatibleTestServer]:
    script = ChatCompletionScript(name=marker, marker=marker, content="complete answer")
    with OpenAICompatibleTestServer([script]) as server:
        yield server
        server.assert_all_scripts_consumed()


def _manager_provider(
    name: str, *, base_url: str | None = None, model: str = "contract-test-model"
) -> OpenAICompatibleProvider:
    manager = object.__new__(LLMManager)
    config = {"model": model, "api_key": "sk-test"}
    if base_url is not None:
        config["base_url"] = base_url
    return manager._create_openai_compatible_provider(name, config)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "cap_field", "omission"),
    [
        ("deepseek", "max_tokens", OutputLimitCapability.SUPPORTED),
        ("grok", "max_completion_tokens", OutputLimitCapability.SUPPORTED),
        ("openrouter", "max_tokens", OutputLimitCapability.SUPPORTED),
        ("orcarouter", "max_tokens", OutputLimitCapability.SUPPORTED),
        ("vercel", "max_tokens", OutputLimitCapability.SUPPORTED),
        ("requesty", "max_tokens", OutputLimitCapability.SUPPORTED),
        ("api-route", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("obscurify-ai", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("atlascloud", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("runcrate", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("cheapaimodel", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("uberllm", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("aigrow", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("teamorouter", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("llmtr", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("morse", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("infer", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("airub", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("kunavo", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("bf16", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("worldrouter", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("atlara", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("hopscotch", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("sidehop", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("flatkey", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("gmicloud", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("xindu", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("fluence", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("haryai", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("voight", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("nodecode", "max_tokens", OutputLimitCapability.UNKNOWN),
        ("aiapi-network", "max_tokens", OutputLimitCapability.UNKNOWN),
    ],
)
async def test_canonical_builtin_provider_managed_request_respects_cap_policy(
    name: str,
    cap_field: str,
    omission: OutputLimitCapability,
) -> None:
    marker = f"canonical-{name}-omit"
    with _server(marker) as server:
        provider = _manager_provider(name)
        assert provider.output_limit_metadata.omission is omission

        await provider._client.close()
        provider._client = AsyncOpenAI(
            api_key="sk-test",
            base_url=server.base_url,
            max_retries=0,
        )
        provider.configure_synthesis_output_limit_policy(
            output_limits_enabled=False,
            fallback_tokens=64_000,
        )
        try:
            await provider.complete(
                marker,
                max_completion_tokens=PROVIDER_MANAGED_OUTPUT,
            )
        finally:
            await provider._client.close()

        body = server.requests[0]["json"]
        if omission is OutputLimitCapability.SUPPORTED:
            assert "max_tokens" not in body
            assert "max_completion_tokens" not in body
        else:
            assert body[cap_field] == 64_000
            assert "max_completion_tokens" not in body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "cap_field", "other_field"),
    [
        ("openai/gpt-5.5", "max_completion_tokens", "max_tokens"),
        ("deepseek-ai/DeepSeek-V4.1-Flash", "max_tokens", "max_completion_tokens"),
    ],
)
async def test_gmicloud_cap_field_follows_model_family(
    model: str, cap_field: str, other_field: str
) -> None:
    marker = f"gmicloud-{cap_field}"
    with _server(marker) as server:
        provider = _manager_provider("gmicloud", model=model, base_url=server.base_url)
        await provider.complete(marker, max_completion_tokens=321)
        await provider._client.close()

        body = server.requests[0]["json"]
        assert body[cap_field] == 321
        assert other_field not in body


@pytest.mark.asyncio
async def test_gmicloud_cap_field_is_chosen_for_each_role_model() -> None:
    roles = {
        "utility": ("openai/gpt-5.5", "max_completion_tokens"),
        "synthesis": ("deepseek-ai/DeepSeek-V4.1-Flash", "max_tokens"),
        "map_hyde": ("openai/gpt-5.6-sol", "max_completion_tokens"),
    }
    scripts = [
        ChatCompletionScript(name=role, marker=f"role-{role}", content="done")
        for role in roles
    ]
    with OpenAICompatibleTestServer(scripts) as server:
        config = LLMConfig(
            provider="gmicloud",
            api_key="sk-test",
            base_url=server.base_url,
            utility_model=roles["utility"][0],
            synthesis_model=roles["synthesis"][0],
            map_hyde_model=roles["map_hyde"][0],
        )
        manager = LLMManager(*config.get_provider_configs())
        providers = {
            "utility": manager.get_utility_provider(),
            "synthesis": manager.get_synthesis_provider(),
            "map_hyde": manager.create_provider_for_config(
                config.get_provider_config_for_role("map_hyde")
            ),
        }
        for role, provider in providers.items():
            await provider.complete(f"role-{role}", max_completion_tokens=321)
        server.assert_all_scripts_consumed()

    sent = {
        body["model"]: {
            key: body[key]
            for key in ("max_tokens", "max_completion_tokens")
            if key in body
        }
        for body in (request["json"] for request in server.requests)
    }
    assert sent == {model: {field: 321} for model, field in roles.values()}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "cap_field"),
    [
        ("deepseek", "max_tokens"),
        ("grok", "max_completion_tokens"),
        ("openrouter", "max_tokens"),
        ("orcarouter", "max_tokens"),
        ("requesty", "max_tokens"),
        ("vercel", "max_tokens"),
        ("api-route", "max_tokens"),
        ("opper", "max_tokens"),
        ("obscurify-ai", "max_tokens"),
        ("atlascloud", "max_tokens"),
        ("runcrate", "max_tokens"),
        ("cheapaimodel", "max_tokens"),
        ("uberllm", "max_tokens"),
        ("aigrow", "max_tokens"),
        ("teamorouter", "max_tokens"),
        ("llmtr", "max_tokens"),
        ("morse", "max_tokens"),
        ("infer", "max_tokens"),
        ("airub", "max_tokens"),
        ("kunavo", "max_tokens"),
        ("bf16", "max_tokens"),
        ("worldrouter", "max_tokens"),
        ("atlara", "max_tokens"),
        ("hopscotch", "max_tokens"),
        ("sidehop", "max_tokens"),
        ("flatkey", "max_tokens"),
        ("gmicloud", "max_tokens"),
        ("xindu", "max_tokens"),
        ("fluence", "max_tokens"),
        ("haryai", "max_tokens"),
        ("voight", "max_tokens"),
        ("nodecode", "max_tokens"),
        ("aiapi-network", "max_tokens"),
    ],
)
async def test_custom_builtin_endpoint_uses_fallback_cap(
    name: str,
    cap_field: str,
) -> None:
    marker = f"custom-{name}-fallback"
    with _server(marker) as server:
        provider = _manager_provider(name, base_url=server.base_url)
        assert provider.output_limit_metadata.omission is OutputLimitCapability.UNKNOWN
        provider.configure_synthesis_output_limit_policy(
            output_limits_enabled=False,
            fallback_tokens=64_003,
        )
        try:
            await provider.complete(
                marker,
                max_completion_tokens=PROVIDER_MANAGED_OUTPUT,
            )
        finally:
            await provider._client.close()

        body = server.requests[0]["json"]
        assert body[cap_field] == 64_003


@pytest.mark.asyncio
async def test_generic_compatible_endpoint_uses_fallback_cap() -> None:
    marker = "generic-compatible-fallback"
    with _server(marker) as server:
        provider = OpenAICompatibleProvider(
            api_key="sk-test",
            model="contract-test-model",
            base_url=server.base_url,
            max_retries=0,
        )
        assert provider.output_limit_metadata.omission is OutputLimitCapability.UNKNOWN
        provider.configure_synthesis_output_limit_policy(
            output_limits_enabled=False,
            fallback_tokens=64_007,
        )
        try:
            await provider.complete(
                marker,
                max_completion_tokens=PROVIDER_MANAGED_OUTPUT,
            )
        finally:
            await provider._client.close()

        body = server.requests[0]["json"]
        assert body["max_completion_tokens"] == 64_007
