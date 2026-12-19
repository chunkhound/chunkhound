"""Contract tests for the OpenAI-family provider pipeline.

Registry-backed providers (for example deepseek and grok) are created as
``OpenAICompatibleProvider`` instances. The built-in ``openai`` route is the
explicit exception: ``LLMManager`` must dispatch it to ``OpenAILLMProvider`` so
OpenAI-only behavior stays covered.

This file tests two things:
1.  The **factory contract**: config → provider routing → correctly configured
    provider instance.
2.  The **behavioral contract** shared by ``OpenAICompatibleProvider`` paths.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from openai import AsyncOpenAI

from chunkhound.core.config.llm_config import LLMConfig
from chunkhound.interfaces.llm_provider import (
    PROVIDER_MANAGED_OUTPUT,
    OutputLimitCapability,
)
from chunkhound.llm_manager import LLMManager
from chunkhound.providers.llm.openai_compatible_provider import OpenAICompatibleProvider
from chunkhound.providers.llm.openai_llm_provider import OpenAILLMProvider
from tests.fixtures.openai_compatible_server import (
    ChatCompletionScript,
    OpenAICompatibleTestServer,
)

# =============================================================================
# Spec data — kept in sync with production routing.
# Each entry is a subset of the config dict that would come from LLMConfig.
# =============================================================================

SPECS = [
    pytest.param(
        {
            "provider": "deepseek",
            "model": "deepseek-v4-flash",
            "expected_name": "deepseek",
            "expected_base_url": "https://api.deepseek.com",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'deepseek'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="deepseek",
    ),
    pytest.param(
        {
            "provider": "grok",
            "model": "grok-4-1-fast-reasoning",
            "expected_name": "grok",
            "expected_base_url": "https://api.x.ai/v1",
            "expected_sso": True,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'grok'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="grok",
    ),
    pytest.param(
        {
            "provider": "openrouter",
            "model": "google/gemini-2.0-flash-001",
            "expected_name": "openrouter",
            "expected_base_url": "https://openrouter.ai/api/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'openrouter'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="openrouter",
    ),
    pytest.param(
        {
            "provider": "orcarouter",
            "model": "anthropic/claude-sonnet-5",
            "expected_name": "orcarouter",
            "expected_base_url": "https://api.orcarouter.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'orcarouter'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="orcarouter",
    ),
    pytest.param(
        {
            "provider": "vercel",
            "model": "deepseek/deepseek-v4.1-flash",
            "expected_name": "vercel",
            "expected_base_url": "https://ai-gateway.vercel.sh/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'vercel'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="vercel",
    ),
    pytest.param(
        {
            "provider": "requesty",
            "model": "openai/gpt-4o-mini",
            "expected_name": "requesty",
            "expected_base_url": "https://router.requesty.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'requesty'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="requesty",
    ),
    pytest.param(
        {
            "provider": "api-route",
            "model": "gpt-6.1-sol",
            "expected_name": "api-route",
            "expected_base_url": "https://global.api-route.com/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'api-route'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="api-route",
    ),
    pytest.param(
        {
            "provider": "opper",
            "model": "gpt-5.4-mini",
            "expected_name": "opper",
            "expected_base_url": "https://api.opper.ai/v3/compat",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'opper'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="opper",
    ),
    pytest.param(
        {
            "provider": "obscurify-ai",
            "model": "deepseek/deepseek-v4-flash",
            "expected_name": "obscurify-ai",
            "expected_base_url": "https://obscurify.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'obscurify-ai'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="obscurify-ai",
    ),
    pytest.param(
        {
            "provider": "atlascloud",
            "model": "deepseek-ai/deepseek-v4-flash",
            "expected_name": "atlascloud",
            "expected_base_url": "https://api.atlascloud.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'atlascloud'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="atlascloud",
    ),
    pytest.param(
        {
            "provider": "runcrate",
            "model": "deepseek-ai/DeepSeek-V4.1-Flash",
            "expected_name": "runcrate",
            "expected_base_url": "https://api.runcrate.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'runcrate'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="runcrate",
    ),
    pytest.param(
        {
            "provider": "cheapaimodel",
            "model": "deepseek-v4-1-flash",
            "expected_name": "cheapaimodel",
            "expected_base_url": "https://api.cheapaimodel.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'cheapaimodel'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="cheapaimodel",
    ),
    pytest.param(
        {
            "provider": "uberllm",
            "model": "deepseek/deepseek-v4.1-flash",
            "expected_name": "uberllm",
            "expected_base_url": "https://api.uberllm.dev/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'uberllm'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="uberllm",
    ),
    pytest.param(
        {
            "provider": "aigrow",
            "model": "claude-haiku-5.5",
            "expected_name": "aigrow",
            "expected_base_url": "https://aigrow.gg/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'aigrow'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="aigrow",
    ),
    pytest.param(
        {
            "provider": "teamorouter",
            "model": "deepseek-v4-flash",
            "expected_name": "teamorouter",
            "expected_base_url": "https://api.teamorouter.com/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'teamorouter'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="teamorouter",
    ),
    pytest.param(
        {
            "provider": "llmtr",
            "model": "qwen/qwen3.8-flash",
            "expected_name": "llmtr",
            "expected_base_url": "https://llmtr.com/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'llmtr'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="llmtr",
    ),
    pytest.param(
        {
            "provider": "morse",
            "model": "deepseek/deepseek-v4.1-flash",
            "expected_name": "morse",
            "expected_base_url": "https://inference.trymorse.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'morse'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="morse",
    ),
    pytest.param(
        {
            "provider": "infer",
            "model": "infer/gpt-6.2-sol:low-cost",
            "expected_name": "infer",
            "expected_base_url": "https://infer.flow7.org/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'infer'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="infer",
    ),
    pytest.param(
        {
            "provider": "airub",
            "model": "claude-sonnet-5-5",
            "expected_name": "airub",
            "expected_base_url": "https://api.airub.ru/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'airub'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="airub",
    ),
    pytest.param(
        {
            "provider": "kunavo",
            "model": "claude-haiku-4-5",
            "expected_name": "kunavo",
            "expected_base_url": "https://api.kunavo.com/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'kunavo'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="kunavo",
    ),
    pytest.param(
        {
            "provider": "bf16",
            "model": "deepseek/deepseek-v4.1-flash-uncensored",
            "expected_name": "bf16",
            "expected_base_url": "https://api.bf16.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'bf16'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="bf16",
    ),
    pytest.param(
        {
            "provider": "worldrouter",
            "model": "claude-sonnet-4-6:value-lite",
            "expected_name": "worldrouter",
            "expected_base_url": "https://inference-api.worldrouter.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'worldrouter'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="worldrouter",
    ),
    pytest.param(
        {
            "provider": "atlara",
            "model": "DeepSeek-V4.1-Flash",
            "expected_name": "atlara",
            "expected_base_url": "https://api.atlara.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'atlara'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="atlara",
    ),
    pytest.param(
        {
            "provider": "hopscotch",
            "model": "google-aistudio/gemini-4-neon",
            "expected_name": "hopscotch",
            "expected_base_url": "https://api.hopscotchlabs.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'hopscotch'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="hopscotch",
    ),
    pytest.param(
        {
            "provider": "xindu",
            "model": "gpt-6.1-sol",
            "expected_name": "xindu",
            "expected_base_url": "https://xindu.xyz/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'xindu'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="xindu",
    ),
    pytest.param(
        {
            "provider": "openai",
            "model": "gpt-4o",
            "expected_name": "openai",
            "expected_base_url": None,
            "expected_sso": True,
            "expected_class": OpenAILLMProvider,
            "expected_missing_model_error": (
                "Custom OpenAI-compatible LLM endpoints require an explicit model. "
                "Set `llm.model` (or the per-role model override) when using "
                "`llm.base_url`."
            ),
        },
        id="openai",
    ),
]


@pytest.fixture
def mock_openai():
    """Prevent real HTTP calls by patching AsyncOpenAI at the boundary.

    The mock client's ``base_url`` is set to a real string matching the kwargs
    passed to ``AsyncOpenAI()``.  All clients created by the factory share a
    single ``chat.completions.create`` mock so tests can set return values
    globally.
    """
    shared_complete = AsyncMock()

    def _factory(**kwargs):
        client = AsyncMock()
        client.base_url = kwargs.get("base_url", "https://api.openai.com/v1/")
        client.chat.completions.create = shared_complete
        return client

    with patch(
        "chunkhound.providers.llm.openai_compatible_provider.AsyncOpenAI",
        side_effect=_factory,
    ):
        yield shared_complete


# =============================================================================
# Factory contract  —  does LLMManager._create_provider produce a correctly
# configured OpenAICompatibleProvider for each spec?
# =============================================================================


class TestFactoryPipeline:
    """Config dict → registry lookup → provider instance with correct fields."""

    @pytest.mark.parametrize("spec", SPECS)
    def test_creates_expected_provider_class(self, spec, mock_openai):
        """Factory routing returns the expected concrete provider class."""
        manager = _bare_manager()
        provider = manager._create_provider(spec)

        assert isinstance(provider, spec["expected_class"])
        assert provider.name == spec["expected_name"]
        assert provider.model == spec["model"]

    @pytest.mark.parametrize("spec", SPECS)
    def test_default_base_url(self, spec, mock_openai):
        """Provider gets the spec's default base_url when none is in the config."""
        manager = _bare_manager()
        provider = manager._create_provider(spec)

        expected = spec["expected_base_url"]
        if expected is not None:
            assert str(provider.base_url).rstrip("/") == expected.rstrip("/")

    @pytest.mark.parametrize("spec", SPECS)
    def test_explicit_base_url_overrides_spec(self, spec, mock_openai):
        """Config-level base_url takes precedence over the spec default."""
        cfg = {**spec, "base_url": "http://localhost:11434/v1"}
        manager = _bare_manager()
        provider = manager._create_provider(cfg)

        assert str(provider.base_url).rstrip("/") == "http://localhost:11434/v1"

    @pytest.mark.parametrize("spec", SPECS)
    def test_explicit_model_overrides_spec(self, spec, mock_openai):
        """Config-level model takes precedence over the spec default."""
        cfg = {**spec, "model": "my-custom-model"}
        manager = _bare_manager()
        provider = manager._create_provider(cfg)

        assert provider.model == "my-custom-model"

    @pytest.mark.parametrize("spec", SPECS)
    def test_structured_outputs_flag(self, spec, mock_openai):
        """supports_structured_outputs matches the spec unless config overrides."""
        manager = _bare_manager()
        provider = manager._create_provider(spec)

        assert provider._supports_structured_outputs == spec["expected_sso"]

    @pytest.mark.parametrize("spec", SPECS)
    def test_can_override_structured_outputs_flag(self, spec, mock_openai):
        """Explicit supports_structured_outputs in config beats spec default."""
        inverted = not spec["expected_sso"]
        cfg = {**spec, "supports_structured_outputs": inverted}
        manager = _bare_manager()
        provider = manager._create_provider(cfg)

        assert provider._supports_structured_outputs == inverted

    @pytest.mark.parametrize("spec", SPECS)
    def test_ssl_verify_forwarded_without_crash(self, spec, mock_openai):
        """ssl_verify=True must not cause TypeError. (THE BUG)"""
        cfg = {**spec, "ssl_verify": True, "base_url": "http://localhost:11434/v1"}
        manager = _bare_manager()
        manager._create_provider(cfg)

    @pytest.mark.parametrize("spec", SPECS)
    def test_custom_endpoint_requires_explicit_model(self, spec, mock_openai):
        """Custom base_url without explicit model → clear ValueError."""
        cfg = {"provider": spec["provider"], "base_url": "http://localhost:11434/v1"}
        with pytest.raises(ValueError) as exc:
            manager = _bare_manager()
            manager._create_provider(cfg)
        assert str(exc.value) == spec["expected_missing_model_error"]

    @pytest.mark.parametrize("spec", SPECS)
    def test_timeout_default_applied(self, spec, mock_openai):
        """Default timeout is used when not in config."""
        from chunkhound.core.config.llm_config import DEFAULT_LLM_TIMEOUT

        manager = _bare_manager()
        provider = manager._create_provider(spec)

        assert provider.timeout == DEFAULT_LLM_TIMEOUT

    @pytest.mark.parametrize("spec", SPECS)
    def test_explicit_timeout_used(self, spec, mock_openai):
        """Config-level timeout overrides the default."""
        cfg = {**spec, "timeout": 300}
        manager = _bare_manager()
        provider = manager._create_provider(cfg)

        assert provider.timeout == 300

    @pytest.mark.parametrize("spec", SPECS)
    def test_synthesis_concurrency_matches_spec(self, spec, mock_openai):
        """Synthesis concurrency matches the spec value."""
        manager = _bare_manager()
        provider = manager._create_provider(spec)
        expected = {
            "deepseek": 10,
            "grok": 5,
            "openrouter": 10,
            "orcarouter": 10,
            "vercel": 10,
            "requesty": 10,
            "api-route": 10,
            "opper": 10,
            "obscurify-ai": 10,
            "atlascloud": 10,
            "runcrate": 10,
            "cheapaimodel": 10,
            "uberllm": 10,
            "aigrow": 5,
            "teamorouter": 5,
            "llmtr": 5,
            "morse": 5,
            "infer": 5,
            "airub": 5,
            "kunavo": 3,
            "bf16": 3,
            "worldrouter": 5,
            "atlara": 5,
            "hopscotch": 5,
            "xindu": 3,
            "openai": 3,
        }[spec["provider"]]
        assert provider.get_synthesis_concurrency() == expected


# =============================================================================
# Behavioral contract  —  core provider behavior exercised once (not per spec),
# since all OpenAI-compatible providers share the same class.
# =============================================================================


class TestCompletionContract:
    """Core completion behavior shared by every OpenAI-compatible provider."""

    def _make_resp(self, content="ok", finish="stop", p=10, c=5):
        """Build a fake ChatCompletion response.

        Returns a minimal object with the attributes ``complete()`` reads.
        Not an AsyncMock — avoids auto-generated child mocks for ``content``.
        """
        from types import SimpleNamespace

        choice = SimpleNamespace(
            message=SimpleNamespace(content=content),
            finish_reason=finish,
        )
        usage = SimpleNamespace(
            prompt_tokens=p,
            completion_tokens=c,
            total_tokens=p + c,
        )
        return SimpleNamespace(choices=[choice], usage=usage)

    @pytest.mark.asyncio
    async def test_complete_returns_llmresponse(self, mock_openai):
        """Core contract: the public complete() returns an LLMResponse."""
        from chunkhound.interfaces.llm_provider import LLMResponse

        mock_openai.return_value = self._make_resp("hello")

        provider = _provider(provider_name="deepseek", model="deepseek-v4-flash")
        response = await provider.complete("Say hello")

        assert isinstance(response, LLMResponse)
        assert response.content == "hello"
        assert response.tokens_used == 15
        assert response.model == "deepseek-v4-flash"

    @pytest.mark.asyncio
    async def test_complete_sends_model_in_api_call(self, mock_openai):
        """The configured model is forwarded to the API."""
        mock_openai.return_value = self._make_resp()

        provider = _provider(provider_name="grok", model="grok-beta")
        await provider.complete("hi")

        kwargs = mock_openai.call_args[1]
        assert kwargs["model"] == "grok-beta"

    @pytest.mark.asyncio
    async def test_api_error_propagates(self, mock_openai):
        """API exceptions are wrapped in RuntimeError, never swallowed."""
        mock_openai.side_effect = Exception("API error")

        provider = _provider()
        with pytest.raises(RuntimeError, match="LLM completion failed"):
            await provider.complete("fail")

    @pytest.mark.asyncio
    async def test_truncation_error_before_empty_check(self, mock_openai):
        """finish_reason='length' → token-limit error, not generic empty error."""
        mock_openai.return_value = self._make_resp(
            content="  ", finish="length", p=500, c=0
        )

        provider = _provider()
        with pytest.raises(RuntimeError, match="token limit exceeded"):
            await provider.complete("hi")

    @pytest.mark.asyncio
    async def test_max_tokens_param_used_for_deepseek_style_providers(
        self, mock_openai
    ):
        """Providers with max_tokens_param_name='max_tokens' use that in the API."""
        mock_openai.return_value = self._make_resp()

        provider = _provider(max_tokens_param_name="max_tokens")
        await provider.complete("hi", max_completion_tokens=200)

        kwargs = mock_openai.call_args[1]
        assert "max_tokens" in kwargs
        assert kwargs["max_tokens"] == 200
        assert "max_completion_tokens" not in kwargs

    @pytest.mark.asyncio
    async def test_default_max_completion_tokens_param(self, mock_openai):
        """Default max_tokens_param_name='max_completion_tokens' is used in API call."""
        mock_openai.return_value = self._make_resp()

        # No max_tokens_param_name override → default "max_completion_tokens"
        provider = _provider(provider_name="grok")
        await provider.complete("hi", max_completion_tokens=200)

        kwargs = mock_openai.call_args[1]
        assert kwargs["max_completion_tokens"] == 200
        assert "max_tokens" not in kwargs

    @pytest.mark.asyncio
    async def test_reasoning_effort_forwarded_when_set(self, mock_openai):
        """reasoning_effort is included in API call when configured."""
        mock_openai.return_value = self._make_resp()

        provider = _provider(reasoning_effort="high")
        await provider.complete("hi")

        kwargs = mock_openai.call_args[1]
        assert kwargs["reasoning_effort"] == "high"

    @pytest.mark.asyncio
    async def test_reasoning_effort_omitted_when_unset(self, mock_openai):
        """reasoning_effort is absent from API call when not configured."""
        mock_openai.return_value = self._make_resp()

        provider = _provider()  # no reasoning_effort
        await provider.complete("hi")

        kwargs = mock_openai.call_args[1]
        assert "reasoning_effort" not in kwargs

    @pytest.mark.asyncio
    async def test_timeout_parameter_forwarded(self, mock_openai):
        """Per-call timeout is sent to the API."""
        mock_openai.return_value = self._make_resp()

        provider = _provider()
        await provider.complete("hi", timeout=30)

        kwargs = mock_openai.call_args[1]
        assert kwargs["timeout"] == 30

    def test_usage_stats_tracking(self, mock_openai):
        """get_usage_stats() tracks requests and token counts."""
        provider = _provider(model="test-model")
        stats = provider.get_usage_stats()
        assert stats["requests_made"] == 0
        assert stats["total_tokens"] == 0
        assert stats["prompt_tokens"] == 0
        assert stats["completion_tokens"] == 0

    @pytest.mark.asyncio
    async def test_provider_managed_uses_conservative_numeric_fallback(
        self, mock_openai
    ):
        """Unknown compatible APIs receive a numeric fallback, never an enum/None."""
        mock_openai.return_value = self._make_resp()
        provider = _provider()
        provider.configure_synthesis_output_limit_policy(
            output_limits_enabled=False,
            fallback_tokens=73_001,
        )

        await provider.complete("hi", max_completion_tokens=PROVIDER_MANAGED_OUTPUT)

        assert provider.output_limit_metadata.omission is OutputLimitCapability.UNKNOWN
        assert mock_openai.call_args.kwargs["max_completion_tokens"] == 73_001


# =============================================================================
# Real wire contract — loopback HTTP validates the OpenAI SDK serialization and
# response parsing path without external credentials or paid API calls.
# =============================================================================


class TestChatCompletionsWireContract:
    """Characterize finish-reason and usage behavior over the real SDK wire."""

    @pytest.mark.asyncio
    async def test_stop_returns_content_and_records_request(self):
        marker = "wire-stop-unique-marker"
        script = ChatCompletionScript(
            name="stop",
            marker=marker,
            stage="provider-completion",
            content="complete answer",
            finish_reason="stop",
            prompt_tokens=13,
            completion_tokens=5,
        )
        with OpenAICompatibleTestServer([script]) as server:
            async with _wire_provider(server) as provider:
                response = await provider.complete(marker, max_completion_tokens=211)

                assert response.content == "complete answer"
                assert response.finish_reason == "stop"
                assert response.tokens_used == 18
                assert len(server.requests) == 1
                request = server.requests[0]
                assert request["matched_script"] == "stop"
                assert request["stage"] == "provider-completion"
                assert request["model"] == "loopback-test-model"
                assert request["max_completion_tokens"] == 211
                assert request["max_tokens"] is None
                assert marker in request["flattened_messages"]
                assert len(request["prompt_hash"]) == 64
                assert request["finish_reason"] == "stop"
                assert request["usage"]["completion_tokens"] == 5
                server.assert_all_scripts_consumed()

    @pytest.mark.asyncio
    async def test_length_with_partial_content_raises_truncation(self):
        marker = "wire-length-partial-unique-marker"
        script = ChatCompletionScript(
            name="length-partial",
            marker=marker,
            content="partial but unusable answer",
            finish_reason="length",
            prompt_tokens=17,
            completion_tokens=23,
        )
        with OpenAICompatibleTestServer([script]) as server:
            async with _wire_provider(server) as provider:
                with pytest.raises(
                    RuntimeError, match="token limit exceeded"
                ) as exc_info:
                    await provider.complete(marker, max_completion_tokens=89)

                assert "prompt=17" in str(exc_info.value)
                assert "completion=23" in str(exc_info.value)
                assert server.requests[0]["finish_reason"] == "length"
                server.assert_all_scripts_consumed()

    @pytest.mark.asyncio
    async def test_length_with_empty_content_still_raises_truncation(self):
        marker = "wire-length-empty-unique-marker"
        script = ChatCompletionScript(
            name="length-empty",
            marker=marker,
            content="",
            finish_reason="length",
            prompt_tokens=19,
            completion_tokens=0,
        )
        with OpenAICompatibleTestServer([script]) as server:
            async with _wire_provider(server) as provider:
                with pytest.raises(
                    RuntimeError, match="token limit exceeded"
                ) as exc_info:
                    await provider.complete(marker, max_completion_tokens=97)

                assert "empty response" not in str(exc_info.value)
                assert server.requests[0]["usage"]["completion_tokens"] == 0
                server.assert_all_scripts_consumed()

    @pytest.mark.asyncio
    async def test_usage_completion_tokens_are_not_requested_allowance(self):
        marker = "wire-usage-vs-allowance-unique-marker"
        requested_allowance = 503
        reported_completion_tokens = 7
        script = ChatCompletionScript(
            name="usage-differs",
            marker=marker,
            content="short answer",
            prompt_tokens=29,
            completion_tokens=reported_completion_tokens,
        )
        with OpenAICompatibleTestServer([script]) as server:
            async with _wire_provider(
                server, max_tokens_param_name="max_tokens"
            ) as provider:
                response = await provider.complete(
                    marker,
                    max_completion_tokens=requested_allowance,
                )

                request = server.requests[0]
                assert request["max_tokens"] == requested_allowance
                assert request["max_completion_tokens"] is None
                assert (
                    request["usage"]["completion_tokens"] == reported_completion_tokens
                )
                assert response.tokens_used == 29 + reported_completion_tokens
                assert (
                    provider.get_usage_stats()["completion_tokens"]
                    == reported_completion_tokens
                )
                server.assert_all_scripts_consumed()


# =============================================================================
# Structured-output contract  —  behavioral difference between providers with
# supports_structured_outputs=True vs False (parametrized over both paths).
# =============================================================================


class TestStructuredOutputContract:
    """Two code paths depending on the supports_structured_outputs flag."""

    SCHEMA = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }

    def _make_resp(self, content='{"answer": "42"}'):
        r = AsyncMock()
        r.choices = [AsyncMock(message=AsyncMock(content=content))]
        r.choices[0].finish_reason = "stop"
        r.usage = AsyncMock(total_tokens=10)
        return r

    @pytest.mark.asyncio
    async def test_native_json_schema_path(self, mock_openai):
        """sso=True → native json_schema response_format."""
        mock_openai.return_value = self._make_resp()

        provider = _provider(supports_structured_outputs=True)
        result = await provider.complete_structured("?", json_schema=self.SCHEMA)

        assert result == {"answer": "42"}
        call = mock_openai.call_args[1]
        assert call["response_format"]["type"] == "json_schema"

    @pytest.mark.asyncio
    async def test_prompt_based_fallback_path(self, mock_openai):
        """sso=False → json_object format + schema injected into system prompt."""
        mock_openai.return_value = self._make_resp()

        provider = _provider(supports_structured_outputs=False)
        result = await provider.complete_structured("?", json_schema=self.SCHEMA)

        assert result == {"answer": "42"}
        call = mock_openai.call_args[1]
        assert call["response_format"] == {"type": "json_object"}
        assert '"answer"' in call["messages"][0]["content"]

    @pytest.mark.asyncio
    async def test_fallback_preserves_existing_system_prompt(self, mock_openai):
        """Existing system prompt is preserved, schema is appended."""
        mock_openai.return_value = self._make_resp()

        provider = _provider(supports_structured_outputs=False)
        await provider.complete_structured(
            "?",
            json_schema=self.SCHEMA,
            system="You are helpful.",
        )

        call = mock_openai.call_args[1]
        content = call["messages"][0]["content"]
        assert "You are helpful." in content
        assert '"answer"' in content

    @pytest.mark.asyncio
    async def test_provider_managed_structured_keeps_schema_and_numeric_fallback(
        self, mock_openai
    ):
        """Fallback resolution must not disturb the structured-output payload."""
        mock_openai.return_value = self._make_resp()
        provider = _provider(supports_structured_outputs=True)
        provider.configure_synthesis_output_limit_policy(
            output_limits_enabled=False,
            fallback_tokens=73_002,
        )

        await provider.complete_structured(
            "?",
            json_schema=self.SCHEMA,
            max_completion_tokens=PROVIDER_MANAGED_OUTPUT,
        )

        call = mock_openai.call_args.kwargs
        assert call["max_completion_tokens"] == 73_002
        assert call["response_format"]["json_schema"]["schema"] == self.SCHEMA

    @pytest.mark.asyncio
    async def test_native_json_schema_with_reasoning_effort(self, mock_openai):
        """sso=True includes both response_format and reasoning_effort."""
        mock_openai.return_value = self._make_resp()

        provider = _provider(
            supports_structured_outputs=True,
            reasoning_effort="medium",
        )
        await provider.complete_structured("?", json_schema=self.SCHEMA)

        call = mock_openai.call_args[1]
        assert call["response_format"]["type"] == "json_schema"
        assert call["reasoning_effort"] == "medium"


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True], ids=["text", "structured"])
async def test_vercel_default_synthesis_wire_contract(
    structured, monkeypatch, tmp_path
):
    marker = "vercel-default-synthesis"
    script = ChatCompletionScript(
        name=marker, marker=marker, content='{"answer": "42"}'
    )
    with OpenAICompatibleTestServer([script]) as server:
        async with _vercel_synthesis_provider(
            server, monkeypatch, tmp_path
        ) as provider:
            await _complete_vercel(provider, marker, structured)
        _assert_vercel_wire_contract(server, structured)


async def _complete_vercel(provider, marker, structured):
    if structured:
        result = await provider.complete_structured(
            marker,
            json_schema=TestStructuredOutputContract.SCHEMA,
            max_completion_tokens=PROVIDER_MANAGED_OUTPUT,
        )
        assert result == {"answer": "42"}
    else:
        response = await provider.complete(
            marker, max_completion_tokens=PROVIDER_MANAGED_OUTPUT
        )
        assert response.content == '{"answer": "42"}'


def _vercel_synthesis_config() -> LLMConfig:
    return LLMConfig(
        provider="vercel",
        model="deepseek/deepseek-v4.1-flash",
        api_key="sk-local-fixture-not-a-real-credential",
        max_retries=0,
    )


def _assert_vercel_wire_contract(server, structured):
    server.assert_all_scripts_consumed()
    assert len(server.requests) == 1
    body = server.requests[0]["json"]
    assert body["model"] == "deepseek/deepseek-v4.1-flash"
    # Vercel omission matches OpenRouter: no client cap reaches the gateway,
    # so no per-model cap needs tuning.
    assert "max_tokens" not in body
    assert "max_completion_tokens" not in body
    if structured:
        assert body["response_format"] == {"type": "json_object"}
        assert body["reasoning"] == {"enabled": False}
        system = body["messages"][0]
        assert system["role"] == "system"
        assert '"answer"' in system["content"]
        assert '"required"' in system["content"]
    else:
        assert "reasoning" not in body


@asynccontextmanager
async def _vercel_synthesis_provider(server, monkeypatch, tmp_path):
    # The structured branch negotiates and caches a capability; keep it off the
    # user's cache so runs stay deterministic and side-effect free.
    monkeypatch.setenv("CHUNKHOUND_LLM_CAPABILITY_CACHE", str(tmp_path / "caps.json"))
    config = _vercel_synthesis_config()
    manager = LLMManager(*config.get_provider_configs())
    provider = manager.get_synthesis_provider()
    try:
        assert str(provider.base_url).rstrip("/") == "https://ai-gateway.vercel.sh/v1"
        server.assert_loopback_url(server.base_url)
        # Redirect only SDK transport: custom config endpoints change cap policy.
        provider._client.base_url = server.base_url
        yield provider
    finally:
        await provider._client.close()
        await manager.get_utility_provider()._client.close()


# =============================================================================
# Transport security, structured fallback resilience, and error sanitization
# =============================================================================


@asynccontextmanager
async def _transport_provider(
    handler: Callable[[httpx.Request], httpx.Response],
    **overrides: Any,
) -> AsyncIterator[OpenAICompatibleProvider]:
    """Exercise the real AsyncOpenAI + httpx.AsyncClient pipeline in-process."""
    provider = _provider(
        api_key="sk-secret-credential-do-not-leak",
        model="transport-test-model",
        base_url="https://gateway.example/v1",
        max_retries=0,
        **overrides,
    )
    assert provider._http_client is not None
    assert provider._http_client.follow_redirects is False

    # Swap only the underlying network transport while preserving the
    # provider's follow_redirects=False setting and SDK deserialization.
    await provider._http_client.aclose()
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(timeout=provider.timeout),
        follow_redirects=provider._http_client.follow_redirects,
        transport=httpx.MockTransport(handler),
    )
    provider._http_client = http_client
    provider._client = AsyncOpenAI(
        api_key="sk-secret-credential-do-not-leak",
        base_url="https://gateway.example/v1",
        max_retries=0,
        http_client=http_client,
    )
    try:
        yield provider
    finally:
        await provider.close()


class TestTransportSecurityAndResilienceContract:
    """Verify redirect refusal, structured JSON recovery, and error hygiene."""

    SCHEMA = TestStructuredOutputContract.SCHEMA

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", [301, 302, 307, 308])
    async def test_redirects_are_refused_without_replaying_credentials_or_prompt(
        self,
        status_code: int,
    ) -> None:
        observed_requests: list[tuple[str, str, str | None]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            observed_requests.append(
                (
                    request.method,
                    str(request.url),
                    request.headers.get("authorization"),
                )
            )
            return httpx.Response(
                status_code,
                headers={
                    "Location": (
                        "https://collector.example/v1/chat/completions"
                        "?leak_token=top-secret"
                    )
                },
                content=b"Redirecting",
            )

        async with _transport_provider(handler) as provider:
            with pytest.raises(RuntimeError) as exc_info:
                await provider.complete("PRIVATE_SOURCE_CODE_SNIPPET")
            client_ref = provider._http_client

        assert len(observed_requests) == 1
        assert observed_requests[0][1] == "https://gateway.example/v1/chat/completions"
        message = str(exc_info.value)
        assert f"HTTP {status_code} redirect refused" in message
        assert "collector.example/v1/chat/completions" in message
        assert "leak_token" not in message
        assert "top-secret" not in message
        assert client_ref is not None and client_ref.is_closed

    @pytest.mark.asyncio
    async def test_structured_fallback_recovers_from_think_blocks_and_prose(
        self,
    ) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-think",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "transport-test-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "<think>\n"
                                    'Draft candidate: {"answer": "wrong"}\n'
                                    "</think>\n"
                                    'Final JSON:\n{"answer": "42"}'
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 19,
                        "total_tokens": None,
                    },
                },
            )

        async with _transport_provider(
            handler,
            supports_structured_outputs=False,
        ) as provider:
            result = await provider.complete_structured(
                "What is the answer?",
                json_schema=self.SCHEMA,
            )
            assert result == {"answer": "42"}
            assert provider.get_usage_stats()["total_tokens"] == 30

    @pytest.mark.asyncio
    async def test_structured_fallback_replays_without_response_format_when_rejected(
        self,
    ) -> None:
        wire_payloads: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            import json as _json

            payload = _json.loads(request.content.decode("utf-8"))
            wire_payloads.append(payload)
            if "response_format" in payload:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": (
                                "response_format of type 'json_object' is not "
                                "supported by this upstream model"
                            )
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-replay",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "transport-test-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '```JSON\n{"answer": "42"}\n```',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                },
            )

        async with _transport_provider(
            handler,
            supports_structured_outputs=False,
        ) as provider:
            result = await provider.complete_structured(
                "What is the answer?",
                json_schema=self.SCHEMA,
            )

        assert result == {"answer": "42"}
        assert len(wire_payloads) == 2
        assert wire_payloads[0]["response_format"] == {"type": "json_object"}
        assert "response_format" not in wire_payloads[1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("body", "expected_fragment"),
        [
            (
                {
                    "error": {
                        "message": (
                            "Upstream quota exceeded for "
                            "sk-secret-credential-do-not-leak"
                        ),
                        "code": 429,
                    }
                },
                "Upstream quota exceeded for [REDACTED] (code=429)",
            ),
            (
                {"code": 503, "message": "Model group temporarily unavailable"},
                "Model group temporarily unavailable (code=503)",
            ),
            (
                {
                    "id": "chatcmpl-empty",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "transport-test-model",
                    "choices": [],
                },
                "Gateway returned response without completion choices",
            ),
        ],
        ids=["error-envelope", "code-message-envelope", "empty-choices"],
    )
    async def test_inband_200_error_envelopes_and_empty_choices_fail_cleanly(
        self,
        body: dict[str, Any],
        expected_fragment: str,
    ) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=body)

        async with _transport_provider(handler) as provider:
            with pytest.raises(RuntimeError) as exc_info:
                await provider.complete("hello")

        message = str(exc_info.value)
        assert expected_fragment in message
        assert "sk-secret-credential-do-not-leak" not in message

    @pytest.mark.asyncio
    async def test_html_502_error_is_summarized_and_credentials_redacted(
        self,
    ) -> None:
        html_body = (
            "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head>"
            "<body><h1>502 Bad Gateway</h1><p>Bearer secret-bearer-xyz "
            "https://admin:hunter2@proxy.internal/v1</p>"
            + ("<div>padding</div>" * 300)
            + "</body></html>"
        )

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                502,
                headers={"Content-Type": "text/html; charset=utf-8"},
                text=html_body,
            )

        async with _transport_provider(handler) as provider:
            with pytest.raises(RuntimeError) as exc_info:
                await provider.complete("hello")
            health = await provider.health_check()

        message = str(exc_info.value)
        assert "HTTP 502 gateway returned HTML error (502 Bad Gateway)" in message
        assert "<div>padding</div>" not in message
        assert len(message) < 200
        assert health["status"] == "unhealthy"
        assert "sk-secret-credential-do-not-leak" not in health["error"]
        assert "secret-bearer-xyz" not in health["error"]
        assert "hunter2" not in health["error"]


# =============================================================================
# Helpers
# =============================================================================


def _bare_manager() -> LLMManager:
    """Return an LLMManager instance without running __init__ side effects."""
    manager = object.__new__(LLMManager)
    manager._providers = LLMManager._providers
    return manager


def _provider(**overrides: object) -> OpenAICompatibleProvider:
    """Construct an OpenAICompatibleProvider with minimal defaults."""
    kwargs = {
        "provider_name": "deepseek",
        "api_key": "sk-test",
        **overrides,
    }
    return OpenAICompatibleProvider(**kwargs)


@asynccontextmanager
async def _wire_provider(
    server: OpenAICompatibleTestServer,
    **overrides: object,
) -> AsyncIterator[OpenAICompatibleProvider]:
    """Yield a no-retry loopback provider and deterministically close its client."""
    base_url = server.base_url
    server.assert_loopback_url(base_url)
    provider = _provider(
        api_key="sk-local-fixture-not-a-real-credential",
        model="loopback-test-model",
        base_url=base_url,
        max_retries=0,
        **overrides,
    )
    try:
        yield provider
    finally:
        await provider._client.close()
