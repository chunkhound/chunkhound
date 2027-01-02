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

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest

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
            "expected_base_url": "https://api.martllm.com/v1",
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
            "provider": "fluence",
            "model": "deepseek/deepseek-v4.1-flash",
            "expected_name": "fluence",
            "expected_base_url": "https://api.fluence.cloud/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'fluence'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="fluence",
    ),
    pytest.param(
        {
            # TrueFoundry has no baked-in gateway URL: llm.base_url is
            # configuration, so the spec supplies one.
            "provider": "truefoundry",
            "model": "acct/gpt-5",
            "base_url": "https://gw.example/api/llm",
            "expected_name": "truefoundry",
            "expected_base_url": "https://gw.example/api/llm",
            "expected_sso": True,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'truefoundry'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="truefoundry",
    ),
    pytest.param(
        {
            "provider": "sidehop",
            "model": "glm-5.3",
            "expected_name": "sidehop",
            "expected_base_url": "https://api.sidehop.com/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'sidehop'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="sidehop",
    ),
    pytest.param(
        {
            "provider": "flatkey",
            "model": "deepseek-v4-1-flash-1214",
            "expected_name": "flatkey",
            "expected_base_url": "https://router.flatkey.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'flatkey'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="flatkey",
    ),
    pytest.param(
        {
            "provider": "gmicloud",
            "model": "deepseek-ai/DeepSeek-V4.1-Flash",
            "expected_name": "gmicloud",
            "expected_base_url": "https://api.gmi-serving.com/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'gmicloud'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="gmicloud",
    ),
    pytest.param(
        {
            "provider": "xindu",
            "model": "deepseek-v3.2",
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
            "provider": "haryai",
            "model": "deepseek-flash",
            "expected_name": "haryai",
            "expected_base_url": "https://api.haryai.com/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'haryai'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="haryai",
    ),
    pytest.param(
        {
            "provider": "voight",
            "model": "qwen/qwen3.8-27b",
            "expected_name": "voight",
            "expected_base_url": "https://gateway.voight.xyz/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'voight'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="voight",
    ),
    pytest.param(
        {
            "provider": "nodecode",
            "model": "nodecode-cyber-v1",
            "expected_name": "nodecode",
            "expected_base_url": "https://api.nodecode.ai/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'nodecode'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="nodecode",
    ),
    pytest.param(
        {
            "provider": "aiapi-network",
            "model": "deepseek-v4.1-flash-1214",
            "expected_name": "aiapi-network",
            "expected_base_url": "https://api.aiapi.network/v1",
            "expected_sso": False,
            "expected_class": OpenAICompatibleProvider,
            "expected_missing_model_error": (
                "Model is required for 'aiapi-network'. "
                "Set `llm.model` (or per-role model override) in your configuration."
            ),
        },
        id="aiapi-network",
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
            "truefoundry": 5,
            "sidehop": 5,
            "flatkey": 5,
            "gmicloud": 5,
            "xindu": 5,
            "fluence": 5,
            "haryai": 5,
            "voight": 5,
            "nodecode": 5,
            "aiapi-network": 5,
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
    async def test_native_json_schema_normalizes_for_strict_mode(self, mock_openai):
        """sso=True normalizes caller schemas to satisfy OpenAI strict mode."""
        mock_openai.return_value = self._make_resp(
            '{"queries": [{"query": "q1", "aspect": "arch"}], "gaps": []}'
        )
        caller_schema = {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string"},
                                    "aspect": {"type": "string"},
                                },
                                "required": ["query"],
                            },
                        ]
                    },
                },
                "gaps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "confidence": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 1.0,
                            },
                        },
                        "required": ["query", "confidence"],
                    },
                },
            },
            "required": ["queries", "gaps"],
            "$defs": {
                "Meta": {
                    "type": "object",
                    "properties": {"source": {"type": "string"}},
                    "additionalProperties": True,
                }
            },
        }
        snapshot = {
            "has_root_ap": "additionalProperties" in caller_schema,
            "anyof_required": list(
                caller_schema["properties"]["queries"]["items"]["anyOf"][1]["required"]
            ),
            "defs_ap": caller_schema["$defs"]["Meta"]["additionalProperties"],
        }

        provider = _provider(supports_structured_outputs=True)
        result = await provider.complete_structured("?", json_schema=caller_schema)

        assert result == {"queries": [{"query": "q1", "aspect": "arch"}], "gaps": []}
        wire_schema = mock_openai.call_args[1]["response_format"]["json_schema"][
            "schema"
        ]
        assert wire_schema["additionalProperties"] is False
        assert wire_schema["required"] == ["queries", "gaps"]

        anyof_obj = wire_schema["properties"]["queries"]["items"]["anyOf"][1]
        assert anyof_obj["additionalProperties"] is False
        assert anyof_obj["required"] == ["query", "aspect"]
        assert anyof_obj["properties"]["query"] == {"type": "string"}
        assert anyof_obj["properties"]["aspect"] == {"type": ["string", "null"]}

        gap_item = wire_schema["properties"]["gaps"]["items"]
        assert gap_item["additionalProperties"] is False
        assert gap_item["required"] == ["query", "confidence"]
        assert "minimum" not in gap_item["properties"]["confidence"]
        assert "maximum" not in gap_item["properties"]["confidence"]

        meta_def = wire_schema["$defs"]["Meta"]
        assert meta_def["additionalProperties"] is False
        assert meta_def["required"] == ["source"]
        assert meta_def["properties"]["source"] == {"type": ["string", "null"]}

        # Caller schema must not be mutated
        assert ("additionalProperties" in caller_schema) == snapshot["has_root_ap"]
        assert (
            caller_schema["properties"]["queries"]["items"]["anyOf"][1]["required"]
            == snapshot["anyof_required"]
        )
        assert (
            caller_schema["$defs"]["Meta"]["additionalProperties"]
            is snapshot["defs_ap"]
        )
        assert (
            caller_schema["properties"]["gaps"]["items"]["properties"]["confidence"][
                "minimum"
            ]
            == 0.0
        )
        assert (
            caller_schema["properties"]["gaps"]["items"]["properties"]["confidence"][
                "maximum"
            ]
            == 1.0
        )

    @pytest.mark.asyncio
    async def test_native_json_schema_normalizes_all_traversal_branches(
        self, mock_openai
    ):
        """Strict normalization covers all documented containers and edge cases."""
        import copy
        import json

        mock_openai.return_value = self._make_resp(
            json.dumps(
                {
                    "dup": None,
                    "nullable_obj": None,
                    "empty_obj": None,
                    "one": None,
                    "all": {"y": "ok"},
                    "tuple_prefix": None,
                    "tuple_items": None,
                    "arr_contains": None,
                    "negated": "ok",
                    "conditional": {},
                    "patterned": None,
                    "dependent": None,
                }
            )
        )
        caller_schema = {
            "type": "object",
            "properties": {
                "dup": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "string"},
                        "b": {"type": "integer"},
                    },
                    "required": ["b", "b", "ghost", "a", "b"],
                },
                "nullable_obj": {
                    "type": ["object", "null"],
                    "properties": {"name": {"type": "string"}},
                },
                "empty_obj": {"type": "object"},
                "one": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {"x": {"type": "string"}},
                        }
                    ]
                },
                "all": {
                    "allOf": [
                        {
                            "type": "object",
                            "properties": {"y": {"type": "string"}},
                        }
                    ]
                },
                "tuple_prefix": {
                    "type": "array",
                    "prefixItems": [
                        {
                            "type": "object",
                            "properties": {"p": {"type": "integer"}},
                        }
                    ],
                },
                "tuple_items": {
                    "type": "array",
                    "items": [
                        {
                            "type": "object",
                            "properties": {"i": {"type": "boolean"}},
                        }
                    ],
                },
                "arr_contains": {
                    "type": "array",
                    "contains": {
                        "type": "object",
                        "properties": {"c": {"type": "string"}},
                    },
                },
                "negated": {
                    "not": {
                        "type": "object",
                        "properties": {"n": {"type": "string"}},
                    }
                },
                "conditional": {
                    "if": {
                        "type": "object",
                        "properties": {"kind": {"type": "string"}},
                    },
                    "then": {
                        "type": "object",
                        "properties": {"t": {"type": "string"}},
                    },
                    "else": {
                        "type": "object",
                        "properties": {"e": {"type": "string"}},
                    },
                },
                "patterned": {
                    "type": "object",
                    "patternProperties": {
                        "^x_": {
                            "type": "object",
                            "properties": {"v": {"type": "string"}},
                        }
                    },
                },
                "dependent": {
                    "type": "object",
                    "dependentSchemas": {
                        "flag": {
                            "type": "object",
                            "properties": {"detail": {"type": "string"}},
                        }
                    },
                },
            },
            "definitions": {
                "Legacy": {
                    "type": "object",
                    "properties": {"d": {"type": "string"}},
                }
            },
        }
        snapshot = copy.deepcopy(caller_schema)

        provider = _provider(supports_structured_outputs=True)
        await provider.complete_structured("?", json_schema=caller_schema)

        wire = mock_openai.call_args[1]["response_format"]["json_schema"]["schema"]
        props = wire["properties"]

        assert wire["additionalProperties"] is False
        assert wire["required"] == list(caller_schema["properties"].keys())

        assert props["dup"]["type"] == ["object", "null"]
        assert props["dup"]["additionalProperties"] is False
        assert props["dup"]["required"] == ["b", "a"]
        assert props["dup"]["properties"]["a"] == {"type": "string"}
        assert props["dup"]["properties"]["b"] == {"type": "integer"}

        assert props["nullable_obj"]["additionalProperties"] is False
        assert props["nullable_obj"]["required"] == ["name"]
        assert props["nullable_obj"]["properties"]["name"] == {
            "type": ["string", "null"]
        }

        assert props["empty_obj"]["additionalProperties"] is False
        assert "required" not in props["empty_obj"]

        assert props["one"]["oneOf"][0]["additionalProperties"] is False
        assert props["one"]["oneOf"][0]["required"] == ["x"]
        assert props["one"]["oneOf"][0]["properties"]["x"] == {
            "type": ["string", "null"]
        }
        assert props["one"]["oneOf"][1] == {"type": "null"}

        assert props["all"]["allOf"] == snapshot["properties"]["all"]["allOf"]

        assert props["tuple_prefix"]["prefixItems"][0]["additionalProperties"] is False
        assert props["tuple_prefix"]["prefixItems"][0]["required"] == ["p"]
        assert props["tuple_prefix"]["prefixItems"][0]["properties"]["p"] == {
            "type": ["integer", "null"]
        }

        assert props["tuple_items"]["items"][0]["additionalProperties"] is False
        assert props["tuple_items"]["items"][0]["required"] == ["i"]
        assert props["tuple_items"]["items"][0]["properties"]["i"] == {
            "type": ["boolean", "null"]
        }

        assert (
            props["arr_contains"]["contains"]
            == snapshot["properties"]["arr_contains"]["contains"]
        )
        assert props["negated"] == snapshot["properties"]["negated"]
        assert props["conditional"] == snapshot["properties"]["conditional"]
        assert (
            props["patterned"]["patternProperties"]
            == snapshot["properties"]["patterned"]["patternProperties"]
        )
        assert (
            props["dependent"]["dependentSchemas"]
            == snapshot["properties"]["dependent"]["dependentSchemas"]
        )

        legacy_node = wire["definitions"]["Legacy"]
        assert legacy_node["additionalProperties"] is False
        assert legacy_node["required"] == ["d"]
        assert legacy_node["properties"]["d"] == {"type": ["string", "null"]}

        assert caller_schema == snapshot

    @pytest.mark.asyncio
    async def test_native_json_schema_accepts_null_for_promoted_optional_property(
        self, mock_openai
    ):
        """Response validation uses the strict wire schema, allowing promoted nulls."""
        mock_openai.return_value = self._make_resp(
            '{"queries": [{"query": "q", "aspect": null}]}'
        )
        caller_schema = {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string"},
                                    "aspect": {"type": "string"},
                                },
                                "required": ["query"],
                                "additionalProperties": False,
                            },
                        ]
                    },
                    "minItems": 1,
                    "maxItems": 3,
                }
            },
            "required": ["queries"],
        }

        provider = _provider(supports_structured_outputs=True)
        result = await provider.complete_structured("?", json_schema=caller_schema)

        assert result == {"queries": [{"query": "q", "aspect": None}]}
        wire_queries = mock_openai.call_args[1]["response_format"]["json_schema"][
            "schema"
        ]["properties"]["queries"]
        assert "minItems" not in wire_queries
        assert "maxItems" not in wire_queries
        wire_obj = wire_queries["items"]["anyOf"][1]
        assert wire_obj["required"] == ["query", "aspect"]
        assert wire_obj["properties"]["aspect"] == {"type": ["string", "null"]}
        assert caller_schema["properties"]["queries"]["minItems"] == 1
        assert caller_schema["properties"]["queries"]["maxItems"] == 3
        assert caller_schema["properties"]["queries"]["items"]["anyOf"][1][
            "required"
        ] == ["query"]

    @pytest.mark.asyncio
    async def test_native_json_schema_accepts_omitted_optional_property(
        self, mock_openai
    ):
        """Strict wire promotes optional keys while validation accepts omitting them."""
        mock_openai.return_value = self._make_resp('{"query": "q1"}')
        caller_schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "aspect": {"type": "string"},
            },
            "required": ["query"],
            "additionalProperties": False,
        }

        provider = _provider(supports_structured_outputs=True)
        result = await provider.complete_structured("?", json_schema=caller_schema)

        assert result == {"query": "q1"}
        wire = mock_openai.call_args[1]["response_format"]["json_schema"]["schema"]
        assert wire["required"] == ["query", "aspect"]
        assert wire["properties"]["aspect"] == {"type": ["string", "null"]}

    @pytest.mark.asyncio
    async def test_native_json_schema_oneof_ref_nullable_and_typed_enum_null(
        self, mock_openai
    ):
        """Wire mode avoids duplicate oneOf null and handles typed enum with None."""
        mock_openai.return_value = self._make_resp(
            '{"oneof_ref": null, "typed_enum": null}'
        )
        caller_schema = {
            "$defs": {
                "NullableStr": {"type": ["string", "null"]},
            },
            "type": "object",
            "properties": {
                "oneof_ref": {
                    "oneOf": [
                        {"$ref": "#/$defs/NullableStr"},
                        {"type": "integer"},
                    ]
                },
                "typed_enum": {"type": "string", "enum": ["x", None]},
            },
        }

        provider = _provider(supports_structured_outputs=True)
        result = await provider.complete_structured("?", json_schema=caller_schema)

        assert result == {"oneof_ref": None, "typed_enum": None}
        wire = mock_openai.call_args[1]["response_format"]["json_schema"]["schema"]
        assert wire["properties"]["oneof_ref"]["oneOf"] == [
            {"$ref": "#/$defs/NullableStr"},
            {"type": "integer"},
        ]
        assert wire["properties"]["typed_enum"] == {
            "type": ["string", "null"],
            "enum": ["x", None],
        }

    @pytest.mark.asyncio
    async def test_complete_structured_typed_normalizes_for_strict_mode(
        self, mock_openai
    ):
        """complete_structured_typed fills required on the OpenAI wire path."""
        from pydantic import BaseModel

        class TypedPayload(BaseModel):
            title: str
            note: str | None = None

        mock_openai.return_value = self._make_resp('{"title": "ok", "note": null}')
        provider = _provider(supports_structured_outputs=True)

        parsed = await provider.complete_structured_typed("?", TypedPayload)

        assert parsed == TypedPayload(title="ok", note=None)
        wire = mock_openai.call_args[1]["response_format"]["json_schema"]["schema"]
        assert wire["additionalProperties"] is False
        assert wire["required"] == ["title", "note"]

    @pytest.mark.asyncio
    async def test_complete_structured_typed_handles_default_factory_nulls(
        self, mock_openai
    ):
        """Promoted nulls on Field(default_factory=...) invoke the factory."""
        import json

        from pydantic import BaseModel, Field

        class Child(BaseModel):
            name: str
            items: list[str] = Field(default_factory=list)

        class Payload(BaseModel):
            title: str
            tags: list[str] = Field(default_factory=list)
            opt_tags: list[str] | None = Field(default_factory=list)
            note: str = "default"
            child: Child = Field(default_factory=lambda: Child(name="fallback"))
            children: list[Child] = Field(default_factory=list)

        mock_openai.return_value = self._make_resp(
            json.dumps(
                {
                    "title": "ok",
                    "tags": None,
                    "opt_tags": None,
                    "note": "default",
                    "child": None,
                    "children": [{"name": "c1", "items": None}],
                }
            )
        )
        provider = _provider(supports_structured_outputs=True)

        parsed = await provider.complete_structured_typed("?", Payload)

        assert parsed == Payload(
            title="ok",
            tags=[],
            opt_tags=None,
            note="default",
            child=Child(name="fallback", items=[]),
            children=[Child(name="c1", items=[])],
        )
        wire = mock_openai.call_args[1]["response_format"]["json_schema"]["schema"]
        assert wire["properties"]["tags"]["type"] == ["array", "null"]
        assert wire["properties"]["note"]["type"] == "string"

        # Non-null values pass through unchanged.
        mock_openai.return_value = self._make_resp(
            json.dumps(
                {
                    "title": "ok",
                    "tags": ["a"],
                    "opt_tags": ["b"],
                    "note": "custom",
                    "child": {"name": "c0", "items": ["x"]},
                    "children": [],
                }
            )
        )
        populated = await provider.complete_structured_typed("?", Payload)
        assert populated == Payload(
            title="ok",
            tags=["a"],
            opt_tags=["b"],
            note="custom",
            child=Child(name="c0", items=["x"]),
            children=[],
        )

        # Required fields still reject null.
        mock_openai.return_value = self._make_resp(
            json.dumps(
                {
                    "title": None,
                    "tags": None,
                    "opt_tags": None,
                    "note": "default",
                    "child": None,
                    "children": None,
                }
            )
        )
        with pytest.raises(RuntimeError, match="schema validation failed at title"):
            await provider.complete_structured_typed("?", Payload)

    @pytest.mark.asyncio
    async def test_complete_structured_typed_union_branches_by_field_type(
        self, mock_openai
    ):
        """Union members with shared keys match by type before restoring defaults."""
        from pydantic import BaseModel, Field

        class Text(BaseModel):
            code: str
            tags: list[str] = Field(default_factory=list)

        class Numeric(BaseModel):
            code: int
            tags: list[str] = Field(default_factory=list)

        class Wrapper(BaseModel):
            item: Text | Numeric

        provider = _provider(supports_structured_outputs=True)

        mock_openai.return_value = self._make_resp(
            '{"item": {"code": "hello", "tags": null}}'
        )
        parsed_text = await provider.complete_structured_typed("?", Wrapper)
        assert parsed_text == Wrapper(item=Text(code="hello", tags=[]))

        mock_openai.return_value = self._make_resp(
            '{"item": {"code": 42, "tags": null}}'
        )
        parsed_num = await provider.complete_structured_typed("?", Wrapper)
        assert parsed_num == Wrapper(item=Numeric(code=42, tags=[]))

    @pytest.mark.asyncio
    async def test_non_strict_complete_structured_typed_rejects_null_default_factory(
        self, mock_openai
    ):
        """sso=False does not strip promoted nulls; null on non-nullable list fails."""
        from pydantic import BaseModel, Field

        class Payload(BaseModel):
            title: str
            tags: list[str] = Field(default_factory=list)

        mock_openai.return_value = self._make_resp('{"title": "ok", "tags": null}')
        provider = _provider(supports_structured_outputs=False)

        with pytest.raises(RuntimeError, match="schema validation failed at tags"):
            await provider.complete_structured_typed("?", Payload)

    @pytest.mark.asyncio
    async def test_native_json_schema_rejects_null_for_originally_required_properties(
        self, mock_openai
    ):
        """All-required caller schemas (e.g. autodoc IA, gap detection) reject null."""
        from chunkhound.autodoc.ia import _site_ia_schema

        ia_schema = _site_ia_schema()
        mock_openai.return_value = self._make_resp('{"nav": null, "glossary": []}')
        provider = _provider(supports_structured_outputs=True)

        with pytest.raises(RuntimeError, match="schema validation failed at nav"):
            await provider.complete_structured("?", json_schema=ia_schema)

        wire = mock_openai.call_args[1]["response_format"]["json_schema"]["schema"]
        assert wire["properties"]["nav"]["type"] == "object"
        assert wire["properties"]["glossary"]["type"] == "array"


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
