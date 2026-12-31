"""Data-driven registry for OpenAI-compatible LLM providers.

Each entry describes what's stable about a provider's API protocol.
Model names are NEVER baked in — they come from user configuration.

Lives in ``core/config/`` (not ``providers/llm/``) as it defines
config-domain data (API spec entries) — both ``llm_config.py``
and ``llm_manager.py`` import here.

To add a new OpenAI-compatible provider you must also touch:
  - ``LLMProviderLiteral`` in ``llm_config.py``
  - ``CLI_PROVIDER_CHOICES`` in ``llm_config.py``
  - test ``SPECS`` in ``test_openai_compatible_provider.py``
  - ``REASONING_EFFORT_PROVIDERS`` in ``llm_config.py`` (if applicable)
  - the preset itself (model pin, copy) in
    ``site/src/components/configurator/providers.ts``
  - its SVG in ``site/src/components/configurator/icons.ts``
  - then regenerate the derived site catalog and run the drift guard:
    ``uv run python scripts/generate_site_provider_catalog.py``
    ``uv run pytest tests/site/test_configurator_catalog_drift.py``
  - ``site/src/content-src/configuration.template.md``
  - ``CHANGELOG.md``
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from chunkhound.interfaces.llm_provider import OutputLimitCapability


@dataclass(frozen=True)
class OpenAICompatibleSpec:
    """Stable API properties of an OpenAI-compatible provider.

    Attributes:
        name: Provider identifier string (matches config ``provider`` value)
        default_base_url: API endpoint base URL
        supports_structured_outputs: Whether native ``json_schema``
            response_format is supported
        supports_reasoning_effort: Whether ``reasoning_effort`` API parameter
            is accepted
        max_tokens_param_name: API parameter name for output token limit
            (``"max_completion_tokens"`` for newer APIs, ``"max_tokens"`` for older)
        max_completion_tokens_model_prefix: Models whose ID starts with this use
            ``"max_completion_tokens"`` regardless of ``max_tokens_param_name``
            (case-sensitive, matching the IDs the provider lists)
        synthesis_concurrency: Recommended parallel synthesis operations count
        output_limit_omission: Whether the canonical endpoint authoritatively
            supports omitting its output-token cap
        docs_url: External API documentation URL
        auth_url: Authentication portal URL
        structured_reasoning_disable_extra_body: Extra request body sent only
            for structured calls when the canonical endpoint accepts it
        requires_base_url: ``True`` when the provider has no default endpoint,
            so ``default_base_url`` must be empty and ``llm.base_url`` is
            mandatory. Keeps "no default endpoint" an explicit, testable fact
            instead of an empty string that a typo can hide behind.
        oauth_provider: Name of the OAuth identity provider whose tokens this
            gateway accepts, when it supports OAuth. ``auth_method: "oauth"``
            selects this provider. ``None`` means the gateway has no built-in
            OAuth binding; it is then rejected unless a registered auth provider
            declares it as its ``gateway``. Set to the same name as the auth
            provider (for example ``"truefoundry"``) so a token can never be
            sent to a different vendor's endpoint.
    """

    name: str
    default_base_url: str
    supports_structured_outputs: bool = True
    supports_reasoning_effort: bool = False
    max_tokens_param_name: str = "max_completion_tokens"
    max_completion_tokens_model_prefix: str | None = None
    synthesis_concurrency: int = 3
    output_limit_omission: OutputLimitCapability = OutputLimitCapability.UNKNOWN
    docs_url: str = ""
    auth_url: str = ""
    structured_reasoning_disable_extra_body: Mapping[str, Any] | None = None
    requires_base_url: bool = False
    oauth_provider: str | None = None

    def max_tokens_param_for(self, model: str) -> str:
        """Return the output-token parameter name to send for ``model``."""
        prefix = self.max_completion_tokens_model_prefix
        if prefix and model.startswith(prefix):
            return "max_completion_tokens"
        return self.max_tokens_param_name


# ── Provider specs ─────────────────────────────────────────────────────────
# Append one entry here, then update LLMProviderLiteral, CLI_PROVIDER_CHOICES,
# test SPECS, and the site configurator/docs/changelog touch points — see the
# module docstring above.
OPENAI_COMPATIBLE_PROVIDERS: dict[str, OpenAICompatibleSpec] = {
    "deepseek": OpenAICompatibleSpec(
        name="deepseek",
        default_base_url="https://api.deepseek.com",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        output_limit_omission=OutputLimitCapability.SUPPORTED,
        docs_url="https://platform.deepseek.com/api-docs",
        auth_url="https://platform.deepseek.com/api_keys",
    ),
    "grok": OpenAICompatibleSpec(
        name="grok",
        default_base_url="https://api.x.ai/v1",
        supports_reasoning_effort=True,
        synthesis_concurrency=5,
        output_limit_omission=OutputLimitCapability.SUPPORTED,
        docs_url="https://docs.x.ai/docs/models",
        auth_url="https://console.x.ai/team/default/api-keys",
    ),
    "openrouter": OpenAICompatibleSpec(
        name="openrouter",
        default_base_url="https://openrouter.ai/api/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        output_limit_omission=OutputLimitCapability.SUPPORTED,
        structured_reasoning_disable_extra_body={"reasoning": {"enabled": False}},
        docs_url="https://openrouter.ai/docs",
        auth_url="https://openrouter.ai/keys",
    ),
    "orcarouter": OpenAICompatibleSpec(
        name="orcarouter",
        default_base_url="https://api.orcarouter.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        output_limit_omission=OutputLimitCapability.SUPPORTED,
        docs_url="https://docs.orcarouter.ai",
        auth_url="https://www.orcarouter.ai",
    ),
    "vercel": OpenAICompatibleSpec(
        name="vercel",
        default_base_url="https://ai-gateway.vercel.sh/v1",
        # Router: structured-output and reasoning support is per upstream
        # model, so stay on the prompt-injection fallback like OpenRouter.
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        # Gateway docs list max_tokens as optional, so omission is authoritative
        # like OpenRouter. Omitting avoids a single fallback cap that smaller
        # upstream models would reject.
        output_limit_omission=OutputLimitCapability.SUPPORTED,
        # Gateway extension: reasoning.enabled=false disables reasoning for
        # structured calls; probed and cached per model like OpenRouter.
        structured_reasoning_disable_extra_body={"reasoning": {"enabled": False}},
        docs_url="https://vercel.com/docs/ai-gateway",
        auth_url="https://vercel.com/d?to=%2F%5Bteam%5D%2F%7E%2Fai-gateway%2Fapi-keys&title=AI+Gateway+API+Keys",
    ),
    "requesty": OpenAICompatibleSpec(
        name="requesty",
        default_base_url="https://router.requesty.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        output_limit_omission=OutputLimitCapability.SUPPORTED,
        docs_url="https://docs.requesty.ai",
        auth_url="https://app.requesty.ai/api-keys",
    ),
    "api-route": OpenAICompatibleSpec(
        name="api-route",
        default_base_url="https://global.api-route.com/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        docs_url="https://www.api-route.com/en/docs/quickstart",
        auth_url="https://www.api-route.com/api-keys",
    ),
    "opper": OpenAICompatibleSpec(
        name="opper",
        default_base_url="https://api.opper.ai/v3/compat",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        docs_url="https://docs.opper.ai",
        auth_url="https://platform.opper.ai",
    ),
    "obscurify-ai": OpenAICompatibleSpec(
        name="obscurify-ai",
        default_base_url="https://obscurify.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        docs_url="https://obscurify.ai/api-docs",
        auth_url="https://obscurify.ai/account",
    ),
    "atlascloud": OpenAICompatibleSpec(
        name="atlascloud",
        default_base_url="https://api.atlascloud.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        docs_url="https://www.atlascloud.ai/docs?utm_source=github&utm_medium=link&utm_campaign=chunkhound",
        auth_url="https://console.atlascloud.ai/api-keys?utm_source=github&utm_medium=link&utm_campaign=chunkhound",
    ),
    "runcrate": OpenAICompatibleSpec(
        name="runcrate",
        default_base_url="https://api.runcrate.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        docs_url="https://www.runcrate.ai/inference/pricing",
        auth_url="https://www.runcrate.ai/dashboard/api-keys",
    ),
    "cheapaimodel": OpenAICompatibleSpec(
        name="cheapaimodel",
        default_base_url="https://api.cheapaimodel.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        docs_url="https://cheapaimodel.ai/docs",
        auth_url="https://console.cheapaimodel.ai/keys",
    ),
    "uberllm": OpenAICompatibleSpec(
        name="uberllm",
        default_base_url="https://api.martllm.com/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=10,
        docs_url="https://martllm.com/docs/quickstart",
        auth_url="https://martllm.com/signup",
    ),
    "aigrow": OpenAICompatibleSpec(
        name="aigrow",
        default_base_url="https://aigrow.gg/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://aigrow.gg/ai-api/guide",
        auth_url="https://aigrow.gg/dashboard/api",
    ),
    "teamorouter": OpenAICompatibleSpec(
        name="teamorouter",
        default_base_url="https://api.teamorouter.com/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://teamorouter.com/docs",
        auth_url="https://teamorouter.com/dashboard?tab=api-keys",
    ),
    "llmtr": OpenAICompatibleSpec(
        name="llmtr",
        default_base_url="https://llmtr.com/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://llmtr.com/docs/en/",
        auth_url="https://llmtr.com/dashboard/keys",
    ),
    "morse": OpenAICompatibleSpec(
        name="morse",
        default_base_url="https://inference.trymorse.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://trymorse.ai/inference/docs",
        auth_url="https://console.trymorse.ai",
    ),
    "infer": OpenAICompatibleSpec(
        name="infer",
        default_base_url="https://infer.flow7.org/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://infer.flow7.org/docs",
        auth_url="https://infer.flow7.org/app#/keys",
    ),
    "airub": OpenAICompatibleSpec(
        name="airub",
        default_base_url="https://api.airub.ru/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://airub.ru/docs",
        auth_url="https://airub.ru/cabinet/keys",
    ),
    "kunavo": OpenAICompatibleSpec(
        name="kunavo",
        default_base_url="https://api.kunavo.com/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        docs_url="https://kunavo.com/docs/chat",
        auth_url="https://kunavo.com/docs/authentication#api-keys",
    ),
    "bf16": OpenAICompatibleSpec(
        name="bf16",
        default_base_url="https://api.bf16.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        docs_url="https://bf16.ai/docs",
        auth_url="https://bf16.ai/dashboard/keys",
    ),
    "worldrouter": OpenAICompatibleSpec(
        name="worldrouter",
        default_base_url="https://inference-api.worldrouter.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://www.worldrouter.ai/docs",
        auth_url="https://www.worldrouter.ai/dashboard/api-keys",
    ),
    "atlara": OpenAICompatibleSpec(
        name="atlara",
        default_base_url="https://api.atlara.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://cloud.atlara.ai/docs",
        auth_url="https://cloud.atlara.ai",
    ),
    "hopscotch": OpenAICompatibleSpec(
        name="hopscotch",
        default_base_url="https://api.hopscotchlabs.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://docs.hopscotchlabs.ai",
        auth_url="https://platform.hopscotchlabs.ai/keys",
    ),
    # TrueFoundry speaks the OpenAI Chat Completions protocol, but its gateway
    # URL is deployment-specific, so no default is baked in. An empty
    # default_base_url makes a missing llm.base_url a clear error at provider
    # build time instead of a silent fall-through to api.openai.com. It is the
    # built-in consumer of the OAuth auth framework (see chunkhound/auth).
    "truefoundry": OpenAICompatibleSpec(
        name="truefoundry",
        default_base_url="",
        requires_base_url=True,
        # The gateway and the identity provider share the name: a TrueFoundry
        # gateway accepts TrueFoundry OAuth tokens, and nothing else. Declaring
        # it lets config validation refuse a token meant for another vendor.
        oauth_provider="truefoundry",
        synthesis_concurrency=5,
        docs_url="",
        auth_url="",
    ),
    "sidehop": OpenAICompatibleSpec(
        name="sidehop",
        default_base_url="https://api.sidehop.com/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://sidehop.com/docs/",
        auth_url="https://sidehop.com/dashboard/settings/keys/",
    ),
    "flatkey": OpenAICompatibleSpec(
        name="flatkey",
        default_base_url="https://router.flatkey.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://docs.flatkey.ai",
        auth_url="https://console.flatkey.ai/keys",
    ),
    "gmicloud": OpenAICompatibleSpec(
        name="gmicloud",
        default_base_url="https://api.gmi-serving.com/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        max_completion_tokens_model_prefix="openai/",
        # Same value as the Sidehop and Flatkey entries; not a GMI Cloud limit.
        synthesis_concurrency=5,
        docs_url="https://docs.gmicloud.ai",
        auth_url="https://console.gmicloud.ai",
    ),
    "xindu": OpenAICompatibleSpec(
        name="xindu",
        default_base_url="https://xindu.xyz/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://xindu.xyz/docs",
        auth_url="https://xindu.xyz",
    ),
    "fluence": OpenAICompatibleSpec(
        name="fluence",
        default_base_url="https://api.fluence.cloud/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://inference.fluence.cloud",
        auth_url="https://inference.fluence.cloud/app/keys",
    ),
    "haryai": OpenAICompatibleSpec(
        name="haryai",
        default_base_url="https://api.haryai.com/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://haryai.com/en/docs/api",
        auth_url="https://haryai.com/en/dashboard",
    ),
    "voight": OpenAICompatibleSpec(
        name="voight",
        default_base_url="https://gateway.voight.xyz/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://docs.voight.xyz/gateway/quickstart",
        auth_url="https://dashboard.voight.xyz/keys",
    ),
    "nodecode": OpenAICompatibleSpec(
        name="nodecode",
        default_base_url="https://api.nodecode.ai/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://nodecode.ai/docs/cyber",
        auth_url="https://nodecode.ai/account/keys",
    ),
    "aiapi-network": OpenAICompatibleSpec(
        name="aiapi-network",
        default_base_url="https://api.aiapi.network/v1",
        supports_structured_outputs=False,
        max_tokens_param_name="max_tokens",
        synthesis_concurrency=5,
        docs_url="https://docs.aiapi.network",
        auth_url="https://aiapi.network/keys",
    ),
}
