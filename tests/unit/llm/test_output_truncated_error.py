"""Every provider's output-cap failure is recognised as a truncation."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai import types

from chunkhound.interfaces.llm_provider import LLMProvider, is_output_truncated_error
from chunkhound.providers.llm.anthropic_llm_provider import AnthropicLLMProvider
from chunkhound.providers.llm.gemini_llm_provider import GeminiLLMProvider
from chunkhound.providers.llm.openai_compatible_provider import OpenAICompatibleProvider
from chunkhound.providers.llm.openai_llm_provider import OpenAILLMProvider


def _chat_completions(outcome: Any) -> LLMProvider:
    provider = OpenAICompatibleProvider(
        provider_name="grok",
        api_key="sk-test",
        model="test-model",
        default_base_url="https://api.example.com/v1",
    )
    provider._client = MagicMock()
    provider._client.chat.completions.create = AsyncMock(side_effect=[outcome])
    return provider


def _openai_responses(outcome: Any) -> LLMProvider:
    provider = OpenAILLMProvider(api_key="sk-test", model="gpt-5")
    provider._client = MagicMock()
    provider._client.responses.create = AsyncMock(side_effect=[outcome])
    return provider


def _anthropic(outcome: Any) -> LLMProvider:
    provider = AnthropicLLMProvider(api_key="test-key")
    provider._client = MagicMock()
    provider._client.messages.create = AsyncMock(side_effect=[outcome])
    return provider


def _gemini(outcome: Any) -> LLMProvider:
    provider = GeminiLLMProvider(api_key="test-key", model="test-model")
    provider._client = MagicMock()
    aclient = provider._client.aio.__aenter__.return_value
    aclient.models.generate_content = AsyncMock(side_effect=[outcome])
    return provider


_USAGE = SimpleNamespace(
    prompt_tokens=9,
    completion_tokens=8,
    input_tokens=9,
    output_tokens=8,
    total_tokens=17,
)
_CASES = [
    pytest.param(
        _chat_completions,
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="["), finish_reason="length"
                )
            ],
            usage=_USAGE,
        ),
        id="chat-completions",
    ),
    pytest.param(
        _openai_responses,
        SimpleNamespace(
            output=[],
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            usage=_USAGE,
        ),
        id="openai-responses",
    ),
    pytest.param(
        _anthropic,
        SimpleNamespace(content=[], stop_reason="max_tokens", usage=_USAGE),
        id="anthropic",
    ),
    pytest.param(
        _gemini,
        SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)]
        ),
        id="gemini",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("make_provider", "truncated"), _CASES)
async def test_output_cap_is_recognised_but_input_overflow_is_not(
    make_provider: Any, truncated: Any
) -> None:
    with pytest.raises(RuntimeError) as cut_off:
        await make_provider(truncated).complete("hello")
    assert is_output_truncated_error(cut_off.value)

    overflow = Exception("input token limit exceeded")
    with pytest.raises(RuntimeError) as rejected:
        await make_provider(overflow).complete("hello")
    assert not is_output_truncated_error(rejected.value)
