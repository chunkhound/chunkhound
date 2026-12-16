"""Tests for Anthropic LLM provider."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from chunkhound.interfaces.llm_provider import (
    PROVIDER_MANAGED_OUTPUT,
    OutputLimitCapability,
)
from chunkhound.providers.llm.anthropic_llm_provider import AnthropicLLMProvider


@pytest.mark.asyncio
async def test_provider_managed_always_sends_numeric_fallback_for_text():
    """Anthropic's required max_tokens field never receives enum/None values."""
    provider = AnthropicLLMProvider(api_key="test-key")
    provider.configure_synthesis_output_limit_policy(
        output_limits_enabled=False,
        fallback_tokens=76_001,
    )
    response = MagicMock()
    response.content = [MagicMock(type="text", text="ok")]
    response.stop_reason = "end_turn"
    response.usage = None
    provider._create_message = AsyncMock(return_value=response)

    await provider.complete("test", max_completion_tokens=PROVIDER_MANAGED_OUTPUT)

    assert provider.output_limit_metadata.omission is OutputLimitCapability.REQUIRED
    assert provider._create_message.call_args.args[0]["max_tokens"] == 76_001


@pytest.mark.asyncio
async def test_provider_managed_structured_sends_numeric_fallback_and_schema():
    """Structured requests retain their schema while resolving the required cap."""
    provider = AnthropicLLMProvider(api_key="test-key")
    provider.configure_synthesis_output_limit_policy(
        output_limits_enabled=False,
        fallback_tokens=76_002,
    )
    response = MagicMock()
    response.content = [MagicMock(type="text", text='{"answer":"42"}')]
    response.stop_reason = "end_turn"
    response.usage = None
    provider._create_message = AsyncMock(return_value=response)
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}

    result = await provider.complete_structured(
        "test",
        schema,
        max_completion_tokens=PROVIDER_MANAGED_OUTPUT,
    )

    request = provider._create_message.call_args.args[0]
    assert result == {"answer": "42"}
    assert request["max_tokens"] == 76_002
    assert request["output_config"]["format"]["schema"] == {
        **schema,
        "additionalProperties": False,
    }


@pytest.mark.asyncio
async def test_internal_runtime_error_not_double_wrapped_complete():
    """RuntimeError raised inside complete() must pass through unwrapped."""
    provider = AnthropicLLMProvider(api_key="test-key")
    mock_resp = MagicMock()
    mock_resp.content = []  # empty → raises RuntimeError at content_blocks check
    mock_resp.stop_reason = "end_turn"
    provider._client = MagicMock()
    provider._client.messages.create = AsyncMock(return_value=mock_resp)

    with pytest.raises(RuntimeError) as exc:
        await provider.complete("test")

    msg = str(exc.value)
    assert "LLM returned empty response" in msg
    assert "LLM completion failed" not in msg


@pytest.mark.asyncio
async def test_max_tokens_error_wins_over_empty_response():
    """Anthropic's native truncation signal must beat empty-content checks."""
    provider = AnthropicLLMProvider(api_key="test-key")
    mock_resp = MagicMock()
    mock_resp.content = []
    mock_resp.stop_reason = "max_tokens"
    mock_resp.usage = None
    provider._client = MagicMock()
    provider._client.messages.create = AsyncMock(return_value=mock_resp)

    with pytest.raises(RuntimeError, match="token limit exceeded") as exc:
        await provider.complete("test")

    assert "empty response" not in str(exc.value)


@pytest.mark.asyncio
async def test_internal_runtime_error_not_double_wrapped_complete_structured():
    """RuntimeError raised inside complete_structured() must pass through unwrapped."""
    provider = AnthropicLLMProvider(api_key="test-key")
    mock_resp = MagicMock()
    mock_resp.stop_reason = (
        "max_tokens"  # triggers RuntimeError("Structured output truncated...")
    )
    mock_resp.usage = None
    provider._create_message = AsyncMock(return_value=mock_resp)

    with pytest.raises(RuntimeError) as exc:
        await provider.complete_structured("test", {"type": "object"})

    msg = str(exc.value)
    assert "Structured output truncated" in msg
    assert "LLM structured completion failed" not in msg


def _iter_object_schemas(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for value in node.values():
            yield from _iter_object_schemas(value)
    elif isinstance(node, list):
        for value in node:
            yield from _iter_object_schemas(value)


def _schema_keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            if key != "properties":
                yield from _schema_keys(value)
            else:
                for prop in value.values():
                    yield from _schema_keys(prop)
    elif isinstance(node, list):
        for value in node:
            yield from _schema_keys(value)


@pytest.mark.asyncio
async def test_structured_schema_meets_anthropic_request_constraints():
    """Plain caller schemas are sent in a form the Anthropic API accepts.

    The API rejects (HTTP 400) any object schema without
    "additionalProperties": false, and numeric/array bounds such as
    minimum/maximum/maxItems and minItems above 1. Research callers (gap
    detection, depth exploration) build schemas like this one.
    """
    provider = AnthropicLLMProvider(api_key="test-key")
    response = MagicMock()
    response.content = [
        MagicMock(type="text", text='{"queries": ["q"], "aspects": ["a", "b"]}')
    ]
    response.stop_reason = "end_turn"
    response.usage = None
    provider._create_message = AsyncMock(return_value=response)
    schema = {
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
                                "confidence": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                },
                            },
                            "required": ["query"],
                        },
                    ]
                },
                "minItems": 1,
                "maxItems": 2,
            },
            "aspects": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 2,
            },
        },
        "required": ["queries", "aspects"],
    }

    await provider.complete_structured("test", schema)

    sent = provider._create_message.call_args.args[0]["output_config"]["format"][
        "schema"
    ]
    objects = list(_iter_object_schemas(sent))
    assert len(objects) == 2
    assert all(obj.get("additionalProperties") is False for obj in objects)
    assert not {"minimum", "maximum", "maxItems"} & set(_schema_keys(sent))
    # minItems of 0 or 1 is supported and kept; larger values are moved into
    # the description so the model still sees the bound.
    assert sent["properties"]["queries"]["minItems"] == 1
    aspects = sent["properties"]["aspects"]
    assert "minItems" not in aspects
    assert "minItems: 2" in aspects["description"]
