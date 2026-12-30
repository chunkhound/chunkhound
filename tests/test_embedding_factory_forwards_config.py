"""Regression test: the factory must forward performance settings to the OpenAI provider.

The OpenAI factory path used to drop timeout/batch_size/max_retries from the
provider config (the VoyageAI path forwarded them), so OpenAI-compatible
providers always ran with the hardcoded 30s timeout regardless of config.
"""

import pytest
from loguru import logger

from chunkhound.core.config.embedding_config import EmbeddingConfig
from chunkhound.core.config.embedding_factory import EmbeddingProviderFactory


def _make(config_overrides):
    config = {
        "api_key": "test-key",
        "base_url": "http://localhost:9999/v1",
        "model": "test-model",
    }
    config.update(config_overrides)
    return EmbeddingProviderFactory._create_openai_provider(config)


def test_openai_factory_forwards_performance_settings():
    provider = _make({"timeout": 120, "batch_size": 16, "max_retries": 7})
    assert provider._timeout == 120
    assert provider._batch_size == 16
    assert provider._retry_attempts == 7


def test_openai_factory_defaults_when_unset():
    provider = _make({})
    assert provider._timeout == 30
    assert provider._batch_size == 100
    assert provider._retry_attempts == 3


def test_openai_factory_forwards_max_concurrent_batches():
    provider = _make({"max_concurrent_batches": 50})
    assert provider._max_concurrent_batches == 50


def test_openai_factory_defaults_max_concurrent_batches_to_none():
    provider = _make({})
    assert provider._max_concurrent_batches is None


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(
            {"provider": "openai", "base_url": "http://localhost:9999/v1"},
            id="openai",
        ),
        pytest.param(
            {
                "provider": "openai",
                "azure_endpoint": "https://example.openai.azure.com",
                "azure_deployment": "SENTINEL-deployment",
                "api_version": "2024-02-01-SENTINEL",
                "rerank_url": "http://localhost:9999/rerank",
            },
            id="azure",
        ),
        pytest.param({"provider": "voyageai"}, id="voyageai"),
    ],
)
def test_provider_creation_does_not_log_configured_model_names(config):
    """Configuration strings can carry credentials, so logs must omit them."""
    messages: list[str] = []
    sink_id = logger.add(messages.append, level="DEBUG", format="{message}")
    try:
        EmbeddingProviderFactory.create_provider(
            EmbeddingConfig(
                api_key="test-key",
                model="SENTINEL-model",
                rerank_model="SENTINEL-rerank-model",
                **config,
            )
        )
    finally:
        logger.remove(sink_id)

    logs = "".join(messages)
    assert "Creating" in logs
    assert "SENTINEL" not in logs
