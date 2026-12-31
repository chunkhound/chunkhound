"""Contracts for best-effort embedding-provider registration in the factory."""

from unittest.mock import Mock

from loguru import logger

from chunkhound.core.config.config import Config
from chunkhound.database_factory import create_services
from chunkhound.registry import ProviderRegistry


def test_provider_registration_failure_warns_and_still_creates_services(tmp_path):
    embedding_manager = Mock()
    embedding_manager.get_default_provider.side_effect = RuntimeError("unavailable")
    config = Config(
        target_dir=tmp_path,
        database={"path": tmp_path / ".chunkhound", "provider": "duckdb"},
        skip_layers={"env", "global", "local_config", "config_file", "cli"},
    )
    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")

    try:
        services = create_services(
            tmp_path / "db", config, embedding_manager, registry=ProviderRegistry()
        )
    finally:
        logger.remove(sink)
    try:
        assert services.provider.is_connected
        assert "Provider registration failed: unavailable" in messages
    finally:
        services.provider.close()
