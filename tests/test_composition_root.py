"""Contract: services are composed by the registry that owns them."""

from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.core.config.database_config import DatabaseConfig
from chunkhound.database import Database
from chunkhound.database_factory import create_services
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.registry import ProviderRegistry, get_registry


def _config(root: Path) -> Config:
    return Config(
        target_dir=root,
        database={"path": root / ".chunkhound", "provider": "duckdb"},
        embeddings_disabled=True,
        skip_layers={"env", "global", "local_config", "config_file", "cli"},
    )


def test_caller_owned_registry_does_not_touch_the_global_registry(tmp_path):
    owned = ProviderRegistry()
    global_registry = get_registry()
    global_before = global_registry.providers()

    services = create_services(tmp_path / "db", _config(tmp_path), registry=owned)
    try:
        assert owned.get_provider("database") is services.provider
        assert global_registry.providers() == global_before
    finally:
        services.provider.close()


def test_provider_cannot_join_a_second_service_graph(tmp_path):
    services = create_services(
        tmp_path / "db", _config(tmp_path), registry=ProviderRegistry()
    )
    try:
        with pytest.raises(RuntimeError, match="service graph"):
            ProviderRegistry().configure_existing(services.provider, _config(tmp_path))
    finally:
        services.provider.close()


def test_directly_built_provider_opens_without_composing_services(
    tmp_path, monkeypatch
):
    def refuse(self, provider, config, embedding_manager=None):
        raise AssertionError("connect() composed a service graph")

    monkeypatch.setattr(ProviderRegistry, "configure_existing", refuse)
    global_before = get_registry().providers()
    provider = DuckDBProvider(tmp_path / "db.duckdb", tmp_path)

    provider.connect()
    try:
        assert provider.is_connected
        assert get_registry().providers() == global_before
    finally:
        provider.close()


async def test_unbound_provider_refuses_directory_processing_once(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    for name in ("a.py", "b.py", "c.py"):
        (source / name).write_text("def f():\n    return 1\n")
    provider = DuckDBProvider(tmp_path / "db.duckdb", tmp_path)

    result = await provider.process_directory(source)

    assert result["status"] == "error"
    assert "create_services()" in result["error"]
    assert "errors" not in result


async def test_bound_provider_processes_a_directory(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    (source / "a.py").write_text("def f():\n    return 1\n")
    services = create_services(
        tmp_path / "db", _config(tmp_path), registry=ProviderRegistry()
    )
    try:
        result = await services.provider.process_directory(source)
    finally:
        services.provider.close()

    assert result["status"] == "success", result
    assert result["files_processed"] == 1


def test_factory_services_are_the_graph_their_provider_is_bound_to(tmp_path):
    services = create_services(
        tmp_path / "db", _config(tmp_path), registry=ProviderRegistry()
    )
    try:
        # Rebinding the bound graph is a no-op; any other graph would raise.
        services.provider.bind_services(
            services.indexing_coordinator,
            services.search_service,
            services.embedding_service,
        )
    finally:
        services.provider.close()


def test_legacy_database_binds_the_global_provider_to_its_services(
    tmp_path, monkeypatch
):
    registry = ProviderRegistry()
    monkeypatch.setattr("chunkhound.registry._registry", registry)
    provider = DuckDBProvider(tmp_path / "db.duckdb", tmp_path)
    registry.register_provider("database", provider)

    def refuse(self, provider, config, embedding_manager=None):
        raise AssertionError("connect() composed a second service graph")

    monkeypatch.setattr(ProviderRegistry, "configure_existing", refuse)
    database = Database(tmp_path / "db.duckdb", config=DatabaseConfig())

    database.connect()
    try:
        provider.bind_services(
            registry.create_indexing_coordinator(),
            registry.create_search_service(),
            registry.create_embedding_service(),
        )
    finally:
        database.close()


def test_services_share_the_callers_embedding_provider(tmp_path):
    from chunkhound.embeddings import EmbeddingManager

    class _Embedder:
        name = "fake"
        model = "fake-model"
        dims = 8
        output_dims = None
        supported_dimensions = [8]

    embedder = _Embedder()
    manager = EmbeddingManager()
    manager.register_provider(embedder, set_default=True)
    config = _config(tmp_path)
    config.embeddings_disabled = False

    services = create_services(
        tmp_path / "db", config, manager, registry=ProviderRegistry()
    )
    try:
        assert services.search_service._embedding_provider is embedder
        assert services.indexing_coordinator._embedding_provider is embedder
    finally:
        services.provider.close()


def test_legacy_database_requires_a_registered_provider(tmp_path, monkeypatch):
    monkeypatch.setattr("chunkhound.registry._registry", ProviderRegistry())

    with pytest.raises(RuntimeError, match="create_database_with_dependencies"):
        Database(tmp_path / "db.duckdb")
