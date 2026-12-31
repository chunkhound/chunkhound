import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
async def realtime_setup(request, monkeypatch):
    """Real database and realtime service with an optional embedding provider."""
    from chunkhound.core.config.config import Config
    from chunkhound.database_factory import create_services
    from chunkhound.embeddings import EmbeddingManager
    from chunkhound.services.realtime.service import RealtimeIndexingService
    from tests.utils.windows_compat import realtime_backend_for_tests

    monkeypatch.setattr("chunkhound.registry._registry", None)
    with tempfile.TemporaryDirectory() as directory:
        temp_dir = Path(directory).resolve()
        db_path = temp_dir / ".chunkhound" / "test.db"
        db_path.parent.mkdir()
        watch_dir = temp_dir / "project"
        watch_dir.mkdir()
        config = Config(
            args=SimpleNamespace(path=temp_dir),
            database={"path": str(db_path), "provider": "duckdb"},
            indexing={
                "include": ["*.py", "*.js"],
                "exclude": ["*.log"],
                "realtime_backend": realtime_backend_for_tests(),
                # Its suites assert Python-consumer internals (event
                # pressure, Python overflow bursts, debounce state). Pin
                # the rollback consumer explicitly now that Rust is the
                # default (M4a); rewritten black-box / removed in M4b.
                "realtime_consumer": "python",
            },
        )
        manager = None
        if hasattr(request, "param"):
            manager = EmbeddingManager()
            manager.register_provider(request.param())
        services = create_services(db_path, config, manager)
        services.provider.connect()
        service = RealtimeIndexingService(services, config)
        try:
            yield service, watch_dir, temp_dir, services
        finally:
            try:
                await service.stop()
            finally:
                services.provider.disconnect()
