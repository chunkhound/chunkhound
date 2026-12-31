"""Embedding repair and coverage hold on both realtime consumers."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from chunkhound.core.config.config import Config
from chunkhound.database_factory import create_services
from chunkhound.providers.database.serial_executor import (
    DatabaseTemporarilyUnavailableError,
)
from chunkhound.services.realtime.service import RealtimeIndexingService
from tests.contracts.pipeline_harness import loopback_embedding_server


def _rust_consumer_available() -> bool:
    try:
        from chunkhound_native import RustRealtimeConsumer  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.asyncio


@pytest.fixture(
    params=[
        pytest.param(
            "rust",
            marks=pytest.mark.skipif(
                not _rust_consumer_available(),
                reason="installed chunkhound-native lacks RustRealtimeConsumer",
            ),
        ),
        "python",
    ]
)
async def watched(request, tmp_path, monkeypatch):
    """A watched project, and an embedding endpoint that can go down."""
    monkeypatch.setattr("chunkhound.registry._registry", None)
    # Provider retries start at once instead of after five seconds.
    monkeypatch.setattr(RealtimeIndexingService, "_EMBED_RETRY_BASE_SECONDS", 0.2)
    root = tmp_path.resolve() / "project"
    root.mkdir()
    (tmp_path / "db").mkdir()
    endpoint = SimpleNamespace(down=False, sent="", refused="")

    def respond(handler, body):
        inputs = body["input"]
        inputs = [inputs] if isinstance(inputs, str) else inputs
        text = "\n".join(inputs)
        if endpoint.down:
            endpoint.refused += text
            status, reply = 503, {"error": {"message": "service unavailable"}}
        else:
            endpoint.sent += text
            status, reply = (
                200,
                {
                    "data": [
                        {"index": i, "embedding": [0.1 * (j + 1) for j in range(8)]}
                        for i in range(len(inputs))
                    ],
                    "model": body["model"],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        payload = json.dumps(reply).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    with loopback_embedding_server(respond) as (base_url, _):
        config = Config(
            target_dir=root,
            database={"path": str(tmp_path / "db"), "provider": "duckdb"},
            indexing={
                "include": ["*.py", "*.json"],
                "exclude": [],
                "realtime_backend": "watchdog",
                "realtime_consumer": request.param,
            },
            embedding={
                "provider": "openai",
                "model": "text-embedding-3-small",
                "api_key": "loopback",
                "base_url": base_url,
            },
        )
        services = create_services(config.database.path, config)
        services.provider.connect()
        service = RealtimeIndexingService(services, config)
        try:
            yield SimpleNamespace(
                root=root, services=services, service=service, endpoint=endpoint
            )
        finally:
            await service.stop()
            services.provider.disconnect()


async def _start(watched):
    await watched.service.start(watched.root)
    await asyncio.wait_for(watched.service.monitoring_ready.wait(), timeout=10)


async def _eventually(condition, timeout=30):
    async def poll():
        while not await condition():
            await asyncio.sleep(0.02)

    await asyncio.wait_for(poll(), timeout)


async def _missing_vectors(watched):
    try:
        embeddings = watched.services.embedding_service
        return await embeddings.count_chunks_missing_embeddings()
    except DatabaseTemporarilyUnavailableError:
        return None


async def test_repair_withholds_text_of_files_with_an_unapplied_edit_or_delete(watched):
    edited, deleted = watched.root / "edited.py", watched.root / "deleted.py"
    oversized = watched.root / "oversized.json"
    for path, text in (
        (edited, "def old_text():\n    return 1\n"),
        (deleted, "def deleted_text():\n    return 1\n"),
        (oversized, json.dumps({"old_setting": 1})),
    ):
        path.write_text(text, encoding="utf-8")
        await watched.services.indexing_coordinator.process_file(
            path, skip_embeddings=True
        )
    oversized_chunks = await _missing_vectors(watched) - 2
    assert oversized_chunks > 0
    service = watched.service
    await _start(watched)
    if service.rust_consumer is None:
        # Keep both events queued, as the Rust consumer does until its next batch.
        service.process_task.cancel()
    edited.write_text("def new_text():\n    return 22\n", encoding="utf-8")
    deleted.unlink()
    # The parser skips a config file this large, so its old chunks stay stored.
    oversized.write_text(json.dumps({"items": list(range(5000))}), encoding="utf-8")

    async def all_pending():
        # macOS also reports what happened just before the watch began, such as
        # the creation of deleted.py, so other work may be pending as well.
        work = {(op, Path(path).name) for op, path in service._unapplied_mutations()}
        return work >= {
            ("change", "edited.py"),
            ("delete", "deleted.py"),
            ("change", "oversized.json"),
        }

    await _eventually(all_pending)
    await service.repair_after_scan()
    assert watched.endpoint.sent == ""

    if service.rust_consumer is None:
        service.process_task = asyncio.create_task(service._process_loop())

    async def new_text_embedded():
        return (
            "new_text" in watched.endpoint.sent
            and await _missing_vectors(watched) == oversized_chunks
        )

    await _eventually(new_text_embedded)

    # A change of metadata alone indexes nothing, so the old chunks stay withheld.
    oversized.chmod(0o600)
    later = watched.root / "later.py"
    later.write_text("def later_text():\n    return 4\n", encoding="utf-8")
    assert await service.wait_for_file_indexed(later)
    await service.repair_after_scan()
    assert "old_setting" not in watched.endpoint.sent

    oversized.write_text(json.dumps({"new_setting": 2}), encoding="utf-8")

    async def new_setting_embedded():
        return (
            "new_setting" in watched.endpoint.sent
            and await _missing_vectors(watched) == 0
        )

    await _eventually(new_setting_embedded)
    for old in ("old_text", "deleted_text", "old_setting"):
        assert old not in watched.endpoint.sent


async def test_file_saved_during_a_provider_outage_is_embedded_without_a_scan(watched):
    await _start(watched)
    watched.endpoint.down = True
    (watched.root / "outage.py").write_text(
        "def outage_text():\n    return 3\n", encoding="utf-8"
    )

    async def stored_without_vector():
        return (
            "outage_text" in watched.endpoint.refused
            and await _missing_vectors(watched) == 1
        )

    await _eventually(stored_without_vector)
    watched.endpoint.down = False

    async def embedded():
        return await _missing_vectors(watched) == 0

    await _eventually(embedded)
    assert "outage_text" in watched.endpoint.sent


async def test_coverage_reports_a_file_stored_without_a_vector(watched):
    await _start(watched)

    async def reports(missing):
        coverage = (await watched.service.get_health())["embedding_coverage"]
        return (coverage["status"], coverage["missing_chunks"]) == ("measured", missing)

    await _eventually(lambda: reports(0))
    watched.endpoint.down = True
    (watched.root / "outage.py").write_text(
        "def outage_text():\n    return 3\n", encoding="utf-8"
    )
    await _eventually(lambda: reports(1))
