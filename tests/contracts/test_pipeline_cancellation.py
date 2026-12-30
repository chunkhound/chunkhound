"""Contracts for cancellation across the native indexing pipeline."""

import concurrent.futures
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

import chunkhound_native as native
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from tests.contracts.pipeline_harness import (
    collect_table_counts,
    default_rust_config,
    loopback_embedding_server,
)

# Parsed batch counts that fill the two-slot parse queue with embedding blocked
# or back up both queues (including the eight-slot store queue) with storage blocked.
EMBED_BACKPRESSURE_BATCHES = 4
STORE_BACKPRESSURE_BATCHES = 12


def parse_fixture(paths, config):
    """Return one chunk for each fixture file."""
    return [
        (
            "python",
            [
                {
                    "chunk_type": "function",
                    "symbol": Path(p).stem,
                    "code": Path(p).read_text(encoding="utf-8"),
                    "start_line": 1,
                    "end_line": 2,
                    "language": "python",
                }
            ],
            None,
            None,
        )
        for p in paths
    ]


def pipeline(root, **overrides):
    """Build a pipeline with small batches so the tests can fill its queues."""
    settings = dict(
        parse_batch_size=1,
        parse_thread_pool_size=0,  # Keep native auto-sizing for backpressure tests.
        embed_batch_size=100,
        embed_thread_pool_size=1,
        compaction_threshold=None,
    )
    settings.update(overrides)
    return native.IndexingPipeline(default_rust_config(root, **settings))


def run_pre_cancelled(root):
    token = native.PipelineCancellationToken()
    token.cancel()
    with pytest.raises(native.PipelineCancelledError):
        pipeline(root).run([], parse_fixture, cancellation_token=token)
    return token


def test_token_can_be_cancelled_twice_from_another_thread():
    """A fresh token can safely receive repeated cancellation from another thread."""
    token = native.PipelineCancellationToken()
    assert not token.is_cancelled()
    assert not token.cleanup_complete

    def cancel_twice():
        token.cancel()
        token.cancel()

    worker = threading.Thread(target=cancel_twice, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert token.is_cancelled()


def test_pre_cancelled_pipeline_does_not_create_database(tmp_path):
    """A run cancelled before entry reports cancellation without opening a database."""
    run_pre_cancelled(tmp_path)
    assert not (tmp_path / "chunks.db").exists()


def test_pre_cancelled_pipeline_marks_cleanup_complete(tmp_path):
    """A pre-cancelled run still signals cleanup completion."""
    assert run_pre_cancelled(tmp_path).cleanup_complete


def test_cancelled_token_is_single_use(tmp_path):
    """A pipeline rejects a token already used by an earlier run."""
    token = run_pre_cancelled(tmp_path)
    with pytest.raises(ValueError, match="single-use"):
        pipeline(tmp_path).run([], parse_fixture, cancellation_token=token)


def test_cancelled_diff_never_deletes_unvisited_files(tmp_path):
    """Keep files that the incremental diff did not reach before cancellation."""
    files = [tmp_path / f"f{i}.py" for i in range(205)]
    for source in files:
        source.write_text("def f():\n    return 1\n")
    entries = [(str(p), p.name) for p in files]
    pipeline(tmp_path, parse_batch_size=200).run(entries, parse_fixture)
    token = native.PipelineCancellationToken()

    def progress(phase, current, total, *args):
        if phase == "diff" and current == 200:
            token.cancel()

    with pytest.raises(native.PipelineCancelledError):
        pipeline(tmp_path).run(
            entries,
            parse_fixture,
            incremental=True,
            progress_callback=progress,
            cancellation_token=token,
        )
    assert collect_table_counts(tmp_path)["files"] == len(files)
    assert token.cleanup_complete


@pytest.mark.parametrize("blocked", ["embed", "store"])
def test_cancellation_drains_callback_and_both_backpressure_channels(tmp_path, blocked):
    """Hold the database lease until cancellation drains the blocked stage."""
    files = [tmp_path / f"f{i}.py" for i in range(40)]
    for source in files:
        source.write_text("def f():\n    return 1\n")
    entries = [(str(p), p.name) for p in files]
    started, release, filled = threading.Event(), threading.Event(), threading.Event()
    token = native.PipelineCancellationToken()
    parsed = []
    threshold = (
        EMBED_BACKPRESSURE_BATCHES if blocked == "embed" else STORE_BACKPRESSURE_BATCHES
    )

    def parse(paths, config):
        parsed.extend(paths)
        return parse_fixture(paths, config)

    def embed(texts):
        started.set()
        assert release.wait(20)
        return [[1.0, 2.0, 3.0] for _ in texts]

    def progress(phase, current, total, *args):
        if phase == "parse" and current >= threshold:
            filled.set()
        if blocked == "store" and phase == "write-data" and not started.is_set():
            started.set()
            assert release.wait(20)

    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        work = pool.submit(
            pipeline(tmp_path, skip_embeddings=blocked == "store").run,
            entries,
            parse,
            embed if blocked == "embed" else None,
            progress_callback=progress,
            cancellation_token=token,
        )
        try:
            assert started.wait(10) and filled.wait(10)
            token.cancel()
            assert not work.done()
            with pytest.raises(native.DatabaseBusyError):
                native.acquire_install_lease(str(tmp_path / "chunks.db"), "duckdb")
        finally:
            token.cancel()
            release.set()
        with pytest.raises(native.PipelineCancelledError):
            work.result(timeout=20)
    assert len(parsed) < len(files) and token.cleanup_complete
    native.acquire_install_lease(str(tmp_path / "chunks.db"), "duckdb").close()


def test_cancel_after_preparation_commits_replacement_and_restores_indexes(tmp_path):
    """Finish a prepared replacement and restore its HNSW indexes on cancel."""
    source = tmp_path / "example.py"
    source.write_text("def example():\n    return 1\n")
    entries = [(str(source), source.name)]

    def configured():
        return pipeline(
            tmp_path,
            skip_embeddings=False,
            embedding_provider="callback",
            embedding_model="fixture",
        )

    def embed(texts):
        return [[1.0, 2.0, 3.0] for _ in texts]

    configured().run(entries, parse_fixture, embed)
    source.write_text("def example():\n    return 222\n")
    token = native.PipelineCancellationToken()
    prepared = []

    def progress(phase, current, total, *args):
        if phase == "write-data" and not prepared:
            prepared.append(True)
            token.cancel()  # existing post-prepare/pre-insert progress point

    with pytest.raises(native.PipelineCancelledError):
        configured().run(
            entries,
            parse_fixture,
            embed,
            progress_callback=progress,
            cancellation_token=token,
        )
    assert prepared and token.cleanup_complete
    provider = DuckDBProvider(tmp_path / "chunks.db", base_directory=tmp_path)
    try:
        provider.connect()
        rows = provider.execute_query("SELECT code FROM chunks")
        assert len(rows) == 1 and "222" in rows[0]["code"]
        assert provider.execute_query(
            "SELECT index_name FROM duckdb_indexes() WHERE sql ILIKE '%HNSW%'"
        )
    finally:
        provider.close()
    native.acquire_install_lease(str(tmp_path / "chunks.db"), "duckdb").close()


@pytest.mark.timeout(25)
@pytest.mark.parametrize(
    "vendor,model",
    [("openai", "text-embedding-3-small"), ("voyageai", "voyage-code-3")],
)
def test_native_stop_prevents_retry_and_missing_vector_writes(tmp_path, vendor, model):
    """Cancelling a rate-limited embed stops retries and leaves no partial chunks."""
    seen = threading.Event()

    def rate_limit(handler: BaseHTTPRequestHandler, _body):
        handler.send_response(429)
        handler.send_header("Retry-After", "5")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        seen.set()

    source = tmp_path / "example.py"
    source.write_text("def example():\n    return 42\n")
    token = native.PipelineCancellationToken()
    with (
        loopback_embedding_server(rate_limit) as (base_url, requests),
        concurrent.futures.ThreadPoolExecutor(1) as pool,
    ):
        future = pool.submit(
            pipeline(
                tmp_path,
                skip_embeddings=False,
                embedding_provider=vendor,
                embedding_model=model,
                embedding_api_key="test-secret",
                embedding_base_url=base_url,
            ).run,
            [(str(source), source.name)],
            parse_fixture,
            cancellation_token=token,
        )
        try:
            assert seen.wait(10)
        finally:
            token.cancel()
        with pytest.raises(native.PipelineCancelledError):
            future.result(timeout=10)

    assert len(requests) == 1 and token.cleanup_complete
    assert collect_table_counts(tmp_path)["chunks"] == 0
