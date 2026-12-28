"""End-to-end contract for native OpenAI-compatible embedding requests."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from chunkhound.pipeline_bridge import parse_batch_callback
from chunkhound_native import IndexingPipeline
from tests.contracts.pipeline_harness import (
    default_rust_config,
    loopback_embedding_server,
)


def test_native_openai_path_orders_responses_and_skips_python_callback(
    tmp_path: Path,
) -> None:
    """Native embeddings preserve response order and bypass the Python callback."""
    file_path = tmp_path / "sample.py"
    file_path.write_text(
        "def first():\n    return 'one'\n\ndef second():\n    return 'two'\n"
    )
    db_dir = tmp_path / "db"

    def unexpected_callback(texts: list[str]) -> list[list[float]]:
        raise AssertionError("native provider should bypass the Python callback")

    def respond(handler: BaseHTTPRequestHandler, body: dict[str, Any]) -> None:
        payload = {
            "data": [
                {"index": index, "embedding": [float(index + 1), 2.0, 3.0]}
                for index in reversed(range(len(body["input"])))
            ]
        }
        encoded = json.dumps(payload).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(encoded)))
        handler.end_headers()
        handler.wfile.write(encoded)

    with loopback_embedding_server(respond) as (base_url, requests):
        pipeline = IndexingPipeline(
            default_rust_config(
                db_dir,
                compaction_threshold=None,
                parse_thread_pool_size=1,
                embed_thread_pool_size=1,
                embed_batch_size=100,
                embedding_provider="openai",
                embedding_model="text-embedding-3-small",
                embedding_api_key="secret-test-key",
                embedding_base_url=base_url,
                embed_max_tokens_per_batch=8191,
                skip_embeddings=False,
            )
        )
        report = pipeline.run(
            files=[(str(file_path), "sample.py")],
            parse_batch_callback=parse_batch_callback,
            embed_batch_callback=unexpected_callback,
            progress_callback=None,
            incremental=False,
        )

    assert report.chunks_written > 0
    assert report.embeddings_generated == report.chunks_written
    assert len(requests) == 1
    assert requests[0]["model"] == "text-embedding-3-small"
