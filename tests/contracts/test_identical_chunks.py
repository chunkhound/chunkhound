"""Identical output across the service and native entry points.

Both ``DirectoryIndexingService`` (``index_via_service``) and the direct
native pipeline call (``index_with_rust``) now run Rust; this asserts the
service wrapper produces byte-identical chunk (and, where embeddings are on,
embedding) tuples to the native call across the scenarios that matter: no
embeddings, embeddings via the deterministic mock provider, and embeddings
with parse_batch_size=1 (forces the Rust pipeline's parse/embed/store stages
to overlap — batch N+1 parsing while batch N is still being embedded/stored —
instead of the 5-file fixture fitting in a single default 200-file batch with
nothing to overlap).
"""

import tempfile
from pathlib import Path

import pytest

from tests.contracts.mock_embed import MockEmbeddingProvider
from tests.contracts.pipeline_harness import (
    IndexResult,
    assert_identical,
    index_via_service,
    index_with_rust,
)

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "pipeline"


class TestIdenticalChunks:
    """The service and native entry points must produce identical output."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "skip_embeddings, parse_batch_size",
        [
            pytest.param(True, None, id="no-embeddings"),
            pytest.param(False, None, id="with-embeddings"),
            pytest.param(False, 1, id="with-embeddings-parse-batch-1"),
        ],
    )
    async def test_identical_output(self, skip_embeddings, parse_batch_size):
        """Service and native entry points index the fixture identically."""
        with (
            tempfile.TemporaryDirectory() as tmp_service,
            tempfile.TemporaryDirectory() as tmp_rs,
        ):
            db_service = Path(tmp_service) / "db"
            db_service.mkdir(parents=True, exist_ok=True)
            db_rs = Path(tmp_rs) / "db"
            db_rs.mkdir(parents=True, exist_ok=True)

            service_kwargs = {"skip_embeddings": skip_embeddings}
            if not skip_embeddings:
                service_kwargs["embedding_provider"] = MockEmbeddingProvider()

            rust_kwargs = {"skip_embeddings": skip_embeddings}
            if parse_batch_size is not None:
                rust_kwargs["parse_batch_size"] = parse_batch_size

            result_service: IndexResult = await index_via_service(
                FIXTURE_DIR, db_service, **service_kwargs
            )
            result_rs: IndexResult = index_with_rust(FIXTURE_DIR, db_rs, **rust_kwargs)

            # Embeddings are generated exactly when not skipped.
            assert (result_service.embeddings_generated == 0) is skip_embeddings
            assert (result_rs.embeddings_generated == 0) is skip_embeddings

            assert_identical(result_service, result_rs)
