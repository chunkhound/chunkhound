"""Phase 3 contract test — incremental updates.

Tests that re-indexing a directory only re-processes files that
actually changed, while producing the same final state as a full
re-index.
"""

import asyncio
import shutil
from pathlib import Path

import pytest

from tests.contracts.pipeline_harness import (
    assert_chunk_multiset_identical,
    assert_embedding_multiset_identical,
    disconnect_registry_db,
    index_via_service,
    index_with_rust,
)
from tests.contracts.mock_embed import MockEmbeddingProvider

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "pipeline"


@pytest.fixture
def fixture_dir() -> Path:
    return FIXTURE_DIR


class TestIncrementalUpdates:
    """Verify incremental re-indexing produces same final state as full re-index."""

    def test_incremental_updates(self, fixture_dir: Path, tmp_path: Path):
        """Re-index after modifying one file — only changed file's chunks change.

        Contract:
        - Copy fixtures to temp dir (isolate from source)
        - Initial index → baseline state (service entry point)
        - Modify main.py in the copy
        - Service full re-index on fresh DB → reference final state
        - Native incremental on original DB → must match reference
        - Native must process fewer files than full re-index
        """
        # ── Isolate fixtures to a temp copy ────────────────────
        work_dir = tmp_path / "fixtures"
        shutil.copytree(fixture_dir, work_dir)

        # ── Step 1: Initial full index (service) ────────────────
        db_initial = tmp_path / "db_initial"
        db_initial.mkdir()

        provider = MockEmbeddingProvider()
        result_initial = asyncio.run(
            index_via_service(
                work_dir,
                db_initial,
                skip_embeddings=False,
                embedding_provider=provider,
            )
        )
        assert result_initial.chunks_written > 0, "initial index should produce chunks"

        # IMPORTANT: Disconnect the DuckDB provider so that when the native DuckDB writes
        # to the same DB file later (in the same process via py.allow_threads), the
        # Python DuckDB process-level cache does not return stale data (Invariant 18).
        # DuckDB maintains per-path connection state; if the provider still holds a
        # live connection, any subsequent duckdb.connect() to the same path reuses
        # the cached state from before Rust's writes.
        disconnect_registry_db()

        # ── Step 2: Modify one fixture file ────────────────────
        main_py = work_dir / "main.py"
        original_content = main_py.read_text()
        modified_content = (
            original_content
            + "\n\ndef incremental_test_func():\n    return 'added in phase 3'\n"
        )
        main_py.write_text(modified_content)

        # ── Step 3: Service full re-index on fresh DB (reference) ──
        db_service_full = tmp_path / "db_service_full"
        db_service_full.mkdir()
        result_service_full = asyncio.run(
            index_via_service(
                work_dir,
                db_service_full,
                skip_embeddings=False,
                embedding_provider=provider,
            )
        )

        # ── Step 4: Native incremental re-index (same DB as step 1) ─
        result_rs_inc = index_with_rust(
            work_dir,
            db_initial,  # reuse the initial DB
            skip_embeddings=False,
            incremental=True,
        )

        # ── Step 5: Assert identical final chunk set ──────────
        # The native report.chunks_written counts only newly written chunks,
        # while the service result counts all chunks. Compare the actual DB content.
        assert_chunk_multiset_identical(
            result_service_full.chunk_tuples,
            result_rs_inc.chunk_tuples,
            label_a="service full",
            label_b="native incremental",
        )
        assert_embedding_multiset_identical(
            result_service_full.embedding_tuples,
            result_rs_inc.embedding_tuples,
            label_a="service full",
            label_b="native incremental",
        )

        # ── Step 6: Verify the native run was actually incremental ───────
        assert result_rs_inc.files_processed < result_service_full.files_processed, (
            f"Incremental should process fewer files: "
            f"native={result_rs_inc.files_processed} < service={result_service_full.files_processed}"
        )