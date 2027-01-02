"""Contract: generate_missing_embeddings uses targeted SQL, not full-table scans.

Issue #411 — on a 36K-chunk database, generate_missing_embeddings() called
get_all_chunks_with_metadata() up to three times (loading every chunk's full
source text and json.loads per row), blocking the asyncio event loop for
minutes and starving all concurrent MCP requests.

The contract: given a DuckDB with N chunks where some already have embeddings,
generate_missing_embeddings must:
  1. Embed exactly the chunks that lack embeddings (correctness).
  2. Never call get_all_chunks_with_metadata (performance regression guard).
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from tests.contracts.mock_embed import MockEmbeddingProvider

_TOTAL_CHUNKS = 20
_PRE_EMBEDDED = 12


def _seed_db(provider, create_embedding_table: bool = True):
    """Insert files, chunks, and partial embeddings into a fresh DuckDB."""
    provider.connection.execute(
        "INSERT INTO files (id, path, name, content_hash) "
        "VALUES (1, 'src/app.py', 'app.py', 'aaa')"
    )

    provider.connection.executemany(
        "INSERT INTO chunks "
        "(id, file_id, code, symbol, chunk_type, start_line, end_line) "
        "VALUES (?, 1, ?, ?, 'function', ?, ?)",
        [
            (cid, f"def func_{cid}(): pass", f"func_{cid}", cid, cid)
            for cid in range(1, _TOTAL_CHUNKS + 1)
        ],
    )

    if not create_embedding_table:
        return

    dims = MockEmbeddingProvider.dims
    provider._ensure_embedding_table_exists(dims)

    provider.connection.executemany(
        f"INSERT INTO embeddings_{dims} "
        "(chunk_id, provider, model, embedding, dims) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (
                cid,
                MockEmbeddingProvider.name,
                MockEmbeddingProvider.model,
                [float(cid) / 100.0] * dims,
                dims,
            )
            for cid in range(1, _PRE_EMBEDDED + 1)
        ],
    )


class TestMissingEmbeddingsTargetedQuery:
    """generate_missing_embeddings must find gaps via SQL, not full scans."""

    @pytest.mark.asyncio
    async def test_fresh_database_without_embedding_table_uses_targeted_query(
        self, tmp_path: Path
    ):
        """A new DuckDB still uses ID-only SQL when no embedding table exists."""
        pytest.importorskip("duckdb")
        from chunkhound.providers.database.duckdb_provider import DuckDBProvider
        from chunkhound.services.embedding_service import EmbeddingService

        provider = DuckDBProvider(
            db_path=tmp_path / "test.duckdb", base_directory=tmp_path
        )
        provider.connect()

        try:
            _seed_db(provider, create_embedding_table=False)
            service = EmbeddingService(
                database_provider=provider,
                embedding_provider=MockEmbeddingProvider(),
            )

            with (
                patch.object(
                    provider,
                    "get_all_chunks_with_metadata",
                    side_effect=AssertionError(
                        "fresh DuckDB must not load full chunk records"
                    ),
                ),
                patch.object(
                    provider, "execute_query", wraps=provider.execute_query
                ) as execute_query,
            ):
                result = await service.generate_missing_embeddings()

            assert result["status"] == "success", f"unexpected status: {result}"
            assert result["generated"] == _TOTAL_CHUNKS
            id_query = next(
                query
                for (query, *_), _ in execute_query.call_args_list
                if "SELECT c.id" in query and "FROM chunks c" in query
            )
            assert "JOIN files" not in id_query
        finally:
            provider.disconnect(skip_checkpoint=True)

    def test_duckdb_query_errors_are_not_retried_as_full_scans(self, tmp_path: Path):
        """A DuckDB error must surface rather than silently switching to a full scan."""
        pytest.importorskip("duckdb")
        from chunkhound.providers.database.duckdb_provider import DuckDBProvider
        from chunkhound.services.embedding_service import EmbeddingService

        provider = DuckDBProvider(
            db_path=tmp_path / "test.duckdb", base_directory=tmp_path
        )
        provider.connect()
        service = EmbeddingService(
            database_provider=provider,
            embedding_provider=MockEmbeddingProvider(),
        )

        try:
            with (
                patch.object(
                    service,
                    "_get_chunks_by_ids_sql",
                    side_effect=RuntimeError("DuckDB read failed"),
                ),
                patch.object(service, "_get_chunks_by_ids_fallback") as fallback,
            ):
                with pytest.raises(RuntimeError, match="DuckDB read failed"):
                    service._get_chunks_by_ids([1])
                fallback.assert_not_called()
        finally:
            provider.disconnect(skip_checkpoint=True)

    def test_embedding_catalog_errors_propagate(self, tmp_path: Path):
        """A failed catalog lookup must not masquerade as a fresh database."""
        pytest.importorskip("duckdb")
        from chunkhound.providers.database.duckdb_provider import DuckDBProvider
        from chunkhound.services.embedding_service import EmbeddingService

        provider = DuckDBProvider(
            db_path=tmp_path / "test.duckdb", base_directory=tmp_path
        )
        provider.connect()
        service = EmbeddingService(
            database_provider=provider,
            embedding_provider=MockEmbeddingProvider(),
        )

        try:
            with patch.object(
                provider, "execute_query", side_effect=RuntimeError("catalog failed")
            ):
                with pytest.raises(RuntimeError, match="catalog failed"):
                    service._get_all_embedding_tables()
        finally:
            provider.disconnect(skip_checkpoint=True)

    @pytest.mark.asyncio
    async def test_embeds_only_missing_chunks_without_full_scan(self, tmp_path: Path):
        pytest.importorskip("duckdb")
        from chunkhound.providers.database.duckdb_provider import DuckDBProvider
        from chunkhound.services.embedding_service import EmbeddingService

        db_path = tmp_path / "test.duckdb"
        provider = DuckDBProvider(db_path=db_path, base_directory=tmp_path)
        provider.connect()

        try:
            _seed_db(provider)

            mock_embed = MockEmbeddingProvider()
            service = EmbeddingService(
                database_provider=provider,
                embedding_provider=mock_embed,
            )

            with patch.object(
                provider,
                "get_all_chunks_with_metadata",
                side_effect=AssertionError(
                    "get_all_chunks_with_metadata must not be called — "
                    "use targeted SQL instead"
                ),
            ):
                result = await service.generate_missing_embeddings()

            assert result["status"] == "success", f"unexpected status: {result}"

            expected_missing = _TOTAL_CHUNKS - _PRE_EMBEDDED
            assert result["generated"] == expected_missing, (
                f"expected {expected_missing} embeddings, got {result['generated']}"
            )

            dims = mock_embed.dims
            rows = provider.execute_query(
                f"SELECT chunk_id FROM embeddings_{dims} "
                f"WHERE provider = ? AND model = ? ORDER BY chunk_id",
                [mock_embed.name, mock_embed.model],
            )
            embedded_ids = {row["chunk_id"] for row in rows}

            assert embedded_ids == set(range(1, _TOTAL_CHUNKS + 1)), (
                f"all {_TOTAL_CHUNKS} chunks should have embeddings; "
                f"got {sorted(embedded_ids)}"
            )

        finally:
            provider.disconnect(skip_checkpoint=True)

    @pytest.mark.asyncio
    async def test_returns_complete_when_all_embedded(self, tmp_path: Path):
        """No missing chunks → status 'complete', zero generated, no full scan."""
        pytest.importorskip("duckdb")
        from chunkhound.providers.database.duckdb_provider import DuckDBProvider
        from chunkhound.services.embedding_service import EmbeddingService

        db_path = tmp_path / "test.duckdb"
        provider = DuckDBProvider(db_path=db_path, base_directory=tmp_path)
        provider.connect()

        try:
            _seed_db(provider)

            mock_embed = MockEmbeddingProvider()
            dims = mock_embed.dims

            provider.connection.executemany(
                f"INSERT INTO embeddings_{dims} "
                "(chunk_id, provider, model, embedding, dims) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        cid,
                        mock_embed.name,
                        mock_embed.model,
                        [float(cid) / 100.0] * dims,
                        dims,
                    )
                    for cid in range(_PRE_EMBEDDED + 1, _TOTAL_CHUNKS + 1)
                ],
            )

            service = EmbeddingService(
                database_provider=provider,
                embedding_provider=mock_embed,
            )

            with patch.object(
                provider,
                "get_all_chunks_with_metadata",
                side_effect=AssertionError(
                    "get_all_chunks_with_metadata must not be called"
                ),
            ):
                result = await service.generate_missing_embeddings()

            assert result["status"] == "complete"
            assert result["generated"] == 0

        finally:
            provider.disconnect(skip_checkpoint=True)

    @pytest.mark.parametrize("exclude_pattern", ["vendor/*", "vendor/[l]ib.py"])
    @pytest.mark.asyncio
    async def test_exclude_patterns_filter_via_sql(
        self, tmp_path: Path, exclude_pattern: str
    ):
        """Exclusions match as in a scan, without loading chunk contents."""
        pytest.importorskip("duckdb")
        from chunkhound.providers.database.duckdb_provider import DuckDBProvider
        from chunkhound.services.embedding_service import EmbeddingService

        db_path = tmp_path / "test.duckdb"
        provider = DuckDBProvider(db_path=db_path, base_directory=tmp_path)
        provider.connect()

        try:
            provider.connection.execute(
                "INSERT INTO files (id, path, name, content_hash) VALUES "
                "(1, 'src/app.py', 'app.py', 'aaa'), "
                "(2, 'vendor/lib.py', 'lib.py', 'bbb')"
            )
            provider.connection.executemany(
                "INSERT INTO chunks "
                "(id, file_id, code, symbol, chunk_type, "
                "start_line, end_line) "
                "VALUES (?, ?, ?, ?, 'function', 1, 1)",
                [
                    (cid, fid, f"def f{cid}(): pass", f"f{cid}")
                    for cid, fid in [(1, 1), (2, 1), (3, 2), (4, 2)]
                ],
            )

            mock_embed = MockEmbeddingProvider()
            provider._ensure_embedding_table_exists(mock_embed.dims)
            service = EmbeddingService(
                database_provider=provider,
                embedding_provider=mock_embed,
            )

            count_missing = service.count_chunks_missing_embeddings
            assert await count_missing() == 4
            assert await count_missing([exclude_pattern]) == 2

            with patch.object(
                provider,
                "get_all_chunks_with_metadata",
                side_effect=AssertionError(
                    "get_all_chunks_with_metadata must not be called"
                ),
            ):
                result = await service.generate_missing_embeddings(
                    exclude_patterns=[exclude_pattern]
                )

            assert result["status"] == "success", f"unexpected result: {result}"
            assert result["generated"] == 2, (
                f"only src/app.py chunks should be embedded; got {result['generated']}"
            )

            dims = mock_embed.dims
            rows = provider.execute_query(
                f"SELECT chunk_id FROM embeddings_{dims} ORDER BY chunk_id",
                [],
            )
            embedded_ids = {row["chunk_id"] for row in rows}
            assert embedded_ids == {1, 2}, (
                "only chunk IDs 1,2 (src/app.py) should be "
                f"embedded; got {sorted(embedded_ids)}"
            )

        finally:
            provider.disconnect(skip_checkpoint=True)

    @pytest.mark.asyncio
    async def test_repair_result_separates_temporary_failures_from_rejections(
        self, tmp_path: Path
    ):
        """Proxies raise bare exceptions, so only the message tells them apart."""
        pytest.importorskip("duckdb")
        from chunkhound.providers.database.duckdb_provider import DuckDBProvider
        from chunkhound.services.embedding_service import EmbeddingService

        wrapped = RuntimeError("Embedding generation failed")
        wrapped.__cause__ = Exception("connection reset")
        temporary = [
            RuntimeError("request timeout"),
            RuntimeError("Request timed out."),
            RuntimeError("rate_limit"),
            RuntimeError("HTTP 503"),
            RuntimeError("Error code: 429 - slow down"),
            wrapped,
        ]
        rejections = [
            RuntimeError("HTTP 400: input rejected"),
            RuntimeError("expected 512 dimensions, got 500"),
        ]
        outcomes = iter([*temporary, *rejections])

        class _FailingProvider(MockEmbeddingProvider):
            def get_max_documents_per_batch(self) -> int:
                return 1

            def get_recommended_concurrency(self) -> int:
                return 1

            async def embed(self, texts: list[str]) -> list[list[float]]:
                raise next(outcomes)

        provider = DuckDBProvider(
            db_path=tmp_path / "test.duckdb", base_directory=tmp_path
        )
        provider.connect()
        try:
            provider.connection.execute(
                "INSERT INTO files (id, path, name, content_hash) "
                "VALUES (1, 'app.py', 'app.py', 'aaa')"
            )
            ids = list(range(1, len(temporary) + len(rejections) + 1))
            provider.connection.executemany(
                "INSERT INTO chunks "
                "(id, file_id, code, symbol, chunk_type, start_line, end_line) "
                "VALUES (?, 1, ?, ?, 'function', 1, 1)",
                [(cid, f"def f{cid}(): pass", f"f{cid}") for cid in ids],
            )
            result = await EmbeddingService(
                database_provider=provider, embedding_provider=_FailingProvider()
            ).generate_missing_embeddings()
        finally:
            provider.disconnect(skip_checkpoint=True)

        assert result["status"] == "partial"
        assert sorted(result["retryable"]) == ids[: len(temporary)]
        assert sorted(result["rejected"]) == ids[len(temporary) :]

    @pytest.mark.asyncio
    async def test_missing_count_covers_the_configured_target_only(
        self, tmp_path: Path
    ):
        """Coverage and repair agree on which chunks have no vector."""
        pytest.importorskip("duckdb")
        from chunkhound.providers.database.duckdb_provider import DuckDBProvider
        from chunkhound.services.embedding_service import EmbeddingService

        provider = DuckDBProvider(
            db_path=tmp_path / "test.duckdb", base_directory=tmp_path
        )
        provider.connect()

        try:
            _seed_db(provider)
            dims = MockEmbeddingProvider.dims
            # A vector from another model does not cover the configured target.
            provider.connection.execute(
                f"INSERT INTO embeddings_{dims} "
                "(chunk_id, provider, model, embedding, dims) "
                "VALUES (?, ?, 'other-model', ?, ?)",
                [_TOTAL_CHUNKS, MockEmbeddingProvider.name, [0.5] * dims, dims],
            )
            service = EmbeddingService(
                database_provider=provider,
                embedding_provider=MockEmbeddingProvider(),
            )

            missing = await service.count_chunks_missing_embeddings()
            assert missing == _TOTAL_CHUNKS - _PRE_EMBEDDED
            ids = service._get_chunk_ids_without_embeddings(
                MockEmbeddingProvider.name, MockEmbeddingProvider.model
            )
            assert missing == len(ids)
            assert (
                await EmbeddingService(
                    database_provider=provider, embedding_provider=None
                ).count_chunks_missing_embeddings()
                is None
            )
        finally:
            provider.disconnect(skip_checkpoint=True)
