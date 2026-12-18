"""Unit tests for VoyageAIEmbeddingProvider.

Covers rerank HTTP/SDK behavior, embed batching, retry logic, and output_dims
contracts for known Voyage models plus unknown/custom Voyage-compatible models.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import voyageai

from chunkhound.core.config.embedding_config import validate_rerank_configuration
from chunkhound.core.config.embedding_factory import EmbeddingProviderFactory
from chunkhound.core.exceptions.embedding import (
    EmbeddingConfigurationError,
    EmbeddingDimensionError,
)
from chunkhound.providers.embeddings.voyageai_provider import (
    _CATEGORY_BACKOFFS,
    VoyageAIEmbeddingProvider,
    _classify_voyageai_error,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeEmbedResult:
    def __init__(self, embeddings: list[list[float]], total_tokens: int = 1):
        self.embeddings = embeddings
        self.total_tokens = total_tokens


def _make_mock_client(*, params: dict[str, object] | None = None) -> MagicMock:
    """Return a fake VoyageAI SDK client with controllable internal params."""
    mock_client = MagicMock()
    mock_client._params = {} if params is None else dict(params)
    return mock_client


def _make_provider(**kwargs) -> VoyageAIEmbeddingProvider:
    """Return a VoyageAIEmbeddingProvider with the SDK client mocked out."""
    mock_client = _make_mock_client()
    with patch.object(voyageai, "Client", return_value=mock_client):
        return VoyageAIEmbeddingProvider(**kwargs)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def provider_official():
    return _make_provider(api_key="test-key")


@pytest.fixture
def provider_custom():
    return _make_provider(api_key="test-key", base_url="http://localhost:1234")


@pytest.fixture
def provider_with_rerank_url():
    return _make_provider(
        api_key="test-key",
        base_url="http://localhost:1234",
        rerank_url="http://localhost:8001/rerank",
        rerank_format="auto",
    )


# ===========================================================================
# 1. supports_reranking
# ===========================================================================


# ===========================================================================
# 0. is_available
# ===========================================================================


class TestIsAvailable:
    def test_is_available_with_api_key(self):
        p = _make_provider(api_key="test-key")
        assert p.is_available() is True

    def test_is_available_keyless_azure_ml(self):
        """Azure ML deployments have no API key but a base_url — must be available."""
        p = _make_provider(
            base_url="https://az-endpoint.westus3.inference.ml.azure.com"
        )
        assert p.is_available() is True

    def test_is_available_no_config(self):
        p = _make_provider()
        assert p.is_available() is False


# ===========================================================================
# 0b. validate_rerank_configuration
# ===========================================================================


class TestValidateRerankConfiguration:
    def test_validate_rerank_cohere_without_model_voyageai_http(self):
        """VoyageAI + HTTP rerank_url + cohere format + no model → should raise."""
        with pytest.raises(ValueError):
            validate_rerank_configuration(
                provider="voyageai",
                rerank_format="cohere",
                rerank_model=None,
                rerank_url="https://my-reranker.example.com/rerank",
                base_url=None,
            )

    def test_validate_rerank_voyageai_sdk_no_url_skips_validation(self):
        """VoyageAI with no rerank_url → SDK path, no error even without model."""
        validate_rerank_configuration(
            provider="voyageai",
            rerank_format="cohere",
            rerank_model=None,
            rerank_url=None,
            base_url=None,
        )


class TestSupportsReranking:
    def test_official_api_with_rerank_model_is_true(self, provider_official):
        assert provider_official.supports_reranking() is True

    def test_official_api_without_rerank_model_is_false(self):
        p = _make_provider(api_key="test-key", rerank_model=None)
        assert p.supports_reranking() is False

    def test_custom_endpoint_without_rerank_url_is_false(self, provider_custom):
        assert provider_custom.supports_reranking() is False

    def test_custom_endpoint_with_rerank_url_is_true(self, provider_with_rerank_url):
        assert provider_with_rerank_url.supports_reranking() is True

    def test_http_cohere_without_rerank_model_is_false(self):
        p = _make_provider(
            api_key="test-key",
            rerank_url="http://localhost:8001/rerank",
            rerank_format="cohere",
            rerank_model=None,
        )
        assert p.supports_reranking() is False


# ===========================================================================
# 2. Semaphore initialisation
# ===========================================================================


class TestSemaphoreInit:
    def test_custom_endpoint_defaults_to_one(self, provider_custom):
        assert provider_custom._embed_semaphore._value == 1

    def test_official_api_defaults_to_recommended_concurrency(self, provider_official):
        assert (
            provider_official._embed_semaphore._value
            == VoyageAIEmbeddingProvider.RECOMMENDED_CONCURRENCY
        )

    @pytest.mark.parametrize(
        "base_url",
        [
            "https://api.voyageai.com",
            "https://api.voyageai.com/v1",
            "https://api.voyageai.com/v1/",
        ],
    )
    def test_explicit_official_base_url_keeps_recommended_concurrency(
        self, base_url: str
    ):
        """Regression: explicit official base_url must not drop concurrency to 1."""
        p = _make_provider(
            api_key="test-key",
            base_url=base_url,
        )
        assert (
            p._embed_semaphore._value
            == VoyageAIEmbeddingProvider.RECOMMENDED_CONCURRENCY
        )

    def test_explicit_max_concurrent_batches_honoured(self):
        p = _make_provider(api_key="test-key", max_concurrent_batches=5)
        assert p._embed_semaphore._value == 5

    def test_explicit_override_beats_base_url_default(self):
        p = _make_provider(
            api_key="test-key",
            base_url="http://localhost:1234",
            max_concurrent_batches=3,
        )
        assert p._embed_semaphore._value == 3


class TestClientBaseUrlParams:
    def test_explicit_official_base_url_uses_modern_sdk_param(self):
        """Regression: official base_url must stay out of request JSON on new SDKs."""
        mock_client = _make_mock_client(params={"base_url": None})
        with patch.object(voyageai, "Client", return_value=mock_client):
            VoyageAIEmbeddingProvider(
                api_key="test-key",
                base_url="https://api.voyageai.com/v1",
            )

        assert mock_client._params["base_url"] == "https://api.voyageai.com/v1"
        assert "api_base" not in mock_client._params

    def test_explicit_official_base_url_falls_back_to_legacy_sdk_param(self):
        mock_client = _make_mock_client(params={})
        with patch.object(voyageai, "Client", return_value=mock_client):
            VoyageAIEmbeddingProvider(
                api_key="test-key",
                base_url="https://api.voyageai.com/v1",
            )

        assert mock_client._params["api_base"] == "https://api.voyageai.com/v1"
        assert "base_url" not in mock_client._params


# ===========================================================================
# 3. estimate_tokens
# ===========================================================================


class TestEstimateTokens:
    def test_empty_string_returns_zero(self, provider_official):
        assert provider_official.estimate_tokens("") == 0

    def test_short_text(self, provider_official):
        # "abc" → len=3, 3 // 3 = 1 → max(1, 1) = 1
        assert provider_official.estimate_tokens("abc") == 1

    def test_longer_text(self, provider_official):
        text = "a" * 300  # 300 chars / 3 = 100 tokens
        assert provider_official.estimate_tokens(text) == 100

    def test_minimum_is_one_for_single_char(self, provider_official):
        # Single char: 1 // 3 = 0 → max(1, 0) = 1
        assert provider_official.estimate_tokens("x") == 1


# ===========================================================================
# 4. _build_rerank_payload
# ===========================================================================


class TestBuildRerankPayload:
    def _provider(self, fmt, model=None):
        return _make_provider(
            api_key="test-key",
            rerank_url="http://localhost:8001/rerank",
            rerank_format=fmt,
            rerank_model=model,
        )

    def test_tei_format(self):
        p = self._provider("tei")
        payload = p._build_rerank_payload("my query", ["doc1", "doc2"], top_k=None)
        assert payload == {"query": "my query", "texts": ["doc1", "doc2"]}

    def test_tei_format_ignores_top_k(self):
        p = self._provider("tei")
        payload = p._build_rerank_payload("q", ["d1"], top_k=5)
        assert "top_n" not in payload
        assert payload["texts"] == ["d1"]

    def test_cohere_format_with_model_no_top_k(self):
        p = self._provider("cohere", model="my-reranker")
        payload = p._build_rerank_payload("q", ["d1", "d2"], top_k=None)
        assert payload == {
            "query": "q",
            "documents": ["d1", "d2"],
            "model": "my-reranker",
        }
        assert "top_n" not in payload

    def test_cohere_format_with_model_and_top_k(self):
        p = self._provider("cohere", model="my-reranker")
        payload = p._build_rerank_payload("q", ["d1", "d2"], top_k=1)
        assert payload["top_n"] == 1
        assert payload["model"] == "my-reranker"

    def test_cohere_format_without_model_omits_model_key(self):
        p = self._provider("cohere")
        payload = p._build_rerank_payload("q", ["d"], top_k=None)
        assert "model" not in payload
        assert "documents" in payload

    def test_auto_with_model_uses_cohere_style(self):
        p = self._provider("auto", model="my-reranker")
        payload = p._build_rerank_payload("q", ["d1"], top_k=None)
        assert "documents" in payload
        assert payload["model"] == "my-reranker"
        assert "texts" not in payload

    def test_auto_with_model_and_top_k(self):
        p = self._provider("auto", model="my-reranker")
        payload = p._build_rerank_payload("q", ["d1"], top_k=3)
        assert payload["top_n"] == 3

    def test_auto_without_model_uses_tei_style(self):
        p = self._provider("auto", model=None)
        payload = p._build_rerank_payload("q", ["d1", "d2"], top_k=None)
        assert "texts" in payload
        assert "documents" not in payload
        assert "model" not in payload

    def test_voyage_format_with_model_and_top_k(self):
        """Voyage-native format sends top_k (not Cohere's top_n) plus the model."""
        p = self._provider("voyage", model="rerank-2.5")
        payload = p._build_rerank_payload("q", ["d1", "d2"], top_k=1)
        assert payload == {
            "query": "q",
            "documents": ["d1", "d2"],
            "model": "rerank-2.5",
            "top_k": 1,
        }
        assert "top_n" not in payload

    def test_voyage_format_with_model_no_top_k(self):
        """Voyage-native format omits top_k when it is not requested."""
        p = self._provider("voyage", model="rerank-2.5")
        payload = p._build_rerank_payload("q", ["d1"], top_k=None)
        assert payload == {"query": "q", "documents": ["d1"], "model": "rerank-2.5"}
        assert "top_k" not in payload
        assert "top_n" not in payload

    def test_unknown_format_with_model_falls_back_to_cohere_style(self):
        """An unrecognised format string keeps auto's Cohere-style behaviour."""
        p = self._provider("Cohere", model="my-reranker")
        payload = p._build_rerank_payload("q", ["d1"], top_k=2)
        assert payload == {
            "query": "q",
            "documents": ["d1"],
            "model": "my-reranker",
            "top_n": 2,
        }

    def test_unknown_format_without_model_falls_back_to_tei_style(self):
        """An unrecognised format string with no model still probes TEI-style."""
        p = self._provider("Cohere")
        payload = p._build_rerank_payload("q", ["d1"], top_k=2)
        assert payload == {"query": "q", "texts": ["d1"]}


# ===========================================================================
# 5. _parse_rerank_response (sync method)
# ===========================================================================


class TestParseRerankResponse:
    @pytest.fixture
    def p(self, provider_with_rerank_url):
        return provider_with_rerank_url

    def test_missing_results_key_raises(self, p):
        with pytest.raises(ValueError, match="missing 'results'"):
            p._parse_rerank_response({"status": "ok"}, num_documents=2)

    def test_cohere_relevance_score_field(self, p):
        data = {
            "results": [
                {"index": 0, "relevance_score": 0.9},
                {"index": 1, "relevance_score": 0.4},
            ]
        }
        results = p._parse_rerank_response(data, num_documents=2)
        assert len(results) == 2
        assert results[0].index == 0
        assert results[0].score == pytest.approx(0.9)

    def test_tei_score_field(self, p):
        data = {
            "results": [
                {"index": 1, "score": 0.7},
                {"index": 0, "score": 0.3},
            ]
        }
        results = p._parse_rerank_response(data, num_documents=2)
        # Sorted descending: index 1 first
        assert results[0].index == 1
        assert results[1].index == 0

    def test_sorted_descending(self, p):
        data = {
            "results": [
                {"index": 0, "score": 0.1},
                {"index": 1, "score": 0.9},
                {"index": 2, "score": 0.5},
            ]
        }
        results = p._parse_rerank_response(data, num_documents=3)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_missing_index_skipped(self, p):
        data = {"results": [{"score": 0.8}, {"index": 1, "score": 0.5}]}
        results = p._parse_rerank_response(data, num_documents=2)
        assert len(results) == 1
        assert results[0].index == 1

    def test_missing_score_skipped(self, p):
        data = {"results": [{"index": 0}, {"index": 1, "score": 0.5}]}
        results = p._parse_rerank_response(data, num_documents=2)
        assert len(results) == 1
        assert results[0].index == 1

    def test_out_of_range_index_skipped(self, p):
        data = {
            "results": [
                {"index": 0, "score": 0.9},
                {"index": 5, "score": 0.8},  # out of range (only 3 docs)
            ]
        }
        results = p._parse_rerank_response(data, num_documents=3)
        assert len(results) == 1
        assert results[0].index == 0

    def test_negative_index_skipped(self, p):
        data = {"results": [{"index": -1, "score": 0.9}, {"index": 0, "score": 0.5}]}
        results = p._parse_rerank_response(data, num_documents=2)
        assert len(results) == 1
        assert results[0].index == 0

    def test_empty_results_list(self, p):
        assert p._parse_rerank_response({"results": []}, num_documents=3) == []

    def test_relevance_score_takes_precedence_over_score(self, p):
        # Both fields present — relevance_score wins (Cohere-style)
        data = {"results": [{"index": 0, "relevance_score": 0.95, "score": 0.1}]}
        results = p._parse_rerank_response(data, num_documents=1)
        assert results[0].score == pytest.approx(0.95)

    def test_relevance_score_zero_not_dropped(self, p):
        # relevance_score = 0.0 is falsy — must NOT fall through to "score" field
        data = {"results": [{"index": 0, "relevance_score": 0.0, "score": 0.9}]}
        results = p._parse_rerank_response(data, num_documents=1)
        assert len(results) == 1
        assert results[0].score == pytest.approx(0.0)

    def test_non_dict_items_skipped(self, p):
        """Test that non-dict items in results array are skipped."""
        data = {
            "results": [
                {"index": 0, "relevance_score": 0.9},
                "garbage",
                None,
                42,
            ]
        }
        results = p._parse_rerank_response(data, num_documents=1)
        assert len(results) == 1
        assert results[0].index == 0
        assert results[0].score == pytest.approx(0.9)

    def test_voyage_data_field_treated_as_results(self, p):
        """Voyage-native endpoints return the ranking under 'data', not 'results'."""
        data = {
            "data": [
                {"index": 0, "relevance_score": 0.9},
                {"index": 1, "relevance_score": 0.4},
            ]
        }
        results = p._parse_rerank_response(data, num_documents=2)
        assert len(results) == 2
        assert results[0].index == 0
        assert results[0].score == pytest.approx(0.9)

    def test_results_key_takes_precedence_over_data(self, p):
        """When both keys are present, canonical 'results' wins over 'data'."""
        data = {
            "results": [{"index": 0, "score": 0.9}],
            "data": [{"index": 1, "score": 0.1}],
        }
        results = p._parse_rerank_response(data, num_documents=2)
        assert len(results) == 1
        assert results[0].index == 0


# ===========================================================================
# 6. _rerank_http_batch — mocked httpx
# ===========================================================================


def _mock_http_client(json_data, status_code=200):
    mock_resp = MagicMock()
    mock_resp.json.return_value = json_data
    mock_resp.raise_for_status = MagicMock()
    mock_resp.status_code = status_code

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    return mock_client


class TestRerankHttpBatch:
    @pytest.mark.asyncio
    async def test_bare_array_response_normalised(self, provider_with_rerank_url):
        """TEI servers return bare lists; provider must wrap to {"results": [...]}."""
        mock_client = _mock_http_client(
            [
                {"index": 1, "score": 0.8},
                {"index": 0, "score": 0.3},
            ]
        )

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            results = await provider_with_rerank_url._rerank_http_batch(
                "query", ["doc0", "doc1"], top_k=None
            )

        assert len(results) == 2
        assert results[0].index == 1  # sorted descending by score
        assert results[0].score == pytest.approx(0.8)

    @pytest.mark.asyncio
    async def test_error_key_in_response_raises(self, provider_with_rerank_url):
        mock_client = _mock_http_client({"error": "model not found"})

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            with pytest.raises(ValueError, match="Rerank service error"):
                await provider_with_rerank_url._rerank_http_batch(
                    "q", ["doc"], top_k=None
                )

    @pytest.mark.asyncio
    async def test_authorization_header_sent_when_api_key_set(
        self, provider_with_rerank_url
    ):
        mock_client = _mock_http_client({"results": [{"index": 0, "score": 0.5}]})

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            await provider_with_rerank_url._rerank_http_batch("q", ["doc"], top_k=None)

        _, kwargs = mock_client.post.call_args
        assert "Authorization" in kwargs.get("headers", {})
        assert kwargs["headers"]["Authorization"] == "Bearer test-key"

    @pytest.mark.asyncio
    async def test_no_authorization_header_when_no_api_key(self):
        p = _make_provider(
            base_url="http://localhost:1234",
            rerank_url="http://localhost:8001/rerank",
            rerank_format="tei",
        )
        assert p._api_key is None

        mock_client = _mock_http_client({"results": [{"index": 0, "score": 0.5}]})

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.httpx.AsyncClient",
            return_value=mock_client,
        ):
            await p._rerank_http_batch("q", ["doc"], top_k=None)

        _, kwargs = mock_client.post.call_args
        assert "Authorization" not in kwargs.get("headers", {})


# ===========================================================================
# 7. _rerank_via_http — multi-batch aggregation
# ===========================================================================


class TestRerankViaHttpBatching:
    @pytest.mark.asyncio
    async def test_single_batch_no_splitting(self, provider_with_rerank_url):
        from chunkhound.interfaces.embedding_provider import RerankResult

        docs = ["a", "b", "c"]

        async def fake_batch(query, documents, top_k):
            return [
                RerankResult(index=2, score=0.9),
                RerankResult(index=0, score=0.6),
                RerankResult(index=1, score=0.3),
            ]

        provider_with_rerank_url._rerank_http_batch = fake_batch

        results = await provider_with_rerank_url.rerank("q", docs, top_k=2)
        assert len(results) == 2
        assert results[0].index == 2

    @pytest.mark.asyncio
    async def test_multi_batch_index_remapped(self, provider_with_rerank_url):
        from chunkhound.interfaces.embedding_provider import RerankResult

        provider_with_rerank_url._rerank_batch_size = 2
        call_log: list[int] = []

        async def fake_batch(query, documents, top_k):
            call_log.append(len(documents))
            return [
                RerankResult(index=i, score=0.9 - i * 0.1)
                for i in range(len(documents))
            ]

        provider_with_rerank_url._rerank_http_batch = fake_batch

        docs = ["d0", "d1", "d2", "d3"]
        results = await provider_with_rerank_url.rerank("q", docs, top_k=None)

        assert call_log == [2, 2]
        all_indices = {r.index for r in results}
        assert all_indices == {0, 1, 2, 3}

    @pytest.mark.asyncio
    async def test_multi_batch_top_k_applied_after_merge(
        self, provider_with_rerank_url
    ):
        from chunkhound.interfaces.embedding_provider import RerankResult

        provider_with_rerank_url._rerank_batch_size = 2

        async def fake_batch(query, documents, top_k):
            return [
                RerankResult(index=i, score=float(i)) for i in range(len(documents))
            ]

        provider_with_rerank_url._rerank_http_batch = fake_batch

        results = await provider_with_rerank_url.rerank(
            "q", ["d0", "d1", "d2", "d3"], top_k=2
        )
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_multi_batch_sorted_descending(self, provider_with_rerank_url):
        from chunkhound.interfaces.embedding_provider import RerankResult

        provider_with_rerank_url._rerank_batch_size = 2

        async def fake_batch(query, documents, top_k):
            return [
                RerankResult(index=i, score=float(i) * 0.1)
                for i in range(len(documents))
            ]

        provider_with_rerank_url._rerank_http_batch = fake_batch

        results = await provider_with_rerank_url.rerank(
            "q", ["d0", "d1", "d2", "d3"], top_k=None
        )
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)


# ===========================================================================
# 8. embed() sub-batching
# ===========================================================================


class TestVoyageOutputDimsRuntimeBehavior:
    def test_client_side_truncation_without_output_dims_fails_at_init(self):
        with pytest.raises(
            EmbeddingConfigurationError,
            match="output_dims is not set",
        ):
            _make_provider(
                api_key="test-key",
                model="acme-voyage-compatible",
                client_side_truncation=True,
            )

    @pytest.mark.asyncio
    async def test_unknown_model_without_output_dims_discovers_runtime_native_dims(
        self,
    ):
        p = _make_provider(
            api_key="test-key",
            model="acme-voyage-compatible",
        )
        p._client.embed = MagicMock(
            return_value=_FakeEmbedResult([[0.1, 0.2, 0.3]], total_tokens=3)
        )

        assert p.dims == 1024
        assert p.native_dims == 1024

        result = await p.embed(["hello"])

        assert len(result[0]) == 3
        assert p.dims == 3
        assert p.native_dims == 3
        _, kwargs = p._client.embed.call_args
        assert "output_dimension" not in kwargs

    @pytest.mark.asyncio
    async def test_unknown_model_without_output_dims_rejects_mismatch_after_discovery(
        self,
    ):
        p = _make_provider(
            api_key="test-key",
            model="acme-voyage-compatible",
        )
        p._client.embed = MagicMock(
            side_effect=[
                _FakeEmbedResult([[0.1, 0.2, 0.3]], total_tokens=3),
                _FakeEmbedResult([[0.1, 0.2]], total_tokens=3),
            ]
        )

        await p.embed(["hello"])

        with pytest.raises(EmbeddingDimensionError, match="dimension mismatch: got 2, expected 3"):
            await p.embed(["hello again"])

    @pytest.mark.asyncio
    async def test_known_matryoshka_model_sends_output_dimension_param(self):
        p = _make_provider(
            api_key="test-key",
            model="voyage-3.5",
            output_dims=512,
        )
        p._client.embed = MagicMock(
            return_value=_FakeEmbedResult([[0.1] * 512], total_tokens=3)
        )

        result = await p.embed(["hello"])

        assert len(result[0]) == 512
        _, kwargs = p._client.embed.call_args
        assert kwargs["output_dimension"] == 512

    @pytest.mark.asyncio
    async def test_client_side_truncation_omits_output_dimension_and_normalizes(self):
        p = _make_provider(
            api_key="test-key",
            model="voyage-3.5",
            output_dims=256,
            client_side_truncation=True,
        )
        full_vector = [3.0, 4.0] + [0.0] * 2046
        p._client.embed = MagicMock(
            return_value=_FakeEmbedResult([full_vector], total_tokens=3)
        )

        result = await p.embed(["hello"])

        _, kwargs = p._client.embed.call_args
        assert "output_dimension" not in kwargs
        assert len(result[0]) == 256
        assert result[0][0] == pytest.approx(0.6)
        assert result[0][1] == pytest.approx(0.8)
        assert math.sqrt(sum(x * x for x in result[0])) == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_unknown_model_server_side_truncation_sends_output_dimension(self):
        p = _make_provider(
            api_key="test-key",
            model="acme-voyage-compatible",
            output_dims=2,
        )
        p._client.embed = MagicMock(
            return_value=_FakeEmbedResult([[0.1, 0.2]], total_tokens=3)
        )

        result = await p.embed(["hello"])

        assert len(result[0]) == 2
        _, kwargs = p._client.embed.call_args
        assert kwargs["output_dimension"] == 2
        assert p.dims == 2
        assert p._discovered_native_dims is None
        assert p.native_dims == 1024  # fallback, not truncated dims

    @pytest.mark.asyncio
    async def test_unknown_model_client_side_truncation_uses_runtime_dims(self):
        p = _make_provider(
            api_key="test-key",
            model="acme-voyage-compatible",
            output_dims=2,
            client_side_truncation=True,
        )
        p._client.embed = MagicMock(
            return_value=_FakeEmbedResult([[3.0, 4.0, 5.0]], total_tokens=3)
        )

        assert p.supported_dimensions == []
        result = await p.embed(["hello"])

        assert len(result[0]) == 2
        assert p.native_dims == 3
        assert p.dims == 2
        assert list(p.supported_dimensions) == [1, 2, 3]
        assert math.sqrt(sum(x * x for x in result[0])) == pytest.approx(1.0)

    @pytest.mark.asyncio
    async def test_embedding_dimension_error_propagates_without_retry(self):
        """EmbeddingDimensionError must propagate immediately, not retry."""
        p = _make_provider(
            api_key="test-key", model="voyage-3", retry_attempts=3
        )
        p._client.embed = MagicMock(
            side_effect=EmbeddingDimensionError(
                "dimension mismatch: got 2, expected 3"
            )
        )

        with pytest.raises(EmbeddingDimensionError, match="dimension mismatch"):
            await p.embed(["hello"])

        # Must fail on first attempt, not retry 3 times
        assert p._client.embed.call_count == 1

    @pytest.mark.asyncio
    async def test_embedding_configuration_error_propagates_without_retry(self):
        """EmbeddingConfigurationError must propagate immediately, not retry."""
        p = _make_provider(
            api_key="test-key", model="voyage-3", retry_attempts=3
        )
        p._client.embed = MagicMock(
            side_effect=EmbeddingConfigurationError(
                "output_dims 999 not in supported dimensions"
            )
        )

        with pytest.raises(
            EmbeddingConfigurationError, match="not in supported dimensions"
        ):
            await p.embed(["hello"])

        assert p._client.embed.call_count == 1


class TestEmbedSubBatching:
    @pytest.mark.asyncio
    async def test_single_call_when_within_batch_size(self, provider_official):
        provider_official._embed_single_batch = AsyncMock(return_value=[[0.1, 0.2]])
        result = await provider_official.embed(["hello"])
        provider_official._embed_single_batch.assert_called_once()
        assert result == [[0.1, 0.2]]

    @pytest.mark.asyncio
    async def test_sub_batching_splits_correctly(self):
        p = _make_provider(api_key="test-key", batch_size=2)
        call_sizes: list[int] = []

        async def fake_single_batch(texts, input_type):
            call_sizes.append(len(texts))
            return [[float(i)] for i in range(len(texts))]

        p._embed_single_batch = fake_single_batch

        result = await p.embed(["a", "b", "c", "d", "e"])

        assert call_sizes == [2, 2, 1]
        assert len(result) == 5

    @pytest.mark.asyncio
    async def test_sub_batching_preserves_order(self):
        p = _make_provider(api_key="test-key", batch_size=2)

        async def fake_single_batch(texts, input_type):
            return [[float(ord(t[0]))] for t in texts]

        p._embed_single_batch = fake_single_batch

        result = await p.embed(["a", "b", "c"])
        assert result[0] == [float(ord("a"))]
        assert result[1] == [float(ord("b"))]
        assert result[2] == [float(ord("c"))]

    @pytest.mark.asyncio
    async def test_empty_input_returns_empty(self, provider_official):
        result = await provider_official.embed([])
        assert result == []


# ===========================================================================
# 9. embed_batch() token-budget splitting
# ===========================================================================


class TestEmbedBatchTokenBudget:
    @pytest.mark.asyncio
    async def test_count_based_flush(self):
        p = _make_provider(api_key="test-key", batch_size=2)
        batches_sent: list[list[str]] = []

        async def fake_embed(texts):
            batches_sent.append(list(texts))
            return [[0.1] for _ in texts]

        p.embed = fake_embed

        await p.embed_batch(["a", "b", "c", "d"], batch_size=2)

        assert batches_sent == [["a", "b"], ["c", "d"]]

    @pytest.mark.asyncio
    async def test_token_budget_flush(self):
        p = _make_provider(api_key="test-key")
        p._model_config = dict(p._model_config)
        p._model_config["max_tokens_per_batch"] = 4  # forces flush every 4 tokens

        batches_sent: list[list[str]] = []

        async def fake_embed(texts):
            batches_sent.append(list(texts))
            return [[0.1] for _ in texts]

        p.embed = fake_embed

        # Each "abc" = 3 chars → 1 token; "aaaaaa" = 6 chars → 2 tokens
        # Budget=4: [abc(1), abc(1), abc(1), abc(1)] → flush → next batch
        texts = ["abc"] * 6  # 6 texts × 1 token each
        await p.embed_batch(texts, batch_size=100)

        assert len(batches_sent) >= 2
        assert sum(len(b) for b in batches_sent) == 6

    @pytest.mark.asyncio
    async def test_empty_input_returns_empty(self, provider_official):
        result = await provider_official.embed_batch([])
        assert result == []


# ===========================================================================
# 10. HTTP 408 / upstream-timeout retry logic
# ===========================================================================


class TestUpstreamTimeoutRetry:
    """Test retry logic inside _embed_single_batch_locked by patching asyncio.to_thread."""

    @pytest.mark.asyncio
    async def test_408_in_error_string_retried(self):
        p = _make_provider(api_key="test-key", retry_attempts=2, retry_delay=0.0)
        call_count = 0

        def fake_to_thread(fn, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("HTTP 408 upstream request timeout")

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.asyncio.to_thread",
            side_effect=fake_to_thread,
        ):
            with patch(
                "chunkhound.providers.embeddings.voyageai_provider.asyncio.sleep",
                new_callable=AsyncMock,
            ) as mock_sleep:
                with pytest.raises(RuntimeError):
                    await p._embed_single_batch_locked(["text"], "document")

        assert call_count == 2
        # Upstream timeout backoff: base_delay=10.0, attempt=0 → 10.0 * 2^0 = 10.0
        assert mock_sleep.call_args_list[0].args[0] == pytest.approx(10.0)

    @pytest.mark.asyncio
    async def test_upstream_timeout_phrase_retried(self):
        p = _make_provider(api_key="test-key", retry_attempts=2, retry_delay=0.0)
        call_count = 0

        def fake_to_thread(fn, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("Upstream Request Timeout from proxy")

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.asyncio.to_thread",
            side_effect=fake_to_thread,
        ):
            with patch(
                "chunkhound.providers.embeddings.voyageai_provider.asyncio.sleep",
                new_callable=AsyncMock,
            ):
                with pytest.raises(RuntimeError):
                    await p._embed_single_batch_locked(["text"], "document")

        assert call_count == 2

    @pytest.mark.asyncio
    async def test_non_retryable_error_fails_immediately(self):
        p = _make_provider(api_key="test-key", retry_attempts=3, retry_delay=0.0)
        call_count = 0

        def fake_to_thread(fn, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise ValueError("bad input")

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.asyncio.to_thread",
            side_effect=fake_to_thread,
        ):
            with pytest.raises(RuntimeError, match="Embedding generation failed"):
                await p._embed_single_batch_locked(["text"], "document")

        assert call_count == 1


# ===========================================================================
# 10b. Error classifier (shared between embed and rerank retry loops)
# ===========================================================================


# Stand-ins for VoyageAI SDK exception classes. The classifier matches on
# ``type(e).__name__`` so the names here are what's significant, not the
# inheritance graph.
class _FakeRateLimitError(Exception):
    pass


class _FakeTryAgainError(Exception):
    pass


class _FakeServerError(Exception):
    pass


class _FakeServiceUnavailableError(Exception):
    pass


class _FakeAPIConnectionError(Exception):
    pass


class _FakeRemoteDisconnectedError(Exception):
    pass


class _FakeTimeoutError(Exception):
    pass


class TestErrorClassifier:
    @pytest.mark.parametrize(
        "exc",
        [
            _FakeRateLimitError("429"),
            _FakeTryAgainError("retry me"),
            _FakeServerError("500"),
            _FakeServiceUnavailableError("503"),
            RuntimeError("rate limit exceeded for tier 1"),
            RuntimeError("Voyage rate limit hit"),
        ],
    )
    def test_rate_limit_category(self, exc):
        assert _classify_voyageai_error(exc) == "rate_limit"

    @pytest.mark.parametrize(
        "exc",
        [
            RuntimeError("HTTP 408 upstream request timeout"),
            RuntimeError("Upstream Request Timeout"),
            RuntimeError("upstream request timeout from proxy"),
            RuntimeError("status 408 returned"),
        ],
    )
    def test_upstream_timeout_category(self, exc):
        assert _classify_voyageai_error(exc) == "upstream_timeout"

    @pytest.mark.parametrize(
        "exc",
        [
            _FakeAPIConnectionError("dns lookup failed"),
            ConnectionError("refused"),
            _FakeRemoteDisconnectedError("conn closed"),
            _FakeTimeoutError("socket timeout"),
        ],
    )
    def test_network_category(self, exc):
        assert _classify_voyageai_error(exc) == "network"

    @pytest.mark.parametrize(
        "exc",
        [
            ValueError("bad input"),
            TypeError("wrong arg shape"),
            KeyError("missing field"),
            RuntimeError("authentication failed"),
        ],
    )
    def test_non_retryable_returns_none(self, exc):
        assert _classify_voyageai_error(exc) is None

    def test_rate_limit_takes_precedence_over_network_keywords(self):
        # A RateLimitError whose message also contains a connection-keyword
        # must classify as rate_limit, not network — order matters because
        # rate-limited requests should back off longer than connection drops.
        exc = _FakeRateLimitError("rate limit; connection reset by peer")
        assert _classify_voyageai_error(exc) == "rate_limit"

    def test_rate_limit_message_takes_precedence_over_408(self):
        # If a generic RuntimeError carries both 'rate limit' and '408',
        # rate_limit wins (longer backoff is the safer choice).
        exc = RuntimeError("HTTP 408 rate limit applied")
        assert _classify_voyageai_error(exc) == "rate_limit"


class TestCategoryBackoffs:
    def test_rate_limit_backoff_is_30s(self):
        assert _CATEGORY_BACKOFFS["rate_limit"] == pytest.approx(30.0)

    def test_upstream_timeout_backoff_is_10s(self):
        assert _CATEGORY_BACKOFFS["upstream_timeout"] == pytest.approx(10.0)

    def test_network_has_no_entry_so_caller_uses_self_retry_delay(self):
        # The retry loops use ``_CATEGORY_BACKOFFS.get(category, self._retry_delay)``
        # so 'network' intentionally has no entry — the per-instance retry_delay
        # drives generic connection retries.
        assert "network" not in _CATEGORY_BACKOFFS


# ===========================================================================
# 10c. Rerank SDK path retry behavior (must match embed path)
# ===========================================================================


class TestRerankSdkRetry:
    """Rerank path goes through the same shared classifier as embed —
    these tests pin the rerank-specific retry behavior so future drift is
    caught by a failing test, not a production stack trace."""

    @pytest.mark.asyncio
    async def test_missing_rerank_model_fails_fast(self):
        p = _make_provider(api_key="test-key", rerank_model=None)

        with pytest.raises(RuntimeError, match="requires rerank_model"):
            await p._rerank_via_sdk("q", ["d1"], top_k=None)

    @pytest.mark.asyncio
    async def test_missing_rerank_model_fails_fast_through_public_api(self):
        p = _make_provider(api_key="test-key", rerank_model=None)

        with pytest.raises(RuntimeError, match="requires rerank_model"):
            await p.rerank("q", ["d1"], top_k=None)

    @pytest.mark.asyncio
    async def test_rate_limit_error_retried_with_30s_base_delay(self):
        p = _make_provider(api_key="test-key", retry_attempts=2, retry_delay=0.0)
        call_count = 0

        def fake_to_thread(fn, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise _FakeRateLimitError("429 rate limit")

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.asyncio.to_thread",
            side_effect=fake_to_thread,
        ):
            with patch(
                "chunkhound.providers.embeddings.voyageai_provider.asyncio.sleep",
                new_callable=AsyncMock,
            ) as mock_sleep:
                with pytest.raises(RuntimeError, match="Reranking failed"):
                    await p._rerank_via_sdk("q", ["d1", "d2"], top_k=None)

        assert call_count == 2
        # Rate-limit base delay = 30.0, attempt=0 → 30.0 * 2^0 = 30.0
        assert mock_sleep.call_args_list[0].args[0] == pytest.approx(30.0)

    @pytest.mark.asyncio
    async def test_408_upstream_timeout_retried_in_rerank_path(self):
        # Regression guard: prior to PR #249 the rerank path did not retry
        # 408s at all. The shared classifier brings it in line with embed.
        p = _make_provider(api_key="test-key", retry_attempts=2, retry_delay=0.0)
        call_count = 0

        def fake_to_thread(fn, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("HTTP 408 upstream request timeout")

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.asyncio.to_thread",
            side_effect=fake_to_thread,
        ):
            with patch(
                "chunkhound.providers.embeddings.voyageai_provider.asyncio.sleep",
                new_callable=AsyncMock,
            ) as mock_sleep:
                with pytest.raises(RuntimeError, match="Reranking failed"):
                    await p._rerank_via_sdk("q", ["d1"], top_k=None)

        assert call_count == 2
        # Upstream-timeout base delay = 10.0
        assert mock_sleep.call_args_list[0].args[0] == pytest.approx(10.0)

    @pytest.mark.asyncio
    async def test_network_error_retried_with_instance_retry_delay(self):
        # Network errors fall through _CATEGORY_BACKOFFS.get() to self._retry_delay
        p = _make_provider(api_key="test-key", retry_attempts=2, retry_delay=0.5)
        call_count = 0

        def fake_to_thread(fn, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise ConnectionError("connection reset")

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.asyncio.to_thread",
            side_effect=fake_to_thread,
        ):
            with patch(
                "chunkhound.providers.embeddings.voyageai_provider.asyncio.sleep",
                new_callable=AsyncMock,
            ) as mock_sleep:
                with pytest.raises(RuntimeError, match="Reranking failed"):
                    await p._rerank_via_sdk("q", ["d1"], top_k=None)

        assert call_count == 2
        # Network base delay = self._retry_delay (0.5), attempt=0 → 0.5 * 2^0 = 0.5
        assert mock_sleep.call_args_list[0].args[0] == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_non_retryable_error_fails_immediately(self):
        p = _make_provider(api_key="test-key", retry_attempts=3, retry_delay=0.0)
        call_count = 0

        def fake_to_thread(fn, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise ValueError("bad input")

        with patch(
            "chunkhound.providers.embeddings.voyageai_provider.asyncio.to_thread",
            side_effect=fake_to_thread,
        ):
            with pytest.raises(RuntimeError, match="Reranking failed"):
                await p._rerank_via_sdk("q", ["d1"], top_k=None)

        assert call_count == 1


# ===========================================================================
# 10. Factory — relative rerank_url resolution
# ===========================================================================


class TestHttpRerankGuards:
    @pytest.mark.asyncio
    async def test_missing_rerank_url_fails_fast(self):
        p = _make_provider(api_key="test-key")

        with pytest.raises(RuntimeError, match="requires rerank_url"):
            await p._rerank_http_batch("q", ["d1"], top_k=None)


class TestUnknownVoyageModelConfig:
    def test_unknown_model_allows_positive_output_dims(self):
        p = _make_provider(
            api_key="test-key",
            model="acme-voyage-compatible",
            output_dims=777,
        )
        assert p.output_dims == 777
        assert p.dims == 777

    def test_unknown_model_metadata_does_not_report_config_only_dims(self):
        p = _make_provider(
            api_key="test-key",
            model="acme-voyage-compatible",
            output_dims=777,
        )
        assert p.supported_dimensions == []

    def test_unknown_model_metadata_starts_empty_without_runtime_discovery(self):
        p = _make_provider(
            api_key="test-key",
            model="acme-voyage-compatible",
        )
        assert p.supported_dimensions == []

    @pytest.mark.asyncio
    async def test_unknown_model_metadata_updates_after_runtime_discovery(self):
        p = _make_provider(
            api_key="test-key",
            model="acme-voyage-compatible",
        )
        p._client.embed = MagicMock(
            return_value=_FakeEmbedResult([[0.1, 0.2, 0.3]], total_tokens=3)
        )

        await p.embed(["hello"])

        assert p.supported_dimensions == [3]

    def test_unknown_model_rejects_non_positive_output_dims(self):
        with pytest.raises(
            EmbeddingConfigurationError, match="must be a positive integer"
        ):
            _make_provider(
                api_key="test-key",
                model="acme-voyage-compatible",
                output_dims=0,
            )

    def test_known_model_rejects_unsupported_output_dims(self):
        with pytest.raises(
            EmbeddingConfigurationError, match="not in supported dimensions"
        ):
            _make_provider(
                api_key="test-key",
                model="voyage-3.5",
                output_dims=123,  # Not in [256, 512, 1024, 2048]
            )


class TestFactoryRerankUrlResolution:
    """Test that the factory resolves relative rerank_url against base_url."""

    def _make_dict(self, **kwargs):
        base = {"model": "voyage-3", "api_key": "test-key", "rerank_format": "cohere"}
        base.update(kwargs)
        return base

    def test_relative_rerank_url_resolved_against_base_url(self):
        config = self._make_dict(
            base_url="https://my-endpoint.example.com",
            rerank_url="/rerank",
        )
        with patch.object(voyageai, "Client", return_value=MagicMock()):
            provider = EmbeddingProviderFactory._create_voyageai_provider(config)
        assert provider._rerank_url == "https://my-endpoint.example.com/rerank"

    def test_absolute_rerank_url_passed_through_unchanged(self):
        config = self._make_dict(
            base_url="https://my-endpoint.example.com",
            rerank_url="https://other-host.example.com/rerank",
        )
        with patch.object(voyageai, "Client", return_value=MagicMock()):
            provider = EmbeddingProviderFactory._create_voyageai_provider(config)
        assert provider._rerank_url == "https://other-host.example.com/rerank"

    def test_relative_rerank_url_without_base_url_not_forwarded(self):
        # No base_url → relative rerank_url cannot be resolved → not passed to provider
        config = self._make_dict(rerank_url="/rerank")
        with patch.object(voyageai, "Client", return_value=MagicMock()):
            provider = EmbeddingProviderFactory._create_voyageai_provider(config)
        assert provider._rerank_url is None

    def test_max_concurrent_batches_passed_through(self):
        config = self._make_dict(max_concurrent_batches=7)
        with patch.object(voyageai, "Client", return_value=MagicMock()):
            provider = EmbeddingProviderFactory._create_voyageai_provider(config)
        assert provider._embed_semaphore._value == 7

    def test_rerank_ssl_verify_override_passed_through(self):
        config = self._make_dict(
            base_url="https://my-endpoint.example.com",
            ssl_verify=True,
            rerank_url="https://other-host.example.com/rerank",
            rerank_ssl_verify=False,
        )
        with patch.object(voyageai, "Client", return_value=MagicMock()):
            provider = EmbeddingProviderFactory._create_voyageai_provider(config)
        assert provider._rerank_ssl_verify is False


# ===========================================================================
# 11. get_model_info reflects supports_reranking()
# ===========================================================================


class TestGetModelInfo:
    def test_official_api_supports_reranking_true(self, provider_official):
        info = provider_official.get_model_info()
        assert info["supports_reranking"] is True

    def test_official_api_without_rerank_model_reports_false(self):
        info = _make_provider(api_key="test-key", rerank_model=None).get_model_info()
        assert info["supports_reranking"] is False

    def test_custom_endpoint_without_rerank_url_is_false(self, provider_custom):
        info = provider_custom.get_model_info()
        assert info["supports_reranking"] is False

    def test_custom_endpoint_with_rerank_url_is_true(self, provider_with_rerank_url):
        info = provider_with_rerank_url.get_model_info()
        assert info["supports_reranking"] is True


# ===========================================================================
# 12. voyage-4 series batching and dimension contracts
# ===========================================================================


class TestVoyage4SeriesLimits:
    """The 4-series entries must carry the limits the Voyage API enforces.

    Batch limits differ per model, and exceeding one is a hard 400
    (TOO_MANY_TOKENS_IN_BATCH), so a wrong entry here fails at index time
    rather than at config time.
    """

    @pytest.mark.parametrize(
        ("model", "max_tokens_per_batch"),
        [
            ("voyage-code-4", 320000),
            ("voyage-4", 320000),
            ("voyage-4-large", 120000),
            ("voyage-4-lite", 1000000),
        ],
    )
    def test_max_tokens_per_batch_matches_api_limit(
        self, model: str, max_tokens_per_batch: int
    ):
        p = _make_provider(api_key="test-key", model=model)
        assert p.get_max_tokens_per_batch() == max_tokens_per_batch

    @pytest.mark.parametrize(
        "model", ["voyage-code-4", "voyage-4", "voyage-4-large", "voyage-4-lite"]
    )
    def test_series_advertises_matryoshka_dimensions(self, model: str):
        p = _make_provider(api_key="test-key", model=model)
        assert list(p.supported_dimensions) == [256, 512, 1024, 2048]
        assert p.dims == 1024

    @pytest.mark.parametrize(
        "model", ["voyage-code-4", "voyage-4", "voyage-4-large", "voyage-4-lite"]
    )
    def test_series_rejects_unsupported_output_dims(self, model: str):
        with pytest.raises(
            EmbeddingConfigurationError, match="not in supported dimensions"
        ):
            _make_provider(api_key="test-key", model=model, output_dims=768)


# ===========================================================================
# Query vs document input_type
# ===========================================================================


class TestVoyageQueryInputType:
    """voyage-code-* models embed queries and documents asymmetrically.

    Indexed chunks must be embedded as documents and search queries as queries;
    embedding a query as a document ranks it as a document-vs-document match,
    which on a real 14k-chunk index left 10 of 15 known targets outside the top
    90 (median rank 355 vs 1 with input_type="query").
    """

    @pytest.mark.asyncio
    async def test_embed_sends_document_input_type(self):
        p = _make_provider(api_key="test-key", model="voyage-code-3")
        p._client.embed = MagicMock(return_value=_FakeEmbedResult([[0.1] * 1024]))

        await p.embed(["def f(): pass"])

        _, kwargs = p._client.embed.call_args
        assert kwargs["input_type"] == "document"

    @pytest.mark.asyncio
    async def test_embed_query_sends_query_input_type(self):
        p = _make_provider(api_key="test-key", model="voyage-code-3")
        p._client.embed = MagicMock(
            return_value=_FakeEmbedResult([[0.1] * 1024, [0.2] * 1024])
        )

        result = await p.embed_query(["find the retry loop", "parse config"])

        assert len(result) == 2
        _, kwargs = p._client.embed.call_args
        assert kwargs["input_type"] == "query"
        assert kwargs["texts"] == ["find the retry loop", "parse config"]

    @pytest.mark.asyncio
    async def test_embed_query_sub_batches_like_embed(self):
        p = _make_provider(api_key="test-key", model="voyage-code-3", batch_size=2)
        p._client.embed = MagicMock(
            side_effect=lambda **kw: _FakeEmbedResult([[0.1] * 1024] * len(kw["texts"]))
        )

        result = await p.embed_query(["a", "b", "c"])

        assert len(result) == 3
        assert p._client.embed.call_count == 2
        assert all(
            call.kwargs["input_type"] == "query"
            for call in p._client.embed.call_args_list
        )

    @pytest.mark.asyncio
    async def test_embed_query_empty_returns_empty_without_a_call(self):
        p = _make_provider(api_key="test-key", model="voyage-code-3")
        p._client.embed = MagicMock()

        assert await p.embed_query([]) == []
        p._client.embed.assert_not_called()

# ---------------------------------------------------------------------------
# Token-bounded rerank requests
# ---------------------------------------------------------------------------


class TestRerankTokenBatching:
    """One rerank request must never exceed the API's per-request token budget."""

    @staticmethod
    def _sdk_provider(batch_calls: list[list[str]]) -> VoyageAIEmbeddingProvider:
        provider = _make_provider(api_key="test-key", rerank_model="rerank-2.5")

        def rerank(*, query, documents, model, top_k):
            batch_calls.append(list(documents))
            results = [
                SimpleNamespace(index=i, relevance_score=float(len(documents[i])))
                for i in range(len(documents))
            ]
            results.sort(key=lambda item: item.relevance_score, reverse=True)
            return SimpleNamespace(results=results[:top_k] if top_k else results)

        provider._client.rerank = rerank
        return provider

    def test_plan_keeps_every_batch_within_the_token_budget(self, provider_official):
        provider_official.get_max_rerank_tokens_per_batch = lambda: 1_000
        query = "q" * 30  # 10 tokens
        documents = ["d" * 300] * 25  # 100 tokens each, plus the query's 10

        ranges = provider_official._plan_rerank_batches(query, documents)

        assert ranges[0][0] == 0 and ranges[-1][1] == len(documents)
        assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
        for start, end in ranges:
            tokens = sum(
                provider_official.estimate_tokens(d)
                + provider_official.estimate_tokens(query)
                for d in documents[start:end]
            )
            assert tokens <= 1_000
        assert len(ranges) == 3

    def test_plan_gives_an_oversized_document_its_own_request(self, provider_official):
        provider_official.get_max_rerank_tokens_per_batch = lambda: 1_000

        ranges = provider_official._plan_rerank_batches(
            "q", ["a" * 30, "b" * 30_000, "c" * 30]
        )

        assert ranges == [(0, 1), (1, 2), (2, 3)]

    def test_plan_is_a_single_request_when_everything_fits(self, provider_official):
        assert provider_official._plan_rerank_batches("q", ["a", "b", "c"]) == [(0, 3)]

    def test_rerank_token_budget_is_not_the_embedding_budget(self, provider_official):
        assert provider_official.get_max_rerank_tokens_per_batch() == 600_000
        assert (
            provider_official.get_max_rerank_tokens_per_batch()
            != provider_official.get_max_tokens_per_batch()
        )

    @pytest.mark.asyncio
    async def test_sdk_rerank_splits_oversized_input_and_scores_each_once(self):
        calls: list[list[str]] = []
        provider = self._sdk_provider(calls)
        provider.get_max_rerank_tokens_per_batch = lambda: 1_000
        documents = [("d" * (90 * (i + 1))) for i in range(12)]  # distinct lengths

        results = await provider.rerank("q", documents, top_k=len(documents))

        assert len(calls) > 1
        assert [d for call in calls for d in call] == documents
        assert sorted(r.index for r in results) == list(range(len(documents)))
        assert [r.score for r in results] == sorted(
            (r.score for r in results), reverse=True
        )
        assert results[0].index == len(documents) - 1  # longest doc scores highest

    @pytest.mark.asyncio
    async def test_sdk_rerank_applies_top_k_after_merging_batches(self):
        calls: list[list[str]] = []
        provider = self._sdk_provider(calls)
        provider.get_max_rerank_tokens_per_batch = lambda: 1_000
        documents = [("d" * (90 * (i + 1))) for i in range(12)]

        results = await provider.rerank("q", documents, top_k=3)

        assert [r.index for r in results] == [11, 10, 9]

    @pytest.mark.asyncio
    async def test_sdk_rerank_sends_one_request_when_input_fits(self):
        calls: list[list[str]] = []
        provider = self._sdk_provider(calls)

        await provider.rerank("q", ["a", "bb", "ccc"], top_k=2)

        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_sdk_rerank_raises_when_a_batch_still_fails(self):
        calls: list[list[str]] = []
        provider = self._sdk_provider(calls)
        provider.get_max_rerank_tokens_per_batch = lambda: 1_000
        provider._retry_attempts = 1
        original = provider._client.rerank

        def flaky(*, query, documents, model, top_k):
            if len(calls) == 1:
                raise ValueError("rejected")
            return original(query=query, documents=documents, model=model, top_k=top_k)

        provider._client.rerank = flaky

        with pytest.raises(RuntimeError, match="Reranking failed"):
            await provider.rerank("q", ["d" * 300] * 25, top_k=None)

    @pytest.mark.asyncio
    async def test_http_rerank_splits_by_tokens(self, provider_with_rerank_url):
        from chunkhound.interfaces.embedding_provider import RerankResult

        provider_with_rerank_url.get_max_rerank_tokens_per_batch = lambda: 1_000
        sizes: list[int] = []

        async def fake_batch(query, documents, top_k):
            sizes.append(len(documents))
            return [RerankResult(index=i, score=0.5) for i in range(len(documents))]

        provider_with_rerank_url._rerank_http_batch = fake_batch

        results = await provider_with_rerank_url.rerank("q", ["d" * 300] * 25, None)

        assert len(sizes) > 1 and sum(sizes) == 25
        assert sorted(r.index for r in results) == list(range(25))
