"""A cluster's facts are recovered after truncation or reported as missing."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from chunkhound.core.config.research_config import ResearchConfig
from chunkhound.interfaces.llm_provider import LLMResponse, OutputTruncatedError
from chunkhound.llm_manager import LLMManager
from chunkhound.services.research.shared.evidence_ledger import FactExtractor
from chunkhound.services.research.v1.pluggable_research_service import (
    PluggableResearchService,
)
from tests.fixtures.fake_providers import FakeEmbeddingProvider
from tests.fixtures.openai_compatible_server import (
    ChatCompletionScript,
    OpenAICompatibleTestServer,
)

BUDGET = 4_000
ANSWER = "A complete synthesis answer. " * 8
# Too large to share a cluster (50k tokens), so each file is a cluster of its own.
FILES = {name: f"# {name}\n" + "value = 1\n" * 14_000 for name in ("a.py", "b.py")}


def _facts(file_name: str) -> str:
    fact = {
        "statement": f"Fact from {file_name}",
        "source": file_name,
        "location": "lines 45-52",
        "category": "behavior",
        "confidence": "definite",
        "entities": [],
    }
    return json.dumps([fact])


def _extraction(file_name: str, name: str, **reply: Any) -> ChatCompletionScript:
    return ChatCompletionScript(
        name=name,
        stage=f"extract-{file_name}",
        predicate=lambda _body, messages: (
            "You extract atomic facts" in messages and f"### {file_name}\n" in messages
        ),
        **reply,
    )


async def _research(
    extraction_scripts: list[ChatCompletionScript],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run deep_research over two clusters against the loopback LLM server."""
    synthesis = ChatCompletionScript(
        name="synthesis",
        predicate=lambda _body, messages: "You extract atomic facts" not in messages,
        content=ANSWER,
        expected_calls=3,  # two maps and one reduce
    )
    with OpenAICompatibleTestServer([*extraction_scripts, synthesis]) as server:
        llm_config = {
            "provider": "grok",
            "api_key": "sk-local-fixture-not-a-real-credential",
            "model": "loopback-model",
            "base_url": server.base_url,
            "max_retries": 0,
        }
        manager = LLMManager(llm_config, llm_config)
        chunks = [
            {
                "chunk_id": name,
                "file_path": name,
                "content": "value = 1",
                "start_line": 2,
                "end_line": 2,
            }
            for name in FILES
        ]
        service = PluggableResearchService(
            database_services=SimpleNamespace(provider=None),
            embedding_manager=SimpleNamespace(get_provider=FakeEmbeddingProvider),
            llm_manager=manager,
            exploration_strategy=SimpleNamespace(
                name="fixed", explore=AsyncMock(return_value=(chunks, {}, FILES))
            ),
            config=ResearchConfig(
                query_expansion_enabled=False,
                extraction_max_completion_tokens=BUDGET,
            ),
        )
        service._unified_search_helper = SimpleNamespace(
            unified_search=AsyncMock(return_value=chunks)
        )
        try:
            result = await service.deep_research("How is value set?")
        finally:
            for provider in {
                manager.get_utility_provider(),
                manager.get_synthesis_provider(),
            }:
                await provider._client.close()
        server.assert_all_scripts_consumed()
        server.assert_no_unmatched_requests()
        return result, server.requests


def _budgets(requests: list[dict[str, Any]], file_name: str) -> list[int]:
    return [
        request["max_completion_tokens"]
        for request in requests
        if request["stage"] == f"extract-{file_name}"
    ]


@pytest.mark.asyncio
async def test_truncated_extraction_is_recovered_by_one_larger_retry() -> None:
    result, requests = await _research(
        [
            _extraction("a.py", "truncated", content="[", finish_reason="length"),
            _extraction("a.py", "retry", content=_facts("a.py")),
            _extraction("b.py", "healthy", content=_facts("b.py")),
        ]
    )

    assert _budgets(requests, "a.py") == [BUDGET, BUDGET * 2]
    assert _budgets(requests, "b.py") == [BUDGET]
    synthesis_prompts = "".join(
        request["flattened_messages"]
        for request in requests
        if request["stage"] == "synthesis"
    )
    assert "Fact from a.py" in synthesis_prompts
    assert "a.py:45-52" in synthesis_prompts
    assert "> **Note:**" not in result["answer"]
    assert "warnings" not in result["metadata"]


@pytest.mark.asyncio
async def test_extraction_truncated_twice_is_reported_in_the_result() -> None:
    result, requests = await _research(
        [
            _extraction(
                "a.py",
                "truncated",
                content="[",
                finish_reason="length",
                expected_calls=2,
            ),
            _extraction("b.py", "healthy", content=_facts("b.py")),
        ]
    )

    assert _budgets(requests, "a.py") == [BUDGET, BUDGET * 2]
    [warning] = result["metadata"]["warnings"]
    assert "only 1 of 2 source cluster(s)" in warning
    assert "research.extraction_max_completion_tokens" in warning
    assert result["answer"].startswith(f"> **Note:** {warning}\n\n")
    assert ANSWER.strip() in result["answer"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        pytest.param({"status_code": 400, "content": "bad request"}, id="api-error"),
        pytest.param({"content": "I could not do that."}, id="not-json"),
        pytest.param({"content": '{"error": "none"}'}, id="not-an-array"),
    ],
)
async def test_other_extraction_failures_are_reported_without_a_retry(
    reply: dict[str, Any],
) -> None:
    result, requests = await _research(
        [
            _extraction("a.py", "failed", **reply),
            _extraction("b.py", "healthy", content=_facts("b.py")),
        ]
    )

    assert _budgets(requests, "a.py") == [BUDGET]
    [warning] = result["metadata"]["warnings"]
    assert "only 1 of 2 source cluster(s)" in warning
    assert "extraction_max_completion_tokens" not in warning


@pytest.mark.asyncio
async def test_cluster_without_relevant_facts_is_not_a_failure() -> None:
    result, _ = await _research(
        [
            _extraction("a.py", "no-facts", content="[]"),
            _extraction("b.py", "healthy", content=_facts("b.py")),
        ]
    )

    assert "warnings" not in result["metadata"]


@pytest.mark.asyncio
async def test_cancelling_the_retry_propagates() -> None:
    retrying = asyncio.Event()

    async def complete(*_args: Any, max_completion_tokens: int, **_kwargs: Any) -> None:
        if max_completion_tokens == BUDGET:
            raise OutputTruncatedError("output token budget exhausted")
        retrying.set()
        await asyncio.Event().wait()

    extractor = FactExtractor(SimpleNamespace(complete=complete), BUDGET)
    task = asyncio.create_task(
        extractor.extract_from_clusters([(0, {"a.py": "code"}, 3)], "query")
    )
    await asyncio.wait_for(retrying.wait(), timeout=5)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert extractor.failed_clusters == {}


@pytest.mark.asyncio
async def test_reusing_extractor_resets_previous_batch_failures() -> None:
    error = RuntimeError("LLM response truncated - token limit exceeded.")
    complete = AsyncMock(side_effect=[error, LLMResponse("[]", 2, "test", "stop")])
    extractor = FactExtractor(SimpleNamespace(complete=complete))
    clusters = [(0, {"a.py": "code"}, 3)]

    await extractor.extract_from_clusters(clusters, "query")
    assert extractor.failed_clusters == {0: error}
    assert complete.await_count == 1

    await extractor.extract_from_clusters(clusters, "query")
    assert extractor.failed_clusters == {}
