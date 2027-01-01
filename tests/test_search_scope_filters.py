"""Search can be limited to chunk types and languages."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from chunkhound.embeddings import EmbeddingManager
from chunkhound.mcp_server.tools import TOOL_REGISTRY, search_impl
from chunkhound.providers.database.duckdb_provider import DuckDBProvider
from chunkhound.services.indexing_coordinator import IndexingCoordinator
from chunkhound.services.search_service import SearchService
from chunkhound.services.transient_search_service import TransientSearchService
from tests.fixtures.fake_providers import FakeEmbeddingProvider

QUERY = "(?i)retry"
PYTHON = "\n\n".join(
    f'''# retry note {i}: {"why the caller waits " * 40}


def retry_{i}(value):
    """{"Try the call again. " * 30}"""
    return value


class Retry{i}:
    """{"Holds the state of a retry. " * 30}"""

    limit = {i}
'''
    for i in range(4)
)
TYPESCRIPT = "\n\n".join(
    f"export function retry{i}(value: number) {{\n"
    + f"  // {'retry until it works ' * 40}\n"
    + "  return value;\n}\n"
    for i in range(3)
)


@pytest.fixture
def search(tmp_path):
    """Run the search tool on a small Python and TypeScript project."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text(PYTHON)
    (root / "b.ts").write_text(TYPESCRIPT)
    provider = DuckDBProvider(db_path=tmp_path / "db.duckdb", base_directory=root)
    provider.connect()
    embedder = FakeEmbeddingProvider()
    manager = EmbeddingManager()
    manager.register_provider(embedder, set_default=True)
    coordinator = IndexingCoordinator(provider, root)
    chunks = []
    for name in ("a.py", "b.ts"):
        file = asyncio.run(coordinator.process_file(root / name, skip_embeddings=True))
        chunks += provider.get_chunks_by_file_id(file["file_id"], as_model=False)
    # All similar to the query, as multi-hop drops the rest, but not equally so:
    # equal scores have no fixed order between pages.
    question = np.array(asyncio.run(embedder.embed_query([QUERY]))[0])
    noise = np.random.default_rng(5).normal(
        scale=question.std(), size=(99, embedder.dims)
    )
    vectors = [(question + noise[i]).tolist() for i in range(len(chunks))]
    provider.insert_embeddings_batch(
        [
            {
                "chunk_id": chunk["id"],
                "provider": embedder.name,
                "model": embedder.model,
                "embedding": vector,
                "dims": embedder.dims,
            }
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
    )
    services = SimpleNamespace(
        provider=provider, search_service=SearchService(provider, embedder)
    )

    def run(type="regex", query=QUERY, **kwargs):
        kwargs.setdefault("page_size", 100)
        return asyncio.run(
            search_impl(services, manager, type=type, query=query, **kwargs)
        )

    run.services = services
    yield run
    provider.disconnect()


MODES = [
    {"type": "regex"},
    {"type": "semantic", "strategy": "single_hop"},
    {"type": "semantic", "strategy": "multi_hop"},
]


@pytest.mark.parametrize("mode", MODES)
def test_only_the_wanted_types_and_languages_are_returned(search, mode):
    everything = search(**mode)["results"]
    assert {r["chunk_type"] for r in everything} > {"function", "class"}

    functions = search(**mode, chunk_types=["function"])["results"]
    assert {r["chunk_type"] for r in functions} == {"function"}

    typescript = search(**mode, languages=["typescript"])["results"]
    assert {r["language"] for r in typescript} == {"typescript"}

    both = search(**mode, chunk_types=["function", "class"], languages=["python"])
    assert {r["chunk_type"] for r in both["results"]} == {"function", "class"}
    assert {r["language"] for r in both["results"]} == {"python"}


@pytest.mark.parametrize("mode", MODES[:2])
def test_pages_and_total_count_only_the_wanted_chunks(search, mode):
    wanted = search(**mode, chunk_types=["function"], languages=["python"])
    ids = [r["chunk_id"] for r in wanted["results"]]
    assert wanted["pagination"]["total"] == len(ids) >= 4

    paged: list[int] = []
    for offset in range(0, len(ids), 3):
        page = search(
            **mode,
            chunk_types=["function"],
            languages=["python"],
            page_size=3,
            offset=offset,
        )
        assert page["pagination"]["total"] == len(ids)
        paged += [r["chunk_id"] for r in page["results"]]
    assert paged == ids


def test_filters_combine_with_the_path(search):
    assert search(path="a.py", languages=["typescript"])["results"] == []
    assert search(path="b.ts", languages=["typescript"])["results"]


@pytest.mark.parametrize("mode", MODES)
def test_an_unknown_value_is_an_error_that_lists_the_valid_ones(search, mode):
    # It would match nothing, which looks as if the code did not exist.
    with pytest.raises(ValueError, match="Unknown chunk_types: functon.*function"):
        search(**mode, chunk_types=["functon"])
    with pytest.raises(ValueError, match="Unknown languages: pyton.*python"):
        search(**mode, languages=["pyton"])


@pytest.mark.parametrize("vector_source", ["diff", "both"])
def test_git_diff_search_refuses_the_filters(search, vector_source):
    async def no_chunks():
        return
        yield

    transient = TransientSearchService(
        original=search.services.search_service,
        chunk_stream=no_chunks,
        vector_source=vector_source,
        embedding_manager=None,
    )
    with pytest.raises(ValueError, match="cannot be combined with commit_range"):
        asyncio.run(transient.search_semantic("retry", chunk_types=["function"]))


@pytest.mark.parametrize("mode", MODES)
def test_filters_with_a_commit_range_are_refused_unless_db_only(search, mode):
    # Regex ignores the commit input, so it must refuse rather than silently
    # filter the DB. With vector_source='db' the commit input is ignored by
    # design and the DB filters apply.
    with pytest.raises(ValueError, match="cannot be combined with commit_range"):
        search(**mode, commit_range="HEAD~1..HEAD", chunk_types=["function"])
    db_only = search(
        **mode,
        commit_range="HEAD~1..HEAD",
        vector_source="db",
        chunk_types=["function"],
    )
    assert {r["chunk_type"] for r in db_only["results"]} == {"function"}


def test_search_by_embedding_honours_the_filters(search):
    provider = search.services.provider
    embedder = search.services.search_service._embedding_provider
    vector = asyncio.run(embedder.embed_query([QUERY]))[0]
    hits = provider.search_by_embedding(
        vector,
        embedder.name,
        embedder.model,
        limit=100,
        chunk_types=["function"],
        languages=["python"],
    )
    assert hits
    assert {h["chunk_type"] for h in hits} == {"function"}
    assert {h["language"] for h in hits} == {"python"}


def test_database_layer_rejects_unknown_and_normalizes_case(search):
    # Callers that bypass the MCP/CLI validation (SearchService, the Database
    # facade, direct provider use) must not silently match nothing for a
    # typo, nor miss everything for "Function".
    provider = search.services.provider
    with pytest.raises(ValueError, match="Unknown chunk_types: functon.*function"):
        provider.search_regex(QUERY, chunk_types=["functon"])
    with pytest.raises(ValueError, match="Unknown languages: pyton.*python"):
        provider.search_regex(QUERY, languages=["pyton"])
    with pytest.raises(ValueError, match="Unknown chunk_types: functon"):
        asyncio.run(provider.search_regex_async(QUERY, chunk_types=["functon"]))
    hits, _ = provider.search_regex(
        QUERY, page_size=100, chunk_types=[" Function "], languages=["PYTHON"]
    )
    assert hits
    assert {h["chunk_type"] for h in hits} == {"function"}
    assert {h["language"] for h in hits} == {"python"}


def test_agents_see_the_filters_as_lists_of_strings():
    properties = TOOL_REGISTRY["search"].parameters["properties"]
    for name in ("chunk_types", "languages"):
        assert properties[name]["type"] == "array"
        assert properties[name]["items"] == {"type": "string"}
        assert properties[name]["description"]
