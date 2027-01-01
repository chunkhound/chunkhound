"""Declarative tool registry for MCP server.

This module defines all MCP tools in a single location, providing a unified
registry that the stdio server uses for tool definitions.

The registry pattern ensures consistent tool metadata and behavior.
"""

import asyncio
import inspect
import re
import ssl
import urllib.error
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Literal,
    NotRequired,
    TypedDict,
    Union,
    cast,
    get_args,
    get_origin,
)

from chunkhound.core.config.config import Config
from chunkhound.core.types.common import ChunkType, Language
from chunkhound.database_factory import DatabaseServices
from chunkhound.embeddings import EmbeddingManager
from chunkhound.llm_manager import LLMManager
from chunkhound.mcp_server.status import derive_daemon_status
from chunkhound.services.research.factory import ResearchServiceFactory
from chunkhound.services.research.shared.validation import (
    validate_research_prerequisites,
)
from chunkhound.services.vector_cache import VectorCache

# Response size limits (tokens)
MAX_RESPONSE_TOKENS = 20000
MIN_RESPONSE_TOKENS = 1000
MAX_ALLOWED_TOKENS = 25000

# Per-chunk char cap: JSON/HTML diffs are ~1:1 chars-to-tokens; 10k chars stays
# safely under the 16384-token limit of the smallest supported embedding model.
MAX_DIFF_CHUNK_CHARS = 10_000
_TRANSIENT_BATCH_SIZE = 100
_TRANSIENT_VECTOR_CACHE = VectorCache.from_env()
_DIFF_SOURCE_BUDGET_BYTES = 1_000_000


class _DiffResearchProvider:
    """Delegate DB access while identifying historical diff evidence."""

    transient_source_budget_bytes = _DIFF_SOURCE_BUDGET_BYTES

    @staticmethod
    def transient_chunks_are_source(chunk: dict[str, Any]) -> bool:
        """Return whether a result contains authoritative historical source."""
        return chunk.get("source_provenance") == "transient"

    def __init__(self, provider: Any) -> None:
        self._provider = provider

    def __getattr__(self, name: str) -> Any:
        return getattr(self._provider, name)


def _format_fetch_warnings(warnings: list[str]) -> str:
    """Render fetch warnings as a trailing Markdown blockquote (empty if none).

    Multi-line warnings are prefixed on every line so they stay in the block.
    """
    if not warnings:
        return ""
    return "\n\n> **Fetch warnings:**\n" + "\n".join(
        "> - " + w.replace("\n", "\n> ") for w in warnings
    )


# =============================================================================
# Schema Generation Infrastructure
# =============================================================================
# These utilities generate JSON Schema from Python function signatures,
# enabling a single source of truth for tool definitions.


@dataclass
class Tool:
    """Tool definition with metadata and implementation."""

    name: str
    description: str
    parameters: dict[str, Any]
    implementation: Callable
    requires_embeddings: bool = False
    requires_llm: bool = False
    requires_reranker: bool = False
    requires_db: bool = False


# Tool registry - populated by @register_tool decorator
TOOL_REGISTRY: dict[str, Tool] = {}


def tool_requires_db(tool_name: str) -> bool:
    """Return True when the tool implementation needs DB services.

    This is the daemon/session boundary: non-DB tools must not trigger
    provider reconnect/open work just because an MCP client called them.
    """
    tool = TOOL_REGISTRY.get(tool_name)
    if tool is None:
        return True  # Conservative: assume DB needed for unknown tools
    return tool.requires_db


def _python_type_to_json_schema_type(type_hint: Any) -> dict[str, Any]:
    """Convert Python type hint to JSON Schema type definition.

    Args:
        type_hint: Python type annotation

    Returns:
        JSON Schema type definition dict
    """
    # Handle None / NoneType
    if type_hint is None or type_hint is type(None):
        return {"type": "null"}

    # Get origin for generic types (list, dict, Union, etc.)
    origin = get_origin(type_hint)
    args = get_args(type_hint)

    # Handle Union types (including Optional which is Union[T, None]).
    # On 3.14, X | Y and Optional[X] both have origin typing.Union.
    if origin is Union:
        # Filter out NoneType to find the actual type
        non_none_types = [arg for arg in args if arg is not type(None)]
        if len(non_none_types) == 1:
            # Optional[T] case - just return the T's schema
            return _python_type_to_json_schema_type(non_none_types[0])
        else:
            # Multiple non-None types - use anyOf
            return {
                "anyOf": [_python_type_to_json_schema_type(t) for t in non_none_types]
            }

    # Handle Literal types (e.g., Literal["a", "b"])
    if origin is Literal:
        return {"type": "string", "enum": list(args)}

    # Handle basic types
    if type_hint is str:
        return {"type": "string"}
    elif type_hint is int:
        return {"type": "integer"}
    elif type_hint is float:
        return {"type": "number"}
    elif type_hint is bool:
        return {"type": "boolean"}
    elif origin is list:
        item_type = args[0] if args else Any
        return {"type": "array", "items": _python_type_to_json_schema_type(item_type)}
    elif origin is dict:
        return {"type": "object"}
    else:
        # Default to object for complex types
        return {"type": "object"}


def _extract_param_descriptions_from_docstring(func: Callable) -> dict[str, str]:
    """Extract parameter descriptions from function docstring.

    Parses Google-style docstring Args section.

    Args:
        func: Function with docstring

    Returns:
        Dict mapping parameter names to their descriptions
    """
    if not func.__doc__:
        return {}

    descriptions: dict[str, str] = {}
    lines = func.__doc__.split("\n")
    in_args_section = False

    for line in lines:
        stripped = line.strip()

        # Detect Args section
        if stripped == "Args:":
            in_args_section = True
            continue

        # Exit Args section when we hit another section or empty line after args
        if in_args_section and (
            stripped.endswith(":") or (not stripped and descriptions)
        ):
            in_args_section = False

        # Parse parameter descriptions
        if in_args_section and ":" in stripped:
            # Format: "param_name: description"
            parts = stripped.split(":", 1)
            if len(parts) == 2:
                param_name = parts[0].strip()
                description = parts[1].strip()
                descriptions[param_name] = description

    return descriptions


def _generate_json_schema_from_signature(func: Callable) -> dict[str, Any]:
    """Generate JSON Schema from function signature.

    Args:
        func: Function to analyze

    Returns:
        JSON Schema parameters dict compatible with MCP tool schema
    """
    sig = inspect.signature(func)
    properties: dict[str, Any] = {}
    required: list[str] = []

    # Extract parameter descriptions from docstring
    param_descriptions = _extract_param_descriptions_from_docstring(func)

    for param_name, param in sig.parameters.items():
        # Skip service/infrastructure parameters that aren't part of the tool API
        if param_name in (
            "services",
            "embedding_manager",
            "llm_manager",
            "scan_progress",
            "progress",
            "config",
        ):
            continue

        annotation: Any = (
            param.annotation if param.annotation != inspect.Parameter.empty else Any
        )

        # Convert to JSON Schema type
        schema = _python_type_to_json_schema_type(annotation)

        # Add description if available from docstring
        if param_name in param_descriptions:
            schema["description"] = param_descriptions[param_name]

        # Add default value if present
        if param.default != inspect.Parameter.empty and param.default is not None:
            schema["default"] = param.default

        properties[param_name] = schema

        # Mark as required if no default value
        if param.default == inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required if required else [],
    }


def register_tool(
    description: str,
    requires_embeddings: bool = False,
    requires_llm: bool = False,
    requires_reranker: bool = False,
    name: str | None = None,
) -> Callable[[Callable], Callable]:
    """Decorator to register a function as an MCP tool.

    Extracts JSON Schema from function signature and registers in TOOL_REGISTRY.

    Args:
        description: Comprehensive tool description for LLM users
        requires_embeddings: Whether tool requires embedding providers
        requires_llm: Whether tool requires LLM provider
        requires_reranker: Whether tool requires reranking support
        name: Optional tool name (defaults to function name)

    Returns:
        Decorator function

    Example:
        @register_tool(
            description="Search using regex patterns",
            requires_embeddings=False
        )
        async def search_regex(pattern: str, page_size: int = 10) -> dict:
            ...
    """

    def decorator(func: Callable) -> Callable:
        tool_name = name or func.__name__

        # Generate schema from function signature
        parameters = _generate_json_schema_from_signature(func)

        # Register tool in global registry
        TOOL_REGISTRY[tool_name] = Tool(
            name=tool_name,
            description=description,
            parameters=parameters,
            implementation=func,
            requires_embeddings=requires_embeddings,
            requires_llm=requires_llm,
            requires_reranker=requires_reranker,
            requires_db="services" in inspect.signature(func).parameters,
        )

        return func

    return decorator


# =============================================================================
# Helper Functions
# =============================================================================


def _convert_paths_to_native(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert file paths in search results to native platform format."""
    from pathlib import Path

    for result in results:
        if "file_path" in result and result["file_path"]:
            # Use Path for proper native conversion
            result["file_path"] = str(Path(result["file_path"]))
    return results


# Type definitions for return values
class PaginationInfo(TypedDict):
    """Pagination metadata for search results.

    ``total`` counts only what the pagination window can serve, so every page
    derived from it is reachable, and ``next_offset`` is always a page the same
    search accepts. ``corpus_total`` is the unbounded match count and may exceed
    that window; it is present only when the search counted the whole corpus and
    is omitted for transient hybrid search, which ranks a bounded snapshot.
    """

    offset: int
    page_size: int
    has_more: bool
    total: NotRequired[int | None]
    corpus_total: NotRequired[int]
    next_offset: NotRequired[int | None]


class SearchResponse(TypedDict):
    """Response structure for search operations."""

    results: list[dict[str, Any]]
    pagination: PaginationInfo


def estimate_tokens(text: str) -> int:
    """Estimate token count using simple heuristic (3 chars ≈ 1 token for safety)."""
    return len(text) // 3


_BACKTICK_RUN_RE = re.compile(r"`+")


def _format_search_results_within_token_limit(
    results: list[dict[str, Any]],
    pagination: dict[str, Any],
    search_type: str,
) -> str:
    """Render every requested result, truncating content rather than entries."""
    rendered_results = [dict(result) for result in results]
    content_limits = [len(result.get("content") or "") for result in rendered_results]
    truncated_marker = "\n\n[... truncated ...]"

    def render() -> str:
        return format_search_results_markdown(
            rendered_results, pagination, search_type
        )

    markdown = render()
    while estimate_tokens(markdown) > MAX_RESPONSE_TOKENS:
        candidates = [
            index for index, limit in enumerate(content_limits) if limit > 0
        ]
        if not candidates:
            raise ValueError(
                "Search response metadata exceeds the response size limit; "
                "retry with a smaller page_size"
            )
        index = max(candidates, key=lambda candidate: content_limits[candidate])
        excess_chars = (estimate_tokens(markdown) - MAX_RESPONSE_TOKENS) * 3
        content_limits[index] = max(0, content_limits[index] - excess_chars - 1)
        content = results[index].get("content") or ""
        rendered_results[index]["content"] = (
            content[: content_limits[index]] + truncated_marker
        )
        markdown = render()
    return markdown


def format_search_results_markdown(
    results: list[dict[str, Any]],
    pagination: dict[str, Any],
    search_type: str,
) -> str:
    """Render search results as lean markdown for MCP responses.

    Drops chunk_id, chunk_type, language, metadata, file_extension,
    line_count, code_preview, is_truncated, similarity_percentage.
    Retains file_path, line range, symbol/name, content, and (for semantic
    search) similarity percentage. Appends a pagination footer.
    """
    if not results:
        return "No results found."

    blocks: list[str] = []
    for result in results:
        file_path: str = result.get("file_path") or "unknown"
        start_line: int | None = result.get("start_line")
        end_line: int | None = result.get("end_line")
        content: str = result.get("content") or ""
        symbol: str | None = result.get("symbol") or result.get("name")
        similarity: float | None = result.get("similarity")

        lang = result.get("language") or ""
        lang_hint = "" if lang == "unknown" else lang

        # Heading: ## `path` L10–L20 — Symbol (92%)
        parts: list[str] = [f"## `{file_path}`"]
        if start_line is not None:
            line_range = (
                f"L{start_line}–L{end_line}"
                if end_line is not None and end_line != start_line
                else f"L{start_line}"
            )
            parts.append(line_range)
        if symbol:
            parts.append(f"— {symbol}")
        if search_type == "semantic" and similarity is not None:
            pct = int(round(similarity * 100))
            parts.append(f"({pct}%)")

        heading = " ".join(parts)
        # Use a fence longer than any backtick run in the content (CommonMark §6.1).
        max_run = max(
            (len(m.group()) for m in _BACKTICK_RUN_RE.finditer(content)), default=0
        )
        fence = "`" * max(3, max_run + 1)
        block = f"{heading}\n\n{fence}{lang_hint}\n{content}\n{fence}"
        blocks.append(block)

    body = "\n\n---\n\n".join(blocks)

    # Pagination footer
    offset: int = pagination.get("offset", 0)
    total: int | None = pagination.get("total")
    has_more: bool = pagination.get("has_more", False)
    next_offset: int | None = pagination.get("next_offset")
    page_size: int = pagination.get("page_size", len(results))

    start_num = offset + 1
    end_num = offset + len(results)

    if total is not None and page_size:
        total_pages = max(1, -(-total // page_size))
        current_page = (offset // page_size) + 1
        footer = f"Page {current_page} of {total_pages} (results {start_num}–{end_num} of {total})"
    else:
        footer = f"Results {start_num}–{end_num}"

    if has_more and next_offset is not None:
        footer += f" | next_offset={next_offset}"

    return f"{body}\n\n---\n{footer}"


# =============================================================================
# Tool Descriptions (optimized for LLM consumption)
# =============================================================================

SEARCH_DESCRIPTION = """Pinpoint specific code locations after building understanding with code_research. Returns structurally-parsed code chunks (functions, classes) — large definitions may span multiple results.

TYPE — choose one:
- **regex**: Match exact patterns against code content. Use for known identifiers, imports, or string literals.
  Examples: "def authenticate", "class.*Handler", "import.*pandas", "TODO:.*refactor"
- **semantic**: Find code by meaning via embedding similarity. Use for concepts or when exact identifiers are unknown.
  Examples: "authentication logic", "retry with exponential backoff", "database connection pooling"

DECISION GUIDE:
- Known symbol or pattern → regex
- Concept or behavior → semantic
- Cross-file architecture question → call code_research first

GIT HISTORY SEARCH (type='semantic' only):
- commit_range: Optional git revision range (e.g. 'HEAD~10..HEAD', 'v1.0..v2.0'). When provided with type='semantic', searches changed code in that range.
- commit_hash: Single commit hash — searches only that commit's diff (equivalent to '<hash>^..<hash>').
- last_n_commits: Integer shorthand — searches the last N commits reachable from HEAD (merge commits count; a value above the available history is clamped to the full history; the CLI prints a warning, MCP callers see no notice; with merged branches the range can include substantially more than N commits, up to ~100 extra in a large repository, from the merged branches or the mainline).
- vector_source: Controls search scope when commit input given. 'diff' (default) searches only changed code. 'both' merges diff and DB results. 'db' ignores commit input and searches DB only.
Note: commit_range, commit_hash, and last_n_commits are mutually exclusive — provide at most one.
- strategy: Optional semantic strategy. Omit it to let the provider choose. 'single_hop' runs one vector search with no expansion or reranking — fast, for callers that rerank results themselves. 'multi_hop' forces expansion with reranking. A valid value has no effect for type='regex'; an invalid value raises. Rejected with commit_range, commit_hash or last_n_commits unless vector_source='db' (so vector_source='both' is rejected too).

FILTERS:
- chunk_types / languages: Optional. Only return chunks of these types (e.g. ["function", "method", "class"]) or languages (e.g. ["python"]). Use them to leave out comments, imports and variables when you look for definitions.

OUTPUT: {results: [{file_path, content, start_line, end_line}], pagination}"""

SEARCH_DESCRIPTION_NO_RESEARCH = """Pinpoint specific code locations — find exact symbols, patterns, or concepts in the indexed codebase. Returns structurally-parsed code chunks (functions, classes) — large definitions may span multiple results.

TYPE — choose one:
- **regex**: Match exact patterns against code content. Use for known identifiers, imports, or string literals.
  Examples: "def authenticate", "class.*Handler", "import.*pandas", "TODO:.*refactor"
- **semantic**: Find code by meaning via embedding similarity. Use for concepts or when exact identifiers are unknown.
  Examples: "authentication logic", "retry with exponential backoff", "database connection pooling"

DECISION GUIDE:
- Known symbol or pattern → regex
- Concept or behavior → semantic

STRATEGY (type='semantic'): Optional. Omit it to let the provider choose. 'single_hop' runs one vector search with no expansion or reranking — fast, for callers that rerank results themselves. 'multi_hop' forces expansion with reranking. A valid value has no effect for type='regex'; an invalid value raises.

FILTERS:
- chunk_types / languages: Optional. Only return chunks of these types (e.g. ["function", "method", "class"]) or languages (e.g. ["python"]). Use them to leave out comments, imports and variables when you look for definitions.

OUTPUT: Markdown blocks — file path, line range, symbol name, code block, pagination footer."""

CODE_RESEARCH_DESCRIPTION = """Start here for any coding task. Call code_research first to understand the relevant code area before writing or modifying code.

WORKFLOW:
1. **Understand** — call code_research to map architecture, components, and data flow
2. **Deepen** — call again with focused queries on specific subsystems discovered in step 1
3. **Pinpoint** — switch to search (regex/semantic) for exact file locations and symbol references
4. **Inspect** — use Explore/grep/read for granular line-level follow-up

WHAT IT RETURNS: Cited markdown report covering architecture overview, key code locations, component relationships, and cross-file data flows.

EXAMPLES:
- "How does authentication work?" — traces the full auth flow across files
- "What happens when a request hits /api/users?" — maps the request lifecycle
- "Explain error handling patterns" — identifies cross-cutting concerns

SCOPE: Use the path parameter to restrict analysis to a subdirectory for faster, focused results.

GIT HISTORY RESEARCH:
- commit_range: Optional git revision range (e.g. 'HEAD~10..HEAD', 'v1.0..v2.0'). When provided, research incorporates code changed in that range.
- commit_hash: Single commit hash — researches only that commit's diff (equivalent to '<hash>^..<hash>').
- last_n_commits: Integer shorthand — researches the last N commits reachable from HEAD (merge commits count; a value above the available history is clamped to the full history; the CLI prints a warning, MCP callers see no notice; with merged branches the range can include substantially more than N commits, up to ~100 extra in a large repository, from the merged branches or the mainline).
- vector_source: Controls search scope when commit input given. 'diff' (default) researches only changed code. 'both' merges diff and DB results. 'db' ignores commit input and uses DB only.
Note: commit_range, commit_hash, and last_n_commits are mutually exclusive — provide at most one.

FOLLOW-UP CHAIN:
- previous_query: Prior query for follow-up framing. When set, the synthesizer frames the answer in the prior topic's context. This changes only the answer's phrasing; it does not alter which code is searched or retrieved.

One call replaces 5-10 manual searches. Call it liberally — understanding first, coding second."""

DAEMON_STATUS_DESCRIPTION = """Report daemon startup, scan, and realtime
indexing health.

USE FOR:
- Checking whether initial indexing has completed
- Inspecting backend-neutral realtime health and resync state
- Debugging degraded daemon behavior without opening log files

OUTPUT: {status, query_ready, scan_progress}"""

WEBSEARCH_DESCRIPTION = """Search the web for `query`, fetch the top results, build a transient in-memory index over the fetched pages, and run deep research to produce a cited answer. \
Use when the question requires external documentation, library references, or up-to-date web content — not for searching the local codebase (use `code_research` for that). \
For follow-up questions, pass the prior query as previous_query — the expander then targets new dimensions instead of re-exploring the same ground, and the synthesizer interprets the current question in the prior topic's context. \
High-latency; one call replaces a manual "search → read → synthesize" loop. Returns a cited markdown answer."""

FETCHURL_DESCRIPTION = """Fetch a single URL (HTML or PDF) and return a Markdown answer. On large pages with a query, the tool reranks the page's sections against the query using a reranker and elbow cutoff, then passes only the most relevant sections to the LLM. On small pages or when no query is given, the page is truncated and summarized in one LLM call."""


# =============================================================================
# Tool Implementations
# =============================================================================


async def _resolve_commit_range(
    commit_range: str | None,
    commit_hash: str | None,
    last_n_commits: int | None,
    services: DatabaseServices,
) -> str | None:
    """Resolve mutually-exclusive commit inputs to a single git revision range."""
    if sum(x is not None for x in [commit_range, commit_hash, last_n_commits]) > 1:
        raise ValueError(
            "Provide at most one of: commit_range, commit_hash, last_n_commits."
        )
    if commit_hash is not None:
        if not commit_hash.strip():
            raise ValueError("commit_hash must not be empty.")
        return f"{commit_hash}^..{commit_hash}"
    if last_n_commits is not None:
        if last_n_commits <= 0:
            raise ValueError("last_n_commits must be a positive integer.")
        # Local import, like the other git_diff uses below, to avoid a circular
        # dependency with this module.
        from chunkhound.core.git_diff import resolve_last_n_commits_range

        return await resolve_last_n_commits_range(
            last_n_commits, await _git_cwd_from_services(services)
        )
    return commit_range


async def _git_cwd_from_services(services: DatabaseServices) -> Path:
    """Derive git repo root from the indexed DB path, not from process cwd.

    In MCP / ``--db`` flows the process cwd may point to an unrelated directory.
    Walking up from the DB file's location via ``git rev-parse --show-toplevel``
    gives the correct repo root for the indexed project.  Falls back to
    project-marker detection then cwd only when the git lookup fails.
    """
    proc: asyncio.subprocess.Process | None = None
    start = Path.cwd()
    try:
        db_path = Path(services.provider.db_path)
        start = db_path if db_path.is_dir() else db_path.parent
        proc = await asyncio.create_subprocess_exec(
            "git",
            "-C",
            str(start),
            "rev-parse",
            "--show-toplevel",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
        if proc.returncode == 0:
            return Path(stdout.decode("utf-8", errors="replace").strip())
    except Exception:
        from loguru import logger as _log

        _log.debug("git rev-parse failed from {}, falling back", start, exc_info=True)
    finally:
        if proc is not None and proc.returncode is None:
            proc.kill()
            await proc.wait()

    # Fallback: project markers, then bare cwd
    from chunkhound.utils.project_detection import find_project_root

    try:
        return find_project_root(None)
    except SystemExit:
        return Path.cwd()


async def _inject_diff_service(
    services: DatabaseServices,
    effective_commit_range: str,
    vector_source: str,
    embedding_manager: Any,
) -> DatabaseServices:
    """Build a streaming transient search service for a git revision range."""
    if vector_source not in ("diff", "db", "both"):
        raise ValueError(
            f"Invalid vector_source: {vector_source!r}. Must be 'diff', 'db', or 'both'."
        )

    # Local imports avoid circular dependency: tools → git_diff → (nothing in tools)
    from chunkhound.core.git_diff import (
        stream_diff_to_chunks,
        stream_git_diff_fragments,
    )
    from chunkhound.services.transient_search_service import TransientSearchService

    _cwd = await _git_cwd_from_services(services)

    async def chunk_stream() -> AsyncIterator[list[Any]]:
        fragments = stream_git_diff_fragments(effective_commit_range, cwd=_cwd)
        batch: list[Any] = []
        async for chunk in stream_diff_to_chunks(
            fragments, max_chunk_chars=MAX_DIFF_CHUNK_CHARS
        ):
            batch.append(chunk)
            if len(batch) == _TRANSIENT_BATCH_SIZE:
                yield batch
                batch = []
        if batch:
            yield batch

    diff_service = TransientSearchService(
        original=services.search_service,
        chunk_stream=chunk_stream,
        vector_source=vector_source,
        embedding_manager=embedding_manager,
        vector_cache=_TRANSIENT_VECTOR_CACHE,
        source_revision=effective_commit_range,
    )
    return services._replace(
        provider=_DiffResearchProvider(services.provider),
        search_service=diff_service,
    )


def search_scope(
    chunk_types: Sequence[str] | None, languages: Sequence[str] | None
) -> tuple[list[str] | None, list[str] | None]:
    """The chunk type and language filters of a search, normalized.

    An unknown value raises, as it would match nothing and look like an empty
    result.
    """

    def check(
        name: str, values: Sequence[str] | None, enum: type[ChunkType] | type[Language]
    ) -> list[str] | None:
        if not values:
            return None
        wanted = [value.strip().lower() for value in values]
        valid = {member.value for member in enum}
        if unknown := sorted(set(wanted) - valid):
            raise ValueError(
                f"Unknown {name}: {', '.join(unknown)}. "
                f"Valid values: {', '.join(sorted(valid))}."
            )
        return wanted

    return check("chunk_types", chunk_types, ChunkType), check(
        "languages", languages, Language
    )


@register_tool(
    description=SEARCH_DESCRIPTION,
    requires_embeddings=False,
    name="search",
)
async def search_impl(
    services: DatabaseServices,
    embedding_manager: EmbeddingManager | None,
    type: Literal["regex", "semantic"],
    query: str,
    path: str | None = None,
    page_size: int = 10,
    offset: int = 0,
    commit_range: str | None = None,
    commit_hash: str | None = None,
    last_n_commits: int | None = None,
    vector_source: str = "diff",
    strategy: Literal["single_hop", "multi_hop"] | None = None,
    chunk_types: list[str] | None = None,
    languages: list[str] | None = None,
) -> SearchResponse:
    """Unified search dispatching to regex or semantic based on type.

    Args:
        services: Database services bundle
        embedding_manager: Embedding manager (required for semantic type)
        type: Search mode — "regex" for exact pattern matching, "semantic" for meaning-based similarity
        query: For regex: a regex pattern like "def authenticate" or "class.*Handler". For semantic: a natural language concept like "retry logic" or "database connection pooling"
        path: Optional relative subdirectory to restrict search scope, e.g. "src/auth" or "lib/payments" (no leading slash)
        page_size: Number of results per page (1-100)
        offset: Starting offset for pagination
        commit_range: Optional git revision range (e.g. 'HEAD~10..HEAD', 'v1.0..v2.0'). When provided with type='semantic', searches changed code in that range.
        commit_hash: Single commit hash — searches only that commit's diff (equivalent to '<hash>^..<hash>').
        last_n_commits: Integer shorthand — searches the last N commits reachable from HEAD (merge commits count; a value above the available history is clamped to the full history; the CLI prints a warning, MCP callers see no notice; with merged branches the range can include substantially more than N commits, up to ~100 extra in a large repository, from the merged branches or the mainline).
        vector_source: Controls search scope when commit input given. 'diff' (default) searches only changed code. 'both' merges diff and DB results. 'db' ignores commit input and searches DB only.
        strategy: Semantic search strategy. Omit it to choose by provider: multi-hop expansion with reranking when the provider can rerank, else single-hop. 'single_hop' runs one vector search with no expansion or reranking — sub-second, for callers that rerank results themselves. 'multi_hop' forces expansion with reranking; if the provider cannot rerank, the service logs a warning and uses single-hop. Cannot be combined with commit_range, commit_hash or last_n_commits unless vector_source='db'. A valid value has no effect for type='regex'; an invalid value raises.
        chunk_types: Only return chunks of these types, e.g. ["function", "method", "class"]. An unknown type raises with the list of valid ones. Cannot be combined with commit_range, commit_hash or last_n_commits unless vector_source='db'.
        languages: Only return chunks of files in these languages, e.g. ["python", "typescript"]. Same rules as chunk_types.

    Returns:
        Dict with 'results' and 'pagination' keys

    Raises:
        ValueError: If type or strategy is invalid, if strategy is combined
            with a commit input and vector_source is not 'db', or if semantic
            search lacks an embedding provider
    """
    # Validate type parameter
    if type not in ("semantic", "regex"):
        raise ValueError(
            f"Invalid search type: '{type}'. Must be 'semantic' or 'regex'."
        )
    if strategy not in (None, "single_hop", "multi_hop"):
        raise ValueError(
            f"Invalid search strategy: '{strategy}'. "
            "Must be 'single_hop' or 'multi_hop'."
        )

    chunk_types, languages = search_scope(chunk_types, languages)

    # Validate and constrain parameters
    page_size = max(1, min(page_size, 100))
    offset = max(0, offset)

    effective_commit_range = await _resolve_commit_range(
        commit_range, commit_hash, last_n_commits, services
    )

    # The diff index has no chunk types or languages to filter on. Refuse the
    # filters with a commit input (for regex too, which otherwise ignores the
    # commit input) unless the search stays in the DB.
    if (
        (chunk_types or languages)
        and effective_commit_range is not None
        and vector_source != "db"
    ):
        raise ValueError(
            "chunk_types/languages cannot be combined with commit_range/"
            "commit_hash/last_n_commits unless vector_source='db'."
        )

    # The diff search path has no strategies, so it cannot honor one.
    # vector_source='db' skips the diff path, so the strategy applies there.
    # 'both' runs the DB half (which would honor it) and the diff half (which
    # cannot); rather than apply the strategy to one half only, refuse it, as
    # for 'diff'. This differs from the CLI, which refuses --single-hop/
    # --multi-hop with any commit input.
    if (
        type == "semantic"
        and strategy is not None
        and effective_commit_range is not None
        and vector_source != "db"
    ):
        raise ValueError(
            "strategy cannot be combined with commit_range/commit_hash/"
            "last_n_commits unless vector_source='db'."
        )

    if type == "semantic":
        # Validate embedding manager for semantic search
        if not embedding_manager or not embedding_manager.list_providers():
            raise ValueError(
                "Semantic search requires embedding provider. "
                "Configure via .chunkhound.json or CHUNKHOUND_EMBEDDING__API_KEY. "
                "Use type='regex' for pattern-based search without embeddings."
            )

    if (
        effective_commit_range is not None
        and type == "semantic"
        and vector_source != "db"
    ):
        services = await _inject_diff_service(
            services, effective_commit_range, vector_source, embedding_manager
        )

    if type == "semantic":
        # Get default provider/model
        try:
            provider_obj = embedding_manager.get_provider()
            provider_name = provider_obj.name
            model_name = provider_obj.model
        except ValueError:
            raise ValueError("No default embedding provider configured.")

        # Perform semantic search
        results, pagination = await services.search_service.search_semantic(
            query=query,
            page_size=page_size,
            offset=offset,
            provider=provider_name,
            model=model_name,
            path_filter=path,
            force_strategy=strategy,
            chunk_types=chunk_types,
            languages=languages,
        )
    else:  # regex
        # Perform regex search; pass query so results are scored by cosine similarity
        results, pagination = await services.search_service.search_regex_async(
            pattern=query,
            page_size=page_size,
            offset=offset,
            path_filter=path,
            query=query,
            chunk_types=chunk_types,
            languages=languages,
        )

    # Convert file paths to native platform format
    native_results = _convert_paths_to_native(results)

    response: dict[str, Any] = {"results": native_results, "pagination": pagination}
    return cast(SearchResponse, response)


@register_tool(
    description=DAEMON_STATUS_DESCRIPTION,
    requires_embeddings=False,
    name="daemon_status",
)
async def daemon_status_impl(
    scan_progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return backend-neutral daemon and realtime status."""
    return derive_daemon_status(scan_progress)


@register_tool(
    description=CODE_RESEARCH_DESCRIPTION,
    requires_embeddings=True,
    requires_llm=True,
    requires_reranker=True,
    name="code_research",
)
async def deep_research_impl(
    services: DatabaseServices,
    embedding_manager: EmbeddingManager,
    llm_manager: LLMManager | None,
    query: str,
    progress: Any = None,
    path: str | None = None,
    config: Config | None = None,
    commit_range: str | None = None,
    commit_hash: str | None = None,
    last_n_commits: int | None = None,
    vector_source: str = "diff",
    previous_query: str | None = None,
) -> dict[str, Any]:
    """Core deep research implementation.

    Args:
        services: Database services bundle
        embedding_manager: Embedding manager instance
        llm_manager: LLM manager instance
        query: Natural language question about codebase architecture or behavior, e.g. "how does authentication work end-to-end?" or "explain the request lifecycle"
        progress: Optional Rich Progress instance for terminal UI (None for MCP)
        path: Optional relative subdirectory to restrict analysis scope, e.g. "src/auth" or "lib/payments" (no leading slash)
        config: Application configuration (optional, defaults to environment config)
        commit_range: Optional git revision range (e.g. 'HEAD~10..HEAD', 'v1.0..v2.0'). When provided, research incorporates code changed in that range.
        commit_hash: Single commit hash — researches only that commit's diff (equivalent to '<hash>^..<hash>').
        last_n_commits: Integer shorthand — researches the last N commits reachable from HEAD (merge commits count; a value above the available history is clamped to the full history; the CLI prints a warning, MCP callers see no notice; with merged branches the range can include substantially more than N commits, up to ~100 extra in a large repository, from the merged branches or the mainline).
        vector_source: Controls search scope when commit input given. 'diff' (default) researches only changed code. 'both' merges diff and DB results. 'db' ignores commit input and uses DB only.
        previous_query: Prior query for follow-up framing (optional). When set, the synthesis stage frames the answer in the prior topic's context. Does not affect which code is searched or retrieved.

    Returns:
        Dict with answer and metadata

    Raises:
        ValueError: If LLM, embeddings, or reranker are not configured
    """
    validate_research_prerequisites(embedding_manager, llm_manager)

    effective_commit_range = await _resolve_commit_range(
        commit_range, commit_hash, last_n_commits, services
    )

    if effective_commit_range is not None and vector_source != "db":
        services = await _inject_diff_service(
            services, effective_commit_range, vector_source, embedding_manager
        )

    # Create default config from environment if not provided
    if config is None:
        config = Config.from_environment()
    # Empty-string → None coercion at the surface boundary, so every downstream
    # consumer sees the two-valued "real string or None" contract.
    previous_query = previous_query or None

    # Create code research service using factory (v1 or v2 based on config)
    # This ensures followup suggestions automatically update if tool is renamed
    research_service = ResearchServiceFactory.create(
        config=config,
        db_services=services,
        embedding_manager=embedding_manager,
        llm_manager=llm_manager,
        tool_name="code_research",
        progress=progress,
        path_filter=path,
    )

    result = await research_service.deep_research(query, previous_query=previous_query)
    return result


@register_tool(
    description=WEBSEARCH_DESCRIPTION,
    requires_embeddings=True,
    requires_llm=True,
    requires_reranker=True,
    name="websearch",
)
async def websearch_impl(
    embedding_manager: EmbeddingManager,
    llm_manager: LLMManager | None,
    config: Config | None,
    query: str,
    limit: int = 30,
    previous_query: str | None = None,
) -> str:
    """Search the web, fetch results, and run deep research over them.

    Fetched pages remain in memory and are searched by the shared transient
    search pipeline.

    Args:
        embedding_manager: Embeds fetched page chunks in process.
        llm_manager: Used to expand the user query into 3 engine-optimized
            variants via the utility LLM. When None (no LLM configured), the
            expander falls back to a single-query dispatch.
        config: Application configuration; falls back to environment.
        query: Natural-language or keyword query for the search engines.
        previous_query: Previous query to build context and chain knowledge (optional).
        limit: Number of results to fetch. Clamped to [1, 100]. Default 30.

    Returns:
        Markdown research answer plus an optional fetch-warning block.
    """
    from chunkhound.mcp_server.common import MCPError
    from chunkhound.utils.websearch_core import clamp_limit, websearch_timeout
    from chunkhound.utils.websearch_pipeline import (
        EmptyWebSearchError,
        NoPagesFetchedError,
        run_websearch,
    )

    if config is None:
        config = Config.from_environment()
    # Empty-string → None coercion at the surface boundary, so every
    # downstream consumer sees the two-valued "real string or None" contract.
    previous_query = previous_query or None

    limit = clamp_limit(limit)
    timeout_s = websearch_timeout()

    from chunkhound.utils.websearch_backends import AllEnginesError

    try:
        research_result, warnings = await run_websearch(
            query,
            limit=limit,
            config=config,
            embedding_manager=embedding_manager,
            llm_manager=llm_manager,
            previous_query=previous_query,
            timeout_s=timeout_s,
        )
    except EmptyWebSearchError as e:
        raise MCPError(str(e).split(" — ", 1)[0]) from e
    except urllib.error.HTTPError as e:
        raise MCPError(f"Web search failed: HTTP {e.code} {e.reason}") from e
    except urllib.error.URLError as e:
        raise MCPError(f"Web search failed: {e.reason}") from e
    except AllEnginesError as e:
        raise MCPError(str(e)) from e
    except TimeoutError as e:
        raise MCPError(str(e)) from None
    except asyncio.CancelledError:
        raise
    except NoPagesFetchedError as e:
        raise MCPError(str(e)) from e
    except Exception as exc:
        extra = _format_fetch_warnings(getattr(exc, "websearch_warnings", []))
        raise MCPError(f"Web research failed: {exc}{extra}") from exc
    answer = str(research_result.get("answer", "")).rstrip()
    return f"{answer}{_format_fetch_warnings(warnings)}"


@register_tool(
    description=FETCHURL_DESCRIPTION,
    requires_llm=True,
    requires_reranker=True,
    name="fetchurl",
)
async def fetchurl_impl(
    embedding_manager: EmbeddingManager,
    llm_manager: LLMManager,
    config: Config | None,
    url: str,
    query: str = "",
) -> str:
    """Fetch a URL and return a focused Markdown answer.

    Args:
        embedding_manager: Injected; used to obtain the reranker-capable embedding provider.
        llm_manager: Injected; used for the extraction call.
        config: Injected; used for fetchurl thresholds and retry policy.
        url: Absolute http:// or https:// URL. file://, ftp://, data:, and hosts
            resolving to loopback / private / link-local addresses are rejected.
        query: Optional question. When set, focuses extraction; enables rerank+elbow
            path on pages exceeding fetchurl.rerank_threshold_tokens.
    """
    from chunkhound.mcp_server.common import MCPError
    from chunkhound.utils.fetchurl import FetchUrlError, run_fetchurl
    from chunkhound.utils.ssrf import SsrfBlockedError

    # Reranker availability is gated upstream: requires_reranker=True on the
    # @register_tool decorator hides fetchurl from tools/list and makes the
    # MCP dispatcher raise before we get here (see mcp_server/common.py and
    # mcp_server/base.py).
    if config is None:
        config = Config.from_environment()

    warnings: list[str] = []
    try:
        answer = await run_fetchurl(
            url,
            query,
            config,
            embedding_manager.get_provider(),
            llm_manager,
            warning_callback=warnings.append,
            verbose_log=None,
        )
    except TimeoutError as e:
        raise MCPError("fetchurl timed out") from e
    except (FetchUrlError, SsrfBlockedError) as e:
        raise MCPError(f"fetchurl failed: {e}") from e
    except urllib.error.HTTPError as e:
        raise MCPError(f"fetchurl failed: HTTP {e.code} {e.reason}") from e
    except urllib.error.URLError as e:
        raise MCPError(f"fetchurl failed: {e.reason}") from e
    # ValueError = fetch_url_to_content content-type / empty-body reject.
    except (ssl.SSLError, ValueError) as e:
        raise MCPError(f"fetchurl failed: {e}") from e
    return f"{answer}{_format_fetch_warnings(warnings)}"


# =============================================================================
# Tool Execution
# =============================================================================


async def execute_tool(
    tool_name: str,
    services: Any,
    embedding_manager: Any,
    arguments: dict[str, Any],
    scan_progress: dict | None = None,
    llm_manager: Any = None,
    config: Config | None = None,
) -> dict[str, Any] | str:
    """Execute a tool from the registry with proper argument handling.

    Args:
        tool_name: Name of the tool to execute
        services: DatabaseServices instance
        embedding_manager: EmbeddingManager instance
        arguments: Tool arguments from the request
        scan_progress: Optional scan progress from MCPServerBase
        llm_manager: Optional LLMManager instance for code_research
        config: Optional Config instance for research service factory

    Returns:
        Tool execution result

    Raises:
        ValueError: If tool not found in registry
        Exception: If tool execution fails
    """
    if tool_name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {tool_name}")

    tool = TOOL_REGISTRY[tool_name]

    # Build kwargs by inspecting function signature and mapping available arguments
    sig = inspect.signature(tool.implementation)
    kwargs: dict[str, Any] = {}

    for param_name in sig.parameters.keys():
        # Map infrastructure parameters
        if param_name == "services":
            kwargs["services"] = services
        elif param_name == "embedding_manager":
            kwargs["embedding_manager"] = embedding_manager
        elif param_name == "llm_manager":
            kwargs["llm_manager"] = llm_manager
        elif param_name == "scan_progress":
            kwargs["scan_progress"] = scan_progress
        elif param_name == "config":
            kwargs["config"] = config
        elif param_name == "progress":
            # Progress parameter for terminal UI (None for MCP mode)
            kwargs["progress"] = None
        elif param_name in arguments:
            # Tool-specific parameter from request
            kwargs[param_name] = arguments[param_name]
        # If parameter not found and has default, it will use the default

    # Execute the tool
    result = await tool.implementation(**kwargs)

    # Handle special return types
    if tool_name == "code_research":
        # Code research returns dict with 'answer' key - return raw markdown string
        if isinstance(result, dict):
            query_arg = arguments.get("query", "unknown")
            fallback = (
                "Research incomplete: Unable to analyze "
                f"'{query_arg}'. "
                "Try a more specific query or check that relevant code exists."
            )
            answer = result.get("answer", fallback)
            return str(answer)

    # search tool renders dict → lean markdown for MCP, with markdown-based token limiting
    if tool_name == "search":
        if isinstance(result, dict):
            search_type = arguments.get("type", "regex")
            results_list = list(result.get("results", []))
            pagination = dict(result.get("pagination", {}))
            md = _format_search_results_within_token_limit(
                results_list, pagination, search_type
            )
            ignored = [
                name
                for name in ("commit_range", "commit_hash", "last_n_commits")
                if arguments.get(name) is not None
            ]
            if search_type == "regex" and ignored:
                md = (
                    "> **Warning:** Regex search ignores git diff params "
                    f"({', '.join(ignored)}); searching the indexed corpus instead.\n\n"
                    + md
                )
            return md

    # String return types (e.g., websearch) pass through directly as markdown
    if isinstance(result, str):
        return result

    # Convert result to dict if it's not already
    if hasattr(result, "__dict__"):
        return dict(result)
    elif isinstance(result, dict):
        return result
    else:
        return {"result": result}
