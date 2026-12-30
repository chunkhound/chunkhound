# Changelog

All notable changes to ChunkHound will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking Changes

### Added
- **OAuth 2.0 authentication for the LLM provider.** `llm.auth_method` now accepts `oauth` beside the default `api_key`, which signs in to the identity provider bound to the `llm.provider` gateway (provider settings go in `llm.oauth_options`). The built-in `truefoundry` provider implements the device-code flow with an https-only, allow-listed verification URL; the OpenAI-compatible LLM path takes its bearer token from `auth.get_token`, so a silently rotated token is used on the next request without rebuilding the client. Contradictory settings — an `api_key` together with `auth_method: "oauth"`, OAuth settings under `api_key`, or `oauth` on a gateway with no identity provider — are rejected when the config loads, before any network call. Configured through `CHUNKHOUND_LLM_AUTH_METHOD` / `CHUNKHOUND_LLM_OAUTH_OPTIONS__*` and the matching `--llm-auth-method` / `--llm-oauth-option` flags. Existing configs are unchanged: `auth_method` defaults to `api_key`. The interactive login surface is the `chunkhound auth` command group: `auth login [provider]` drives the device flow and stores the credential, `auth status [provider]` reports the stored credential, its identity and expiry without any network call, and `auth logout [provider]` removes it; the provider defaults to the one the configured gateway uses. A custom provider class names the gateway it serves with a `gateway` attribute. `index` and `mcp` never prompt: they refresh the token silently or fail with a message that names the login command.
- **Sidehop LLM provider** — OpenAI-compatible provider at `https://api.sidehop.com/v1`; set `CHUNKHOUND_LLM_PROVIDER=sidehop` and choose a model ID.
- **GMI Cloud LLM provider** — OpenAI-compatible provider at `https://api.gmi-serving.com/v1`; set `CHUNKHOUND_LLM_PROVIDER=gmicloud` and choose a model ID.
- **Flatkey LLM provider** — OpenAI-compatible provider at `https://router.flatkey.ai/v1`; set `CHUNKHOUND_LLM_PROVIDER=flatkey` and choose a model ID.
- **Xindu LLM provider** — OpenAI-compatible provider at `https://xindu.xyz/v1`; set `CHUNKHOUND_LLM_PROVIDER=xindu` and choose a model ID.
- **HaryAI LLM provider** — OpenAI-compatible provider at `https://api.haryai.com/v1`; set `CHUNKHOUND_LLM_PROVIDER=haryai` and choose a model ID.
- **Voight LLM provider** — OpenAI-compatible provider at `https://gateway.voight.xyz/v1`; set `CHUNKHOUND_LLM_PROVIDER=voight` and choose a model ID.
- **Opt-in Rust realtime indexing consumer (experimental).** `indexing.realtime_consumer` now accepts `rust` beside the default `python`. With the flag set — via config, `CHUNKHOUND_INDEXING__REALTIME_CONSUMER=rust`, or `--realtime-consumer rust` — the producer hands filesystem events straight to a native consumer thread (no asyncio queue hop): debounce, dedup, retry and batching run in Rust, and each flush runs one batch through the same native pipeline the bulk `chunkhound index` path uses, with the database handed over for the duration. Folder create/delete/rename events are reconciled against the database (files on disk are re-indexed, rows no longer on disk are deleted). `daemon_status` reports the consumer under `rust_consumer`. The default is unchanged: with `python`, nothing on this path runs. This milestone keeps embedding parity with the Python consumer; the chunk-diff port that preserves embeddings for unchanged chunks follows separately.
- **Native path deletion for realtime folder reconciliation.** `chunkhound_native.delete_paths` deletes exact database path keys and every row under directory prefixes; a prefix matches only complete path segments (`sub` matches `sub/...` but not `sub2/...`), and a prefix that cannot be normalized below the project root is an error. It returns the number of `files` rows actually removed, deletes in batches of 500 paths, and checks the cancellation token between batches.

### Changed

### Deprecated

### Removed

### Fixed
- **C and C++ definitions have chunks of their own.** Many functions, members, operators, constructors, destructors, prototypes, function-like macros, `using` aliases, concepts and template specializations were missing or unnamed. `#define` constants are now `macro` chunks instead of `function` chunks, and macros have `kind: macro` in their metadata. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **MATLAB scripts and comments are indexed.** Only functions, classes and top-level assignments to an `UPPER_CASE` name were, so a script without functions could be missing from the index altogether, and the help text above a function always was. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **Two clients starting at the same moment no longer crash on Windows.** If an earlier daemon had left its lock file behind, for example after a crash or a restart of the computer, both clients tried to delete it, and one could stop with `PermissionError: [WinError 5] Access is denied`.
- **Starting one project no longer blocks the others on Windows.** When several projects started together, the lock that lets them start one at a time was sometimes left behind. Every other project then failed to start after 60 seconds, until the first one was closed. A client could also stop with `PermissionError` while taking that lock.
- **Vue, JSON and TOML chunks have the right text in files with non-ASCII characters.** Byte offsets were used to cut a string, so every accent, CJK character or emoji shifted the text of everything after it. A Vue file with Chinese text in its template could lose its script chunks. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **PowerShell code outside functions and classes is indexed.** The `param` block and top-level statements of a `.ps1` file were left out, so a script without functions could end up with only its first comment in the index. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **Merged and split chunks match the source lines they point at.** Merging two chunks joined their texts, which repeated the lines their ranges share and dropped the lines between them, so a search hit could show a comment block twice. `start_byte`/`end_byte` also counted characters instead of bytes, parts of a split chunk had estimated line numbers, and leading blank lines shifted every line number in a file. YAML files have their own parser and are unchanged. Re-index to refresh stored chunks. (#715)
- **C, C++ and Metal functions that return a pointer or reference are indexed as functions.** `list *listCreate(void) {...}` got no function chunk: only its body was indexed, as an anonymous `block_line_N` without the name and signature. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **C# fields, events, operators, indexers and destructors are indexed under their own names, and records as classes.** A field or local variable was indexed as `field_line_N` or `local_line_N`, the other members got no chunk of their own, and a record was typed as a function. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **Embeddings truncated with `client_side_truncation` are normalized again when indexing.** The Rust pipeline cut each vector to `output_dims` without rescaling it to unit length, unlike the Python providers that embed search queries, so L2 and inner-product distances were wrong (cosine search was not affected). Indexes built with `client_side_truncation` keep their old vectors until `chunkhound index --force-reindex` re-embeds them. (#713)
- **Script chunks of Vue files point at the right lines.** Their start and end line were one too high. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **Search results show the right lines after a live update.** When an edit moved code without changing its text, realtime indexing kept the old line numbers and byte offsets of that code. Moved chunks are now deleted and stored again at their new position, and embedded again, as a full index run does.
- **The first key of a YAML list item is indexed with its own line and text.** `- name: web` was stored with the text of an unrelated line near the top of the file, and the last key of an item also contained the start of the next one. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **YAML key paths are right in files with `---` markers.** The first key of a document was put in front of the other top-level keys, so `metadata.name` was indexed as `kind.metadata.name`. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **One non-ASCII file name no longer hides a Git repository's other files on Windows.** Git's output was decoded with the system code page instead of UTF-8. On cp950, for example, one committed file with a Chinese name could leave only the untracked files in the index, or drop a whole repository from a multi-repo workspace, without a warning. On Linux, a name that is not valid UTF-8 made the listing fail.
- **PDF chunks after a page with only short paragraphs point at the right lines.** The lines of such a page, for example a title page, were counted twice, so its chunk ended too late and every later chunk was shifted down. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **Config excludes that end in `/**` skip the directory itself, and more nested repositories are indexed.** A config exclude such as `**/dist/**` now skips the directory itself unless a config pattern starts with `!`. Repositories below a directory ignored by its own repository's rules are now indexed, however deep they are: with `gitignore_backend` set to `libgit2` for `.gitignore` rules, and with the default `python` backend for a config exclude that matches only relative to that repository. With the `python` backend, a directory ignored by `.gitignore` is still skipped with everything in it. A file that a config `!` pattern re-includes below an excluded directory, such as `!cache/keep.py` with `cache/`, is now found as well. (#794)
- **TOML chunks are named after their own key.** Every chunk of a file had the same name, taken from its `name` or first key, so all of a `pyproject.toml` was `definition_<project>`. Names are now dotted paths such as `tool.ruff.line-length`, and `[[array]]` tables get chunks of their own. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.
- **TypeScript interfaces, type aliases and abstract classes are indexed without `export`.** Only the exported ones got a chunk, so file-local types and most of a `.d.ts` file were missing from the index. Existing indexes keep the old chunks until the file changes or `chunkhound index --force-reindex` is run.

### Security
- **Creating an embedding provider no longer logs model names.** The debug message for a new OpenAI, Azure OpenAI or VoyageAI provider printed the model, rerank model, Azure deployment and API version as configured, and those strings can hold credentials or internal names. It now only says whether the optional ones are set. (#749)
- **Chrome-backed `websearch` and `fetchurl` validate intercepted navigation and resource requests.** Chrome pauses these requests while their destinations are checked, and requests that fail validation are blocked. This check covers the traffic Chrome exposes through its Fetch interception API. (#476)

## [7.0.0] - 2026-12-22

### Breaking Changes
- **The native `chunkhound_native.scan_files` function is replaced by `scan_files_with_errors`.** The new function returns `(files, walk_error_count)` instead of just the file list, so batch indexing can refuse to delete orphaned DB rows when the scanner tolerated an unreadable subtree. Callers that only need the paths take the first element; the `scan_files` name is gone from the native module.
- **LanceDB is removed; DuckDB is the only supported database backend.** The LanceDB connector, its `provider: "lancedb"` setting, `CHUNKHOUND_DATABASE__PROVIDER=lancedb`, `--database-provider lancedb`, and the `database.lancedb_index_type` / `database.lancedb_optimize_fragment_threshold` options are gone. Any other provider value now fails at startup with an "Unsupported database provider" error instead of falling back to DuckDB. An existing `.lancedb` index directory — or a project that still has one beside the new index — is rejected rather than silently re-indexed: delete it and run `chunkhound index` to build a DuckDB index. That re-index re-parses and re-embeds everything, so budget for the embedding cost. The `lancedb`, `pylance`, and `pyarrow` dependencies are no longer installed, which also retires the Windows `pyarrow<24` pin and its CI workaround. `pandas` stays: it is not LanceDB-only — DuckDB's Python client binds embedding vectors through it at runtime.
- **The Python bulk-index path is gone.** `CHUNKHOUND_USE_RUST` no longer exists; the Rust pipeline is the only bulk-index implementation, and `chunkhound index` uses it for every DuckDB file name (including `--db foo.duckdb`). `batch_processor.py`, the Python change-detection pass, Python-side orphan cleanup, and the HNSW drop/rebuild bracketing in `DirectoryIndexingService` are deleted — Rust owns all four. Rust's orphan cleanup is now scoped to the directory being indexed, so reindexing a subdirectory no longer deletes rows outside it. Realtime indexing (single-file updates while watching) still runs through Python, but now parses through the same pipeline parser as bulk indexing, so it honors the same `indexing.index_unknown_files` and `indexing.config_file_size_threshold_kb` gates instead of a fixed 20 KB threshold. In-memory (`:memory:`) databases are rejected for bulk indexing, because the Rust pipeline opens its own DuckDB connection and cannot share one.

### Added
- **`mcp.realtime_indexing` turns off realtime indexing in the MCP server.** Setting it to `false` was previously accepted and ignored, so stdio, HTTP and the daemon still watched the project, scanned it at startup and, with Watchman, could not start when the sidecar failed. With it off (also `CHUNKHOUND_MCP__REALTIME_INDEXING=false`), the server serves the existing index; while the index is empty, `daemon_status` says to stop the server and run `chunkhound index`. (#686)

### Changed
- **Homepage rebuilt** — The landing page is repositioned for people working in unfamiliar codebases: a new hero, software-factory and deployment sections, refreshed brand copy, and regenerated logo and favicon assets. (#685)

### Fixed
- **MCP stdio no longer drops the session on a request larger than 64 KiB (Linux and macOS).** The stdin reader used asyncio's default 64 KiB line limit, so a longer JSON-RPC line (for example a `search` call with a long query) made the daemon proxy exit with `ValueError` and the `--no-daemon` server stop without replying. Lines up to the 100 MB IPC frame cap are now read; Windows was not affected.
- **A tolerated walk error no longer authorises orphan deletion.** The native scanner tolerates an unreadable subtree as long as other files were found. Batch indexing now records that discovery was incomplete (the native scan's walk-error count, or a git/non-repo enumeration failure) and skips orphan cleanup for the run, so a file that could not be read is never treated as deleted. Previously the Rust differ removed every in-scope DB row it did not discover. The startup profile's `orphaned_cleaned` and `cleanup_ms` now report Rust's real cleanup count and duration instead of a hardcoded `0`.
- **Compaction preserves non-cosine HNSW metrics and custom index names.** Compacting a DuckDB index no longer resets the HNSW distance metric (for example `l2sq` or `ip`) or a custom index name to the defaults, so a compaction cannot silently change search scoring. (#704)
- **The daemon re-publishes its discovery lock if it disappears.** A daemon whose lock file or registry entry vanished while serving now rewrites them with the same pid, socket path, and auth token, instead of letting the next proxy start a second daemon that crashes on the already-held database. The check is cancelled first during shutdown, so it can never re-publish after the lock is removed. (#484)

### Removed
- **The `chunkhound autodoc` command is removed.** The AutoDoc site generator is being retired in stages (#689); this release unregisters the subcommand and drops its CLI reference entry and tests, so `chunkhound autodoc` no longer runs. (#700)

## [6.3.0] - 2026-12-20

### Breaking Changes
- **Custom `indexing.include` lists now merge with (not replace) the built-in default patterns.** A user-supplied include list — via CLI `--include`, `CHUNKHOUND_INDEXING__INCLUDE`, or `indexing.include` in config files — extends the default pattern set (all supported file types, defaults first, then user patterns, deduplicated) instead of replacing it. A project can no longer restrict indexing to only its own patterns by passing `--include`; use `--exclude` for the complementary restriction. An explicit empty include list now indexes the default supported file types rather than nothing. Files with unrecognised extensions still require `--index-unknown-files` to be indexed.
- **Python 3.14 is the only supported version.** Python 3.13 and older are unsupported. An existing install on an older interpreter stays on the last release that supports it until `uv tool upgrade --python 3.14 chunkhound`. A new install is `uv tool install chunkhound`. The daemon and the Watchman Python bridge always start with `-P`. TOML parsing uses `tomllib`. Realtime indexing requires watchdog 7.1.1.

### Added
- **bf16.ai LLM provider** — Set `CHUNKHOUND_LLM_PROVIDER=bf16` and an explicit model ID from `GET https://api.bf16.ai/v1/models`. The configurator preselects `deepseek/deepseek-v4.1-flash-uncensored`.
- **Kunavo LLM provider** — Set `CHUNKHOUND_LLM_PROVIDER=kunavo` and an explicit chat model ID. The configurator preselects `claude-haiku-4-5`.
- **Hopscotch LLM provider** — OpenAI-compatible provider at `https://api.hopscotchlabs.ai/v1`; set `CHUNKHOUND_LLM_PROVIDER=hopscotch` and choose a model ID.
- **Atlara LLM provider** — OpenAI-compatible provider at `https://api.atlara.ai/v1`; set `CHUNKHOUND_LLM_PROVIDER=atlara` and choose a model ID.
- **WorldRouter LLM provider** — OpenAI-compatible provider at `https://inference-api.worldrouter.ai/v1`; set `CHUNKHOUND_LLM_PROVIDER=worldrouter` and choose a model ID.
- **airub LLM provider** — OpenAI-compatible provider at `https://api.airub.ru/v1`; set `CHUNKHOUND_LLM_PROVIDER=airub` and choose a model ID.
- **Infer LLM provider** — OpenAI-compatible provider at `https://infer.flow7.org/v1`; set `CHUNKHOUND_LLM_PROVIDER=infer` and choose a model ID.
- **Morse LLM provider** — OpenAI-compatible provider at `https://inference.trymorse.ai/v1`; set `CHUNKHOUND_LLM_PROVIDER=morse` and choose a model ID.
- **TeamoRouter LLM provider** — OpenAI-compatible provider at `https://api.teamorouter.com/v1`; set `CHUNKHOUND_LLM_PROVIDER=teamorouter` and choose a model ID.
- **LLMTR LLM provider** — OpenAI-compatible provider at `https://llmtr.com/v1`; set `CHUNKHOUND_LLM_PROVIDER=llmtr` and choose a model ID.
- **Antigravity CLI provider** — Research via the local `agy` / `antigravity` CLI binary; set `CHUNKHOUND_LLM_PROVIDER=antigravity-cli`.
- **Native database coordination API** — `chunkhound_native` exposes cross-process `DatabaseLease`/`InstallLease` (`acquire_database_lease`, `acquire_install_lease`), an interruption-safe install transaction, typed `Database*Error` exceptions, and `PipelineCancellationToken`/`PipelineCancelledError`. DuckDB `open()` and `read_file_states()` now hold a shared lease. Nothing in Python calls the new API yet. Both now create the index directory and a `.chunkhound.lock` sidecar next to the database before reading, so read-only index locations are no longer supported by the native pipeline.
- **Native pipeline cancellation** — `IndexingPipeline.run()` takes an optional `cancellation_token` (`PipelineCancellationToken`, single-use). Cancelling it stops the diff, parse, embed and store stages and raises `PipelineCancelledError`; replacements already prepared are committed, indexes are restored, and `token.cleanup_complete` reports whether the database was closed cleanly. Embedding retries and backoff sleeps stop at cancellation instead of finishing first; a request already in flight is not interrupted, so cancellation can take up to the provider request timeout, and a Python embed callback is never interrupted. `run()` now holds a shared database lease for the whole run, so it fails with `DatabaseBusyError` while an install lease is held. A token is consumed by the first `run()` that receives it, even one that then fails with `DatabaseBusyError`, so retry with a new token. A Python embed callback error now appears in `report.errors` as `embedding provider error: <message>`. Nothing in Python passes a token yet.
- **Multi-engine websearch with failover** — `websearch` no longer depends on a single DuckDuckGo scraping path. Engines are configurable via the `websearch` config section (or `CHUNKHOUND_WEBSEARCH_*` env vars): `backends` (ordered list, default `["duckduckgo","bing"]`), `selection` (`priority` or `random_healthy`), and `cooldown_seconds` (default 900). A refused engine (challenge/bot wall) now fails over to the next healthy engine instead of failing the whole search; a query with no hits reports "no results" distinctly from a refusal. New CLI flags `--websearch-backends`, `--websearch-selection`, and `--websearch-cooldown-seconds` mirror the env vars; `pydantic-settings>=2.7.0` is now required. Engine (search) requests moved to `curl_cffi` (libcurl TLS fingerprint), which presents a browser TLS fingerprint; page fetching still uses urllib.
- **Rust ignore matcher serves every backend** — `gitignore_backend` now selects a *mode* of the one native `IgnoreMatcher` instead of an implementation: `python` → python-mode rules, `libgit2` → libgit2-mode rules, and the pre-cutover aliases `rust` / `rust-libgit2` keep selecting the same mode they always did (python-mode and libgit2-mode respectively). An unrecognised value falls back to python mode as before, but now warns instead of silently changing which rules apply. `RealtimePathFilter` and batch discovery both build the same matcher (through `build_repo_aware_ignore_engine`), so real-time admission and the batch walk cannot drift apart. The Python ignore engine and the `os.walk` fallback scanner are gone (see Removed). See the wiki page "Rust Ignore-Matcher Migration — Design".
- Added Enterprise Setup, pi-schematic, and Workflows documentation pages.
- **Rapid-MLX local LLM docs** — The configuration guide shows how to point `provider: "openai"` at a local Rapid-MLX server (`http://localhost:8000/v1`) on Apple Silicon Macs.
- **Vercel AI Gateway LLM provider** — Vercel AI Gateway is now supported as an OpenAI-compatible LLM provider (`provider: vercel` or `CHUNKHOUND_LLM_PROVIDER=vercel`). Like every registry provider it requires an explicit `model`; the configurator's Vercel preset defaults to `deepseek/deepseek-v4.1-flash`. The gateway documents `max_tokens` as optional, so provider-managed synthesis omits the cap as it does for OpenRouter, and structured calls probe the same reasoning-disable payload.
- **FAQ page** — The `/docs/faq/` guide answers common privacy, deployment, language-support, and license questions, compares ChunkHound with competing code-search and research tools, and emits JSON-LD `FAQPage` schema derived from the same copy. It sits in the docs sidebar and the top nav like the other featured guides; the retired `/faq/` route redirects there.
- **Build-time language catalog** — The site build derives its supported-language figures from the backend `Language` enum via `scripts/generate_site_language_catalog.py`, so the FAQ cannot drift from what the parsers support.
- **Improved Objective-C parsing** — The parser now extracts superclass, adopted protocols, and category names, and captures `@implementation` ivars, `@synthesize`, and `@dynamic` declarations.
- **Improved Swift parsing** — Protocols are now typed as `INTERFACE` with the `protocol` keyword removed from their symbol, and the parser records `async`, `inherits`, and `conforms_to` metadata.

### Changed
- **VoyageAI rerank requests now stay within the API's token budget.** `rerank()` used to send every document in one request on the SDK path, so a large candidate set failed with "max allowed tokens per submitted batch is 600000". Both the SDK and the HTTP path now split documents into requests bounded by `VoyageAIEmbeddingProvider.get_max_rerank_tokens_per_batch()` (600,000, separate from the embedding budget) and by `rerank_batch_size`, then merge by score. If any request still fails, `rerank()` raises as before.
- **DuckDB runtime artifacts are excluded by default.** `*.duckdb`, `*.duckdb.wal`, and the indexed-root sidecar `*.duckdb.root.json` join the built-in safe exclude set. These are internal database state, never source — and with include patterns now merging into the defaults, a custom `--include` can no longer be relied on to filter them out by omission.
- **Config excludes like `**/.mypy_cache/**` no longer prune the directory itself.** With the Python ignore engine removed (Phase 6), a directory match no longer stops the walk before descending: files under `.mypy_cache/` are still excluded, but the directory is no longer pruned as a whole. This matches `git check-ignore`, which does not treat the directory node as ignored; the old Python engine pruned more aggressively. User-visible output is unchanged — the same files are excluded. (A directory whose *name* is in the built-in heavy-directory skip list — `.git`, `node_modules`, `.venv`, `venv`, `dist`, `build`, `target` — is still pruned wholesale by name, regardless of config excludes.)
- **Complex include patterns now scan the whole tree instead of pruning unmatched directories.** The retired Python `os.walk` fallback pruned directories that could not match an anchored include pattern before descending into them. With the fallback gone (Phase 6), a complex include — one the scanner cannot express as extensions, exact names, or the `**/*` sentinel, e.g. `src/*/*.py`, a character class, or a bare wildcard tail like `src/**/*` — is passed to the native scanner as `include_all` and filtered afterwards with the gitwildmatch include matcher, so the scanner descends into every directory. The files returned are unchanged; such a scan does more I/O than before.
- **Realtime health `inotify_overflow` no longer includes `detection` or `hint`.** `count` is how many `EventsLostEvent` events were delivered: one kernel overflow emits one event per scheduled watch, and startup schedules one recursive watch. `count: 0` means no overflow event was delivered. It does not mean overflow detection is unavailable.
- **DuckDB indexes are checked for a supported index format before recovery touches them.** The native backend inspects the database and every compaction recovery candidate (`.compact_backup`, `.compact_new`, `.old`, `.compact`) read-only before it renames, deletes or replays anything. A future or malformed `schema_version`, an unreadable candidate, or a WAL left by an interrupted HNSW index build is now refused with guidance to preserve the files, instead of being replayed or deleted. An unreadable `.old`, `.compact_new` or `.compact` blocks open instead of being silently removed, except the partial `.compact` a crash during the copy phase of compaction leaves beside a healthy database, which is still discarded automatically. New databases record the current index-format version (`chunkhound.core.index_format.INDEX_FORMAT_VERSION`). Lock and permission errors during inspection are reported as such rather than as unknown format. Only the native backend checks the format for now: the Python providers still open existing databases without a format check until the index-ownership change lands.
- **`CHUNKHOUND_MP_START_METHOD` is retired.** Parser worker pools always use `spawn` and no longer change the process-wide multiprocessing start method. If the variable is set, startup prints one warning on stderr and ignores it.
- **`rerank()` raises `RerankEndpointError` instead of raw httpx errors.** The OpenAI and VoyageAI providers no longer surface `httpx.HTTPStatusError`, `httpx.ConnectError` or `httpx.TimeoutException` from reranking; catch `RerankEndpointError` imported from `chunkhound.core.exceptions` (also re-exported from `chunkhound.providers.embeddings`) and read `.status_code` (also `.error_type`) instead of `.response.status_code`. The class subclasses `EmbeddingProviderError` and `RuntimeError`, so existing `RuntimeError` handlers still catch it. The httpx cause is intentionally not chained, because its message embeds the configured endpoint URL; the redacted message keeps only the status and exception type.
- **Site configurator provider search counts query matches only.** The checked provider row still stays visible, but the status line no longer counts it as a hit, so a query that matches nothing announces "No providers found" instead of "1 result".
- **Site configurator emits explicit VoyageAI models.** Configurator-generated configs pin `voyage-4-lite` + `rerank-3-lite` explicitly, so new setups adopt the current recommended models. Existing configs are unchanged: the runtime fallback when `embedding.model` is unset stays `voyage-3.5` (and `rerank-2.5` for reranking), and the bundled `voyage-3.5` → `voyage-4-lite` suggestion stays a print-only hint.
- **Package description updated** to "Local-first research engine for AI agents via MCP, with a CLI companion", matching the refreshed site positioning.
- **Site configurator: the Ollama-embed preset no longer bundles a reranker.** Generated configs for Ollama embedding now contain only embedding settings; add a reranker explicitly if you want one.
- **Site configurator default selections changed.** New visitors now start with Pi as the default agent and Vercel AI Gateway (DeepSeek V4.1 Flash) as the default research provider (previously Cursor and Anthropic).
- **Site configurator's gateway presets ship `deepseek/deepseek-v4.1-flash`.** The Vercel and OpenRouter presets pin the same model, which the catalogs list without an expiration date; Mercury 3 carries a 2026-11-08 expiration on OpenRouter. Model IDs were re-verified against live catalogs in 2026-11.
- **Site configurator's Requesty preset now ships `deepseek/deepseek-v4.1-flash`.** The preset replaces `anthropic/claude-sonnet-5` with a fast, cost-efficient DeepSeek model for a lower-cost default route.
- **Site configurator adds a validated reranker editor.** The rebuilt configurator lets you set the reranker URL, format, and model, and validates them client-side against the backend rule (`rerank_model` or `rerank_format` requires `base_url` or an explicit `rerank_url`), flagging the URL field so the emitted config passes backend validation.
- **Backend validates `embedding.rerank_url` at config load when reranking is active.** A valid `http://`/`https://` URL is accepted with any scheme casing and normalized to lowercase (endpoint path, query, and fragment stay unchanged); malformed forms (`http:/…`, `//host`, `http://`, embedded whitespace) are rejected instead of being silently joined into a broken endpoint. An unused `rerank_url` no longer blocks config load. The site configurator applies the same rules — including the backend's Unicode whitespace class — and lowercases the scheme in the emitted config.
- **`rerank_format: voyage` requires `provider: voyageai`.** A config that paired the Voyage format with another embedding provider was accepted at 6.1.0 and fell back to auto-mode payloads at rerank time; it now fails at config load for every command. Set `embedding.provider: voyageai`, or use `rerank_format: auto`, `cohere`, or `tei`.
- **Chrome launch handling is simplified to a single bounded attempt.** The previous retry/backoff/deadline machinery and the exit-time cleanup net are removed. `_managed_browser` creates and owns the `zd.Browser` before `start()`, bounds `browser.start()` at 20 s, bounds the failed-start CDP close at 2 s, and reaps the owned process and temporary profile on failure, cancellation, or a failed stop. This reverses the accidental scope increase while keeping cold-start tolerance (0.5 s × 30 connection tries ≈ 15 s) and cleanup ownership.
- **Configuration docs option tables are generated from the config models.** The option tables on the configuration page are now rendered from the config models at site build time (`scripts/generate_config_docs.py`), so names, types, defaults, and descriptions cannot drift from the code. The hand-written prose lives in `site/src/content-src/configuration.template.md`; the built page is gitignored. Settings that were labelled "Internal" but are user-settable are now described as such.
- **Documentation site upgraded to Astro 7** with a refreshed homepage, architecture page, and a rebuilt configurator/nav/hero experience.
- **Homepage contributor count is generated at build time.** The homepage receipt now shows the count resolved from the GitHub contributors API, its as-of date, and a verify link. `npm run build`, `dev`, and `check` fetch it first — CI passes `GITHUB_TOKEN` because an unauthenticated address is limited to 60 requests/hour. An unreachable API, empty result, or exhausted quota fails the build instead of publishing a stale number; set `CHUNKHOUND_CONTRIBUTORS_JSON` to an API-shaped snapshot for an offline or hermetic run. Accounts are deduplicated by immutable id, and bot/agent logins are excluded.
- **`CHUNKHOUND_WEBSEARCH_TIMEOUT_SECONDS` is now the websearch response deadline** — It previously bounded only the research subprocess; it now covers query expansion, engine search, fetch, and research. Discovery is capped at `min(60, total/4)`. Cancellation cleanup can outlive the deadline, so a one-shot CLI process may wait briefly during event-loop shutdown. If you tuned this value, add headroom (up to 60s) for discovery. Non-positive or non-finite values fall back to the 600s default.
- **Websearch pages chunk by line window** — Fetched pages are split into ≤1,200-character line windows (`page:N` symbols) instead of markdown-heading chunks, to stay under embedding provider limits.
- **Transient search streams in-process** — Git-history and web-page search stream chunks through a bounded vector cache and top-K heap instead of loading everything into memory; `MAX_DIFF_CHUNKS` truncation and the `_quickresearch` subprocess are gone. Set `CHUNKHOUND_VECTOR_CACHE_MAX_ENTRIES=0` to disable the cache, `CHUNKHOUND_VECTOR_CACHE_TTL_SECONDS` to change expiry, and `CHUNKHOUND_VECTOR_SEARCH_OVERFETCH_FACTOR` to tune the candidate pool (default 5). With `--vector-source both`, each page merges overfetch-sized heaps from diff and DB (`total` is a lower bound on that merged top-K); `offset+page_size` cannot exceed the candidate window `min(max(page_size × overfetch factor, 50), 2000)`, and requests outside it fail explicitly. `CHUNKHOUND_WEBSEARCH_TIMEOUT_SECONDS` is the response deadline: discovery (query expansion + engine search) is capped at 60s or a quarter of the total; fetch and research share the remainder. Cancellation cleanup can outlive the deadline, including during one-shot CLI shutdown.
- **Diff/web `path_filter` matches indexed search** — `vector_source=diff|both` now applies the same path rules as DB search: file filters (`src/foo.py`) match by path suffix instead of returning nothing, and directory filters match a nested folder anywhere in the path (`services` matches `chunkhound/services/...`).
- **Web research survives unstable pages** — A fetched page evicted from the in-process source cache is refetched on demand; if the refetch fails or the content changed since first read, that page is dropped from the rest of the research with a `Dropped from research: …` fetch warning instead of failing the run. Research still fails if every usable source is dropped.
- **Removed `DiffAwareSearchService`** — The unused preloaded-vector git-diff search facade is gone; use `TransientSearchService`, which git-history search already uses.
- **`CHUNKHOUND_INDEXING__CHIGNORE_FILE` is documented as not applied, then removed.** The environment-variable table called it a "ChunkHound-specific ignore file name", but no ignore backend reads `.chignore` — python mode and libgit2 mode both skip it, and the tests assert that. The field and its documentation row are removed rather than re-described; see Removed.

### Fixed
- **A file's depth no longer decides whether an include pattern matches it.** Parallel discovery enumerated the root directory's own files with a Python listing (`scan_directory_files`) while subdirectories went to worker processes that scan through `chunkhound_native.scan_files`. The Python listing re-ran the include filter with `fnmatch`, which is stricter than the scanner's extension/name filter, so with `include: ["src/**/*.py"]` a root-level `root_file.py` was dropped in parallel mode while `docs/notes.py` — no closer to `src/` — was kept by a worker. The same config produced different answers for the same file depending on its depth. The root listing now goes through the one scanner at `max_depth = 1` (`scan_files` gained a `max_depth` argument), and `scan_directory_files` is deleted. Sequential and parallel discovery now agree for every include pattern, anchored or not.
- **An include pattern that names a heavy directory as its leading segment no longer returns nothing from that subtree.** `scan_files` was always given `skip_dirs=HEAVY_DIRS` (`.git`, `node_modules`, `.venv`, `venv`, `dist`, `build`, `target`), a name-only skip list, so an include such as `node_modules/**/*.ts` was silently swallowed — no files from that subtree, no warning. Before the ignore-matcher cutover the fast path declined to the Python fallback, which walked the subtree. The skip list is now anchor-aware, but only for a heavy name that is the pattern's first path segment (optionally behind a `**/`): `node_modules/**/*.ts` and `**/node_modules/**/*.ts` leave `node_modules` out of the skip list, so the subtree is walked. A heavy name that is not the leading segment (`src/node_modules/**/*.ts`), is spelled with a `./` prefix, or uses backslash separators is not recognised and that subtree is still pruned wholesale; with no such anchor the name is pruned as before. The un-skip is by name at every depth, and a leading anchor is incidental on the scanner path (it contributes only its extension or exact name), so un-skipping a name returns every file matching that extension or name anywhere in the tree, not only the files under the named directory: `["node_modules/**/*.ts"]` returns `lib/y.ts` as well as `node_modules/pkg/dep.ts`. Default configs are unaffected — their `**/node_modules/**` exclude already covers the subtree. With `["node_modules/**/*.ts", "**/*"]` the file under `node_modules` is returned again.
- **Spaces around commas in `CHUNKHOUND_INDEXING__INCLUDE` / `CHUNKHOUND_INDEXING__EXCLUDE` no longer break patterns** — The comma-separated value kept the whitespace, so `**/*.py, **/*.ts` produced the pattern ` **/*.ts` with a leading space, which matched nothing; a trailing comma produced an empty pattern. Each item is now stripped and empty items are dropped.
- **Python startup recovers an interrupted native compaction.** When native (Rust) compaction stopped mid-swap, Python startup did not recognize its `.swap_intent`/`.old`/`.compact` files and could open a missing or empty database at the live path. It now acquires the exclusive native coordination lease before resolving those files the same way the native backend does, so a live native compaction or concurrent process is never interrupted, and fails closed with guidance naming the affected files when the lease cannot be acquired or the files are inconsistent (#569).
- **Windows realtime watches ignore last-access updates.** A read or an access-time-only change no longer takes an indexing queue slot. watchdog 7.1.1 receives the mask as `WindowsApiObserver(notify_filter=...)`, with `FILE_NOTIFY_CHANGE_LAST_ACCESS` cleared. Name, directory, size, last-write, attribute, creation, and security changes still notify. Attribute events stay, because watchdog 7 reports many in-place writes as `attrib`.
- **A full Linux inotify queue requests a resync.** watchdog 7.1.1 emits `EventsLostEvent` after it rebuilds the watches. ChunkHound accepts that event on Linux, records it, and runs the existing loss-of-sync resync. The watch path is not queued as a file change. Windows does not subscribe to that event.
- **LanceDB batch chunk deletion now deletes** — `delete_chunks_batch()` and `delete_chunks_batch_async()` silently did nothing on LanceDB, so chunks and their embeddings removed through the batch path stayed in the table. They now delete the selected chunks, in bounded batches.
- **Indexing recovers from a dead parse worker** — When a parse worker process died, the broken worker pool stayed in use and every later parse in that process failed, so an MCP server whose initial scan failed this way stayed not ready until something else rescanned. The next batch now gets new workers, and an initial scan lost to a dead worker is retried twice (after 15 s and 60 s). A retry also generates any embeddings the failed scan left missing.
- **Stopping realtime indexing during start-up cancels the start** — `stop()` could not cancel a start that was still running the indexed-root identity check, because the start registered itself only after that check. The start then went on to set up the watcher after `stop()` had returned. It now registers before the check, so `stop()` cancels it at any point.
- **Semantic search totals match the results you can page through** — With a stored embedding that has NULL elements (what a NaN vector is stored as) in scope, DuckDB semantic search skipped that row but still counted it, so `total` and `has_more` overstated the results and could offer a page that came back empty. The total is now computed from the same scored rows as the page. Searches with a `threshold` also no longer score every embedding twice.
- **UTF-8-BOM config files now work consistently** for standard configuration loading, Code Mapper workspace overrides, remote-config persistence, and the CLI prompt that adds timeout exclusions. Files written by Windows tools are accepted. Configs saved in the platform's legacy ANSI code page keep loading through a locale fallback, so existing Windows setups do not regress; input that neither UTF-8 nor the locale can decode still fails — now with the friendly "Invalid JSON in config file" error instead of a raw decode traceback. The timeout-exclusion rewrite normalizes BOM files to plain UTF-8.
- **An empty or whitespace-only `embedding.rerank_model` is treated as unset**, so the provider's default reranker applies instead of query-time failure under an empty model name.
- **VoyageAI drops an unusable `rerank_url` with a redacted warning.** When an inactive `rerank_url` survives config load, or code builds the provider directly, an unusable endpoint is dropped. The VoyageAI SDK reranker then takes over only when the remaining configuration allows it: a custom `base_url` with no usable `rerank_url` leaves reranking unavailable. The warning names the sanitized endpoint and the reason, omits credentials, query, and fragment, and escapes control characters. Active reranking validates the URL at config load instead: a malformed endpoint is rejected before a provider exists, so startup stops instead of warning.
- **Provider logs redact URL credentials.** OpenAI embedding and rerank debug/error logs, plus Azure endpoint logs, replace URL userinfo with the sanitized endpoint; rerank retry logs name only the exception type because httpx messages embed the request URL.
- **The workflow demo no longer restarts after a visitor stops or replays it.** A manual click on the demo control marks the run as user-owned, so a late autoplay trigger from the visibility observer is ignored.
- **The hero terminal settles its control when the section leaves the viewport mid-run**, so it no longer advertises "Stop animation" over a cleared card until the section is re-entered.
- **Search pagination only advertises reachable pages** — `total` now counts just what the paging window can serve, rounded down to a whole `page_size`, and `next_offset` is always a page the same search accepts. Previously a diff/web search could report `total=2000` at `page_size=30` and hand out a `next_offset` whose request raised, and the MCP footer derived an unreachable page count from it. The unbounded match count moved to a new `corpus_total` field, which the CLI header shows when it exceeds `total`; transient hybrid search omits it because it ranks only a bounded snapshot. `--vector-source both` keeps its existing snapshot-bounded `total`.
- **`fetchurl` validates redirect destinations** — A redirect from a public URL to a private, loopback or link-local address was followed, because only the initial URL was checked. Every urllib redirect hop is now validated before it is requested, and the Chrome branch validates the final URL before returning its content, as websearch already did. A blocked hop raises `SsrfBlockedError` and is not retried (#478).
- **VoyageAI semantic search ranks better** — Search queries are now embedded with Voyage `input_type="query"` instead of `"document"`. Voyage models embed queries and documents differently, and a query embedded as a document was matched as one document against another, which pushed relevant code far down the results. Indexed chunks were always embedded as documents and still are, so no re-index is needed. Other providers are unchanged.
- **A hung Rust indexing run is reported** — `daemon_status` reads `stalled` (aggregate `degraded`) when a Rust run holds the database with no progress for 10 minutes (22 for a compaction or index-build step, or before the run first writes), instead of `idle` or `initializing`. A hung native run still cannot be stopped from Python; it is reported so it can be restarted.
- **Oversized minified chunks split at delimiters** — Emergency chunk splitting now searches only the prefix that fits both the token and size limits, so it prefers the longest fitting delimiter instead of falling back to halving and cutting identifiers in two.

### Removed
- **The Python ignore engine and the `os.walk` discovery fallback removed.** With the native matcher serving every `gitignore_backend`, `IgnoreEngine`, `build_ignore_engine`, `RepoAwareIgnoreEvaluator`, `RepoAwareLibgit2Evaluator` and `_try_build_libgit2_repo_aware` are gone, along with the `chunkhound.utils.ignore_shadow` development hook and the Python `os.walk` fallback in `chunkhound.utils.file_patterns`. Directory discovery always runs through `chunkhound_native.scan_files`; `gitignore_backend` keeps its name, its default and its meaning.
- **`chunkhound index --all-discovered` removed.** This flag had no effect and now fails with `unrecognized arguments`. Remove it from scripts; no replacement is needed.
- **`indexing.chignore_file` removed.** Nothing read the value: it reached the native `IgnoreMatcher` and was discarded, and no backend has applied `.chignore` files since the matcher cutover. The field, the `CHUNKHOUND_INDEXING__CHIGNORE_FILE` variable (listed in the docs but never read), and the plumbing through the ignore-engine builders and the native constructor are gone. Existing configs that still set it keep loading, because unknown keys are ignored. The legacy `"exclude": ".chignore"` sentinel is untouched.
- **`indexing.chunk_overlap`, `indexing.min_chunk_size`, and `indexing.ignore_gitignore` removed.** These settings were never read: the parsers build their own chunking config with built-in defaults, so setting them had no effect. Existing config files and environment variables that set them still load; the keys are ignored. `CASTConfig.min_chunk_size` used by the parsers is unchanged.
- **`chunkhound.__description__` removed.** Its value duplicated the module docstring / `pyproject.toml` `project.description` (the single source), and the attribute had no runtime consumer. Read the module docstring or `importlib.metadata` if you need the description.
- **`chunkhound index` no longer accepts the MCP server flags.** `--transport`, `--host`, `--port`, `--auth-token`, `--cors`, `--stdio`, and `--show-setup` were accepted by `index` but ignored, because only `chunkhound mcp` starts a server. They now fail with `unrecognized arguments`. If a script passed them to `index`, remove them there, or run `chunkhound mcp` with the same flags to start the server.

### Known Issues
- **Documented ignore-matching divergences between the batch and real-time paths.** After the Rust ignore-matcher cutover (Phase 6) a single native matcher serves every `gitignore_backend` and the Python ignore engine is gone. The three divergences below are not Python-engine bugs and were **not** closed by the cutover; each is recorded as a strict, named xfail in `tests/ignore/`. A global `core.excludesFile` **directory** pattern (e.g. `scratch/`) is flattened to `**/scratch/`, so batch discovery keeps files under that directory; **python-mode** real-time watching has no `core.excludesFile` source (only libgit2 mode reads it), so it admits files git ignores; and git-backed batch discovery keeps a **tracked-but-ignored** file (`git ls-files --cached`). See `tests/ignore/` for the exact cases.
- **`.chignore` is not applied by any backend.** The design page claimed python mode honors `.chignore`, but no backend reads it. That claim was **dropped** rather than implemented — nothing applies `.chignore` — so it is not a divergence and there is nothing to xfail: the tests assert the documented behavior (not applied) directly.


## [6.2.0] - 2026-11-23

### Added
- **More OpenAI-compatible LLM providers** — Opper, API Route, Obscurify.ai, Atlas Cloud, Runcrate, cheapaimodel, UberLLM and AIGROW can be selected as the LLM provider.

### Removed
- **`_quickresearch` subcommand, `run_git_diff`, and `IndexingConfig.reset_user_include_exclude()`** — superseded by in-process streaming (`stream_git_diff_fragments`, `run_websearch`).

### Changed
- **`CHUNKHOUND_WEBSEARCH_TIMEOUT_SECONDS` is now the websearch response deadline** — It previously bounded only the research subprocess; it now covers query expansion, DDG, fetch, and research. Discovery is capped at `min(60, total/4)`. Cancellation cleanup can outlive the deadline, so a one-shot CLI process may wait briefly during event-loop shutdown. If you tuned this value, add headroom (up to 60s) for discovery. Non-positive or non-finite values fall back to the 600s default.
- **Websearch pages chunk by line window** — Fetched pages are split into ≤1,200-character line windows (`page:N` symbols) instead of markdown-heading chunks, to stay under embedding provider limits.
- **Transient search streams in-process** — Git-history and web-page search stream chunks through a bounded vector cache and top-K heap instead of loading everything into memory; `MAX_DIFF_CHUNKS` truncation and the `_quickresearch` subprocess are gone. Set `CHUNKHOUND_VECTOR_CACHE_MAX_ENTRIES=0` to disable the cache, `CHUNKHOUND_VECTOR_CACHE_TTL_SECONDS` to change expiry, and `CHUNKHOUND_VECTOR_SEARCH_OVERFETCH_FACTOR` to tune the candidate pool (default 5). With `--vector-source both`, each page merges overfetch-sized heaps from diff and DB (`total` is a lower bound on that merged top-K); `offset+page_size` cannot exceed the candidate window `min(max(page_size × overfetch factor, 50), 2000)`, and requests outside it fail explicitly. `CHUNKHOUND_WEBSEARCH_TIMEOUT_SECONDS` is the response deadline: discovery (query expansion + DDG) is capped at 60s or a quarter of the total; fetch and research share the remainder. Cancellation cleanup can outlive the deadline, including during one-shot CLI shutdown.
- **Diff/web `path_filter` matches indexed search** — `vector_source=diff|both` now applies the same path rules as DB search: file filters (`src/foo.py`) match by path suffix instead of returning nothing, and directory filters match a nested folder anywhere in the path (`services` matches `chunkhound/services/...`).
- **Web research survives unstable pages** — A fetched page evicted from the in-process source cache is refetched on demand; if the refetch fails or the content changed since first read, that page is dropped from the rest of the research with a `Dropped from research: …` fetch warning instead of failing the run. Research still fails if every usable source is dropped.
- **Removed `DiffAwareSearchService`** — The unused preloaded-vector git-diff search facade is gone; use `TransientSearchService`, which git-history search already uses.
- **MCP SDK 2.x** — ChunkHound now runs on the MCP Python SDK 2.x, with a single dispatch point for MCP requests.
- **Faster semantic search on DuckDB** — Embeddings are scored before they are joined to chunk data, which cuts the cost of large searches.
- **Single-threaded OpenBLAS by default** — NumPy's OpenBLAS runs single-threaded unless you set its thread count yourself, so it no longer competes with ChunkHound's own workers.
- **Quieter realtime status** — Status updates for filtered file events are published at most twice a second.
- **`last_n_commits` means N commits** — Git-history search now takes the last N commits instead of N first-parent commits.
- **Native dependency floor raised** — ChunkHound now requires `chunkhound-native` 6.1.0 or later, the first release with the analytics recorder.

### Fixed
- **One malformed embedding no longer breaks similarity lookups** — A stored embedding with NULL elements (what a NaN vector is stored as) made DuckDB's cosine fail the whole query: regex results lost their similarity scores, multi-hop search found no neighbours, and `search_by_embedding` returned nothing. Those lookups now skip that one chunk and return the rest.
- **Windows on Python 3.12: parse workers no longer die at start-up under load** — On Python 3.12 (and 3.13 before 3.13.4), a WMI query that the standard library's `platform` module made while a parse worker started could close one of the worker's handles under CPU load (CPython gh-130727). The worker then failed with `[WinError 6] The handle is invalid` or stalled the pool, and the initial scan failed or never finished. On those Python versions ChunkHound now keeps `platform` on its non-WMI fallback, which reports the same values.
- **Stopping realtime indexing during start-up cancels the start** — `stop()` could not cancel a start that was still running the indexed-root identity check, because the start registered itself only after that check. The start then went on to set up the watcher after `stop()` had returned. It now registers before the check, so `stop()` cancels it at any point.
- **Semantic search totals match the results you can page through** — With a stored embedding that has NULL elements (what a NaN vector is stored as) in scope, DuckDB semantic search skipped that row but still counted it, so `total` and `has_more` overstated the results and could offer a page that came back empty. The total is now computed from the same scored rows as the page. Searches with a `threshold` also no longer score every embedding twice.
- **Search pagination only advertises reachable pages** — `total` now counts just what the paging window can serve, rounded down to a whole `page_size`, and `next_offset` is always a page the same search accepts. Previously a diff/web search could report `total=2000` at `page_size=30` and hand out a `next_offset` whose request raised, and the MCP footer derived an unreachable page count from it. The unbounded match count moved to a new `corpus_total` field, which the CLI header shows when it exceeds `total`; transient hybrid search omits it because it ranks only a bounded snapshot. `--vector-source both` keeps its existing snapshot-bounded `total`.
- **`fetchurl` validates redirect destinations** — A redirect from a public URL to a private, loopback or link-local address was followed, because only the initial URL was checked. Every urllib redirect hop is now validated before it is requested, and the Chrome branch validates the final URL before returning its content, as websearch already did. A blocked hop raises `SsrfBlockedError` and is not retried (#478).
- **VoyageAI semantic search ranks better** — Search queries are now embedded with Voyage `input_type="query"` instead of `"document"`. Voyage models embed queries and documents differently, and a query embedded as a document was matched as one document against another, which pushed relevant code far down the results. Indexed chunks were always embedded as documents and still are, so no re-index is needed. Other providers are unchanged.
- **On Python 3.11 and later, the daemon no longer puts the project directory on its import path** — `python -m` puts the working directory first on `sys.path`, and the daemon runs in the project directory. So when the indexed project was itself a ChunkHound checkout, its daemon imported that checkout's `chunkhound` package and native module instead of the installed build. On Python 3.11 and later the daemon and the Watchman Python bridge now start with `-P`, which stops `python -m` from adding the working directory to `sys.path`. Python 3.10 has no `-P`, so on 3.10 a daemon serving a ChunkHound checkout still imports that checkout's code. `-P` does not filter `PYTHONPATH`, so a relative entry such as `.` still resolves against the project directory.
- **Realtime indexing is more reliable** — A write is now one executor submission and a failed resync is retried. Duplicate events are never dropped while the path's change is being processed. A failed attempt no longer leaves a dedup record that suppresses the next write. Read-only watcher events take no event-queue slot. A kernel inotify queue overflow now requests a resync. Windows in-place writes reported as attribute changes are indexed. `process_file` keeps a file's content hash, and a file confirmed unchanged by hash keeps its mtime.
- **`daemon_status` is current** — It reports the realtime state as of the read.
- **Unchanged incremental runs leave the database available** — An incremental run with nothing to write no longer takes the database from readers.
- **DuckDB recovery is safer** — A database held by another process is never treated as WAL-corrupt, and a checkpoint right after WAL replay keeps replayed rows in the indexes.
- **Parse workers exit with their parent** — Pool and timeout workers no longer linger after the parent process dies.
- **Faster parse-worker start-up** — PyMuPDF is imported lazily, so parse workers no longer load its ONNX layout model.
- **JavaScript and TypeScript chunking** — Top-level imports and call statements are now chunked in JS, TS, JSX and TSX.
- **Git-history diffs ignore user git config** — Diffs are isolated from your git configuration, so results no longer vary with it.
- **Claude Code CLI provider runs without your hooks** — User-configured hooks no longer interfere with research calls.
- **VoyageAI configuration** — Look-alike hosts are rejected when checking for the official endpoint, and `VOYAGE_API_KEY` is applied after config layers are merged.
- **llama.cpp long inputs** — A text the server rejects as too long is split and retried.
- **LanceDB `path_filter`** — `find_similar_chunks` now honors `path_filter`.
- **Websearch rejects private-network URLs** — Search results pointing at private addresses, and redirects to them, are no longer fetched.
- **Deep research input handling** — Object-shaped exploration queries are accepted, and relative imports are anchored to the project root.

## [6.1.0] - 2026-10-20

### Added
- **Opt-in usage analytics** — ChunkHound can record per-user usage events (CLI commands, MCP tool calls, LLM and embedding/rerank calls with token counts) and upload batches to an S3/MinIO-compatible bucket. Off by default; enable with `analytics.enabled` or `CHUNKHOUND_ANALYTICS__*`. `analytics.anonymize` (`full`, `hashed`, `anonymous`) controls how the user is identified. Free-text content such as queries and URLs is recorded as null unless `analytics.save_sensitive_data` is set. S3 write credentials come from `.chunkhound.json` or `CHUNKHOUND_AWS_ACCESS_KEY_ID`/`CHUNKHOUND_AWS_SECRET_ACCESS_KEY`, never ambient `AWS_*` variables.
- **Native embedding providers** — The Rust pipeline now calls OpenAI-compatible (including Azure) and VoyageAI embedding endpoints itself, with retry, token-aware batching, and the same dimension, TLS-verify and context-length handling as the Python providers. Other providers keep using the Python path.
- **Requesty LLM provider** — Requesty is supported as an OpenAI-compatible LLM provider (`provider: requesty` or `CHUNKHOUND_LLM_PROVIDER=requesty`).

### Fixed
- **Windows `.cmd` and `.bat` CLIs launch through `cmd.exe`** — An npm-only Claude Code, Codex, or OpenCode install can run research. A spaced shim path that cannot be shortened is rejected. Newlines, percent signs, quotes, and a command operator in an argument with no spaces are rejected. Addresses #118. The database `WinError 183` in that issue is unchanged.
- **OpenRouter structured calls with reasoning models** — ChunkHound now detects whether a model accepts the payload that disables reasoning for structured output, retries once without it when rejected, and caches the result per model, so structured calls no longer fail on models that reject it.
- **Linux native wheels run on older distributions** — `chunkhound-native` Linux wheels (x86_64 and aarch64) are now built in a pinned Ubuntu 20.04 container and tagged `manylinux_2_31`, instead of `manylinux_2_34`. They install on glibc 2.31+ hosts such as Ubuntu 20.04, not only glibc 2.34+.
- **Orphaned rows after forced reindex** — Rows of deleted files are now cleaned up on a forced full reindex under the Rust pipeline.
- **Unchanged re-index no longer rebuilds the HNSW index** — A run with nothing to write, delete or compact leaves the vector indexes in place instead of dropping and rebuilding them.
- **Responsive server during index maintenance** — HNSW maintenance runs off the event loop, so MCP responses and file monitoring are not blocked during rebuilds.
- **Faster missing-embedding backfill** — `generate_missing_embeddings` uses targeted queries instead of full-table scans.
- **Rerank retries** — The single-batch rerank path now retries transient failures like the multi-batch path.
- **Known file types no longer fail the NUL-byte check** — Files of known types are not skipped as binary because of embedded NUL bytes.
- **Path lookup safety** — Logical path lookup rejects `..` escapes out of the project root.
- **MCP regex search with commit inputs** — `search` with `type="regex"` now warns that `commit_range`, `commit_hash` and `last_n_commits` are ignored, instead of silently returning whole-index results.
- **Invalid-argument errors** — Research service, CLI search and `deep_research` validation failures raise `ValueError` rather than generic errors.
- **Embedding provider registration failures are logged** — A provider that fails to register is now reported instead of disappearing silently.
- **C# and MATLAB parsing** — Fixed an import error that broke the C# and MATLAB concept mappings.
- **MCP SDK compatibility** — The MCP SDK dependency is constrained to the supported 1.x API.
- **DuckDB** — Sequence names in `nextval()` calls are parameterized.

### Changed
- **Claude Code CLI prompt delivery is configurable** — One mode cannot fit every machine, so `llm.claude_append_system_prompt` chooses `file` (default, every OS) or `inline`. `file` uses `--append-system-prompt-file`: instructions stay in the system prompt, off the Windows command line, and beside a wrapper's `--append-system-prompt`. `inline` is for a wrapper that uses the file flag, or Claude Code older than 2.0.34. Those files use the system temp directory. `llm.claude_temp_dir` overrides it for a special case such as Docker or a limited user. See [Claude Code CLI](https://chunkhound.dev/docs/configuration/#claude-code-cli).

## [6.0.0] - 2026-09-14

### Breaking Changes
- **`chunkhound-native` is now a required dependency** — The Rust extension is no longer an optional extra; it installs by default and its parse→embed→write pipeline runs by default (`CHUNKHOUND_USE_RUST=0` to opt out). Installs where no native wheel is available fall back to the Python pipeline automatically.

### Added
- **Rust-native indexing pipeline (default)** — Indexing now runs parsing, embedding, and database writes concurrently through the `chunkhound_native` extension by default, for meaningfully faster indexing with crash-safe recovery and more accurate progress reporting (including live DB-size-reduction stats during compaction). Falls back to the Python pipeline automatically for non-DuckDB providers (e.g. LanceDB).
- **OrcaRouter LLM provider** — OrcaRouter is now supported as an OpenAI-compatible LLM provider (`provider: orcarouter` or `CHUNKHOUND_LLM_PROVIDER=orcarouter`).
- **OpenRouter LLM provider** — OpenRouter is now supported as a first-class OpenAI-compatible LLM provider (`provider: openrouter` or `CHUNKHOUND_LLM_PROVIDER=openrouter`).
- **Voyage-native rerank format** — Custom VoyageAI-compatible rerank endpoints (e.g. MongoDB Atlas) are now supported via `rerank_format="voyage"`, fixing reranking that previously silently fell back to raw vector scores against these endpoints.
- **Provider-managed synthesis output limits** — Research synthesis output truncation is now managed per LLM provider, with explicit support for DeepSeek's and Grok's own output-limit semantics.
- **Follow-up query chaining for research** — `websearch` and `code_research` now accept a `--previous-query` / `previous_query` parameter so a follow-up query is expanded and synthesized in the context of the prior topic instead of re-exploring the same ground.
- **MCP HTTP transport** — The MCP server now supports Streamable HTTP transport (`--transport http`) alongside stdio, so remote and browser-based MCP clients can connect without spawning a local subprocess. Configurable via `--host`/`--port`/`--auth-token`/`--cors`; refuses to start on a non-loopback host without an auth token.
- **Configurable DB execute timeout** — The database serial-executor timeout can now be set via `.chunkhound.json`, `CHUNKHOUND_DATABASE__EXECUTE_TIMEOUT_SECONDS`, or `--db-execute-timeout`, instead of only an internal env var.
- **VoyageAI `voyage-4` series** (`voyage-code-4`, `voyage-4`, `voyage-4-large`, `voyage-4-lite`). All four support Matryoshka `output_dims` of 256, 512, 1024 (default), and 2048, and a 32K context window. `voyage-code-4` is code-specialized and built for coding-agent retrieval, which is ChunkHound's exact use case. The default stays `voyage-3.5`; set `embedding.model` to opt in.
- **The index now owns its embedding model and dimensions.** Changing `embedding.model` or `embedding.output_dims` no longer silently re-embeds, or strands, an existing database. For a different model, `chunkhound index` warns, reports how many chunks a switch would rewrite, and asks; declining keeps the indexed model and dimensions, leaves search working, and asks again next run. A dimensions-only change on the same model cannot be re-embedded in place, so the indexed dimensions are kept without asking. Non-interactive runs and MCP startup keep the index's settings without prompting, so an upgraded default can never rewrite a database behind the operator's back. A configured *provider* change is still applied, since credentials and dimensions leave nothing to fall back to. Which model an index uses is recorded in a file beside the database, so a finished or interrupted switch is remembered rather than guessed from vector counts. DuckDB and LanceDB indexes are both covered.
- **Upgrade suggestions.** For models in the bundled upgrade map, an interactive `chunkhound index` prints a single informational line naming an alternative and stating what a switch would cost. This is a print-only hint, not a claim that the suggested model is better for every workload. It never changes the model or re-embeds on its own and does not appear in non-interactive runs. Silence it with `CHUNKHOUND_NO_MODEL_SUGGESTIONS=1`.
- **VoyageAI model reference table** in `configuration.md`, listing context window and per-batch token limit for every model ChunkHound knows.
- **Fetchurl CLI command and MCP tool** — New `chunkhound fetchurl <url> [-q "…"]` CLI subcommand and matching `fetchurl` MCP tool fetch a single URL (HTML or PDF), extract its content, and return a focused Markdown answer.
  - Short pages are token-truncated and summarized in one LLM call; long pages with a query go through a chunk + rerank + elbow-filter pipeline that passes only the most relevant sections to the LLM.
  - Requires LLM + reranker providers — the MCP tool is hidden from `tools/list` when either is missing.
  - Configurable via `fetchurl.rerank_threshold_tokens` (default 15000), `fetchurl.truncate_tokens` (default 15000), and `fetchurl.max_retries` (default 3), or their `CHUNKHOUND_FETCHURL_*` env-var equivalents.
  - Uses the same zendriver + system Chrome transport as `websearch`, with `urllib` fallback.
- **Remote configuration fetch** — ChunkHound can now fetch a configuration envelope from an operator-controlled HTTPS endpoint (or `http://` to a loopback host for local development) at the start of every invocation and apply an ordered list of rules to the on-disk global config, letting fleets manage embedding / LLM / research settings centrally instead of touching each machine. See [`/docs/configuration/#remote-configuration`](https://chunkhound.dev/docs/configuration/#remote-configuration).
  - Activated via `--remote-config-url` / `--remote-config-auth-header` (or `CHUNKHOUND_REMOTE_CONFIG__URL` / `CHUNKHOUND_REMOTE_CONFIG__AUTH_HEADER`). Accepted from CLI, env, or the global config file — a `remote_config` key inside a project-local `.chunkhound.json` or a file passed via `--config` is scrubbed at load time (with a WARNING) so a checked-in project file cannot redirect the operator's URL.
  - Envelope shape: `version: 1`, optional PEP 440 `min_chunkhound_version` (so a payload targeted at a newer client never lands on an older binary), and an ordered `rules` array. Rule ops: `merge` (default), `set`, `remove`. Rule paths accept dotted (`a.b.c`) or slash (`a/b/c`) forms; unknown top-level and depth-2 paths surface as `schema_error` and skip the rule.
  - Operator-owned paths refused after apply: `database.path`, `target_dir`, `embeddings_disabled`, `local_config_file`, `global_config_file`, `config_file`.
  - Self-registration (gap-fill): on the first successful fetch, if the global config file (`~/.chunkhound.json` or `CHUNKHOUND_GLOBAL_CONFIG_FILE`) has no `remote_config.url` / `auth_header`, the effective discovery-layer value (CLI/global/env) is seeded via an atomic backup+write so subsequent runs continue to fetch without needing the CLI flag or env var that triggered the initial run. An on-disk value is durable — whether seeded by a prior run, hand-edited, or written by an `op: set` rule — and is NOT overwritten by a differing CLI/env value on later runs, so a one-off `--remote-config-url` cannot silently replace the operator's persisted URL. Server-driven rotation is via envelope rules on `remote_config.url` / `remote_config.auth_header`; those rules also win over discovery-layer seeding on a first-time run. Literal `auth_header` values persist in plaintext; use `${VAR}` interpolation (e.g. `Bearer ${MY_TOKEN}`) to persist only the placeholder — the variable is resolved from `os.environ` at fetch time, and any unset reference drops the entire `Authorization` header rather than leaking the literal placeholder to the wire.
  - Delta-only validation gate: post-rules config is snapshot-validated against the current command **and** every persistence-hazard command (`index`, `mcp`, `research`) on two substrates — the persisted global JSON (env/local/CLI skipped) and the fully merged invocation. If either comparison introduces a new `ConfigErrorCode` that wasn't already present pre-rules, the fetch is discarded and nothing is written.
  - Hard 10-second wall-clock fetch budget on every invocation. Single attempt, no client-side cache — recoverable failures (timeout, network, non-2xx, JSON parse, envelope validation) log a WARNING and the invocation proceeds against what's on disk. Disk-write failures during backup or persist escalate to `sys.exit(1)` with the target path and errno on stderr.
  - Fetch ignores `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`, `SSL_CERT_FILE`, `SSL_CERT_DIR`, and netrc (`httpx` is built with `trust_env=False`) so a hostile env var cannot silently reroute the credentialed request or supply a MITM-friendly CA bundle. Operators needing a private CA must extend the system trust store.
- **Structured config validation error codes** — Startup validation now emits stable `ConfigErrorCode` identifiers (`missing_required_config`, `llm_not_configured`, `llm_missing_role_config`, `embedding_not_configured`, `mcp_non_loopback_no_auth`, `mcp_cors_no_auth`, `db_readonly_wrong_command`, `db_readonly_non_duckdb`) alongside human-readable messages, enabling machine-parseable diagnostics and powering the remote-config delta-only validation gate.

### Fixed
- **OpenAI token-limit error detection** — A third real-world phrasing of OpenAI's context-length error ("the input length exceeds the context length") is now recognized, triggering the existing split-and-retry path instead of failing the batch outright.
- **Windows project detection** — Directory discovery no longer fails when the current working directory is the user's home directory or sits under a locked-down parent on Windows.
- **A changed embedding model or `output_dims` silently emptied search results.** Search reads the vector table matching the query's dimensions and filters it by provider and model, so either change returned zero results. Re-indexing never repaired a dimensions change, because chunks already embedded under the model were skipped at any dimension, and a re-embed interrupted partway left two model-tagged vectors per chunk. The index's model and dimensions are now kept unless a switch is explicitly accepted.
- **Wrong batch token limits for the `voyage-4` series.** The whole series was previously unknown to the provider and fell through to the 320K-token fallback. `voyage-4-large` actually caps at 120K, so large batches failed with `TOO_MANY_TOKENS_IN_BATCH`, while `voyage-4-lite` was capped at a third of its real 1M limit. Unsupported `output_dims` on these models were also accepted locally and only rejected later by the API; they now fail at configuration time.
- **PyMuPDF `fitz` import deprecation warning on stdout** — PDF parsing now imports `pymupdf` instead of the legacy `fitz` alias, which since PyMuPDF 1.28.2 prints a deprecation warning to stdout and corrupts MCP stdio clients (e.g. CURe preflight). Adds a regression test asserting parser imports write nothing to stdout.

## [5.2.0] - 2026-07-12

### Breaking Changes
- **DeepSeek, Grok, and Gemini require explicit model** — The baked-in default
  models (`deepseek-v4-flash`, `grok-4-1-fast-reasoning`, and Gemini's prior
  fallback/default path) have been removed. Users must now set `llm.model` (or
  per-role model override) explicitly for these providers.

### Added
- **Rust-native file scanner** — Directory scanning can now use a Rust extension (`chunkhound_native`) built on the `ignore` crate's parallel `WalkBuilder`, replacing the Python `os.walk`-based scanner. Enabled by default when the native extension is installed (`CHUNKHOUND_USE_RUST=0` to opt out); falls back to the Python scanner automatically when the extension is absent or for patterns the fast path can't handle.
- **Database compaction** — DuckDB databases now auto-compact via an atomic swap when fragmentation crosses `database.fragmentation_threshold_pct`, reclaiming disk space with no indexing downtime and no disruption to concurrent MCP/daemon access.
- **PowerShell language support** — `.ps1`/`.psm1` files are now parsed with function/class/method/property/enum-aware chunks instead of the generic text fallback.
- **Metal language support** — `.metal` shader files (MLX-style kernels) now parse via the C++ grammar for struct/function-aware chunks.
- **HAML indexing** — `.haml` files, previously skipped entirely, are now indexed and searchable as text.
- **Global configuration file** — Cross-project defaults (embedding provider/key, LLM configuration, research options, etc.) can now be set once via a global config file, loaded from `CHUNKHOUND_GLOBAL_CONFIG_FILE` or auto-discovered from standard user locations.
- **Python 3.14 support** — ChunkHound now runs on Python 3.14; `tree-sitter-language-pack` upgraded 0.9.0 → 0.13.0 and DuckDB pinned to 1.4.4.
- **Gemini configurable thinking** — The Gemini provider now supports configurable `thinking_level`/`thinking_budget` parameters.
- **`start-proxy.sh`** — Helper script for running ChunkHound's stdio MCP server behind a streamable-HTTP proxy, for MCP clients that require HTTP transport.
- **Git diff search** — Semantic search over git history: `--last-n <N>`, `--commit-range <A..B>`, `--commit-hash <hash>`. Available in CLI (`chunkhound search`, `chunkhound research`) and MCP tools (`search`, `code_research`). `--vector-source` controls scope: `diff` (default), `both` (merge with DB index), `db` (DB only). Staged-changes search (`git diff --cached`) is not included in this release.
- **Claude Opus 4.8 support**: the Anthropic provider now gives Opus 4.8 full Opus 4.7 capability parity: adaptive-only extended thinking (an explicit `manual` request auto-resolves to adaptive), effort levels `low`/`medium`/`high`/`xhigh`/`max`, and the task-budgets beta. The pinned `claude-opus` offline fallback was bumped to `claude-opus-4-8`. Fixes a `400 "thinking.type.enabled is not supported for this model"` error when targeting `claude-opus-4-8` with thinking enabled.
- **Websearch CLI command and MCP tool** — New `chunkhound websearch "<query>"` CLI subcommand and matching `websearch` MCP tool let coding agents pull external context into the loop without leaving it. Searches DuckDuckGo, fetches the top results, converts them to Markdown, runs `code_research` over a transient in-memory index of the fetched pages, and returns a single cited answer with local tmpdir paths rewritten back to source URLs. Per-request timeout configurable via `CHUNKHOUND_WEBSEARCH_TIMEOUT_SECONDS` (default 600s). `markdownify` and `zendriver==0.15.3` are new core dependencies.
  - **System Chrome via zendriver over CDP** — Rich page fetches drive the system-installed Google Chrome directly through zendriver's raw CDP bindings. No Node runtime, no bundled Chromium download, no `playwright install` step, and no `chunkhound[browser]` extra to opt into — it works out of the box when Chrome ≥124 is present. Chrome resolution probes known install paths and version-checks the binary (zendriver's CDP binding requires `Response.charset`, which only Chrome ≥124 emits); any verification failure (missing binary, too old, unparseable `--version`) collapses to a warning and the urllib fallback rather than raising.
  - **Robust PDF handling** — PDF detection inspects real response headers before Chrome's PDF viewer engages, verifies the `%PDF-` magic bytes (so endpoints returning HTML under an `application/pdf` Content-Type fall through to HTML→markdown instead of corrupting the result set), and refetches PDFs via urllib with Chrome's cookies forwarded so cookie-gated PDFs (signed URLs, session-protected docs) still work — redirects on the cookie-bearing request are blocked to prevent cross-origin credential leakage. Fetches whose rendered markdown is whitespace-only fail explicitly instead of writing zero-byte files into the result set.
  - **LLM query expansion** — Each websearch query is now expanded via the utility LLM into 3 DuckDuckGo-optimized variants, run and merged with URL-based deduplication, improving result coverage for a single search. Falls back to the original single query when no LLM is configured or the expansion call fails.
- **`chunkhound mcp --read-only` (DuckDB)** — Point an MCP client at a pre-indexed database — shared, mounted read-only, or otherwise untouchable — without risking writes from the indexer or daemon. Regex search still works; writes through the provider raise. Also exposed as `database.read_only`; rejected for non-`mcp` subcommands.

### Changed
- **DeepSeek/Grok refactored to data-driven registry** — Per-provider
  subclasses replaced with a unified `OpenAICompatibleSpec` registry.
  Adding a new OpenAI-compatible provider is now a data entry + a few
  type annotations instead of a full subclass. Net: -527 lines.
- **Vue template metadata schema for v-model directives** — The shape of metadata produced for `v-model` (and `v-model:arg`) directives has changed:
  - Old: `model_modifier` (string)
  - New: `modifiers` (list of strings) + `model_argument` (optional string for `v-model:foo` style bindings)

  The previous `model_modifier` field was already semantically incorrect on many real cases (it was derived from the tree-sitter `directive_argument` node and could not properly distinguish arguments from modifiers or represent multiple modifiers). The new fields are more correct and consistent with how `parse_vue_directive` works. This is a breaking change for any code or LLM prompts that directly inspected `chunk.metadata["model_modifier"]` on Vue chunks. Most other Vue directive metadata keys (`event_name`, `property_name`, `slot_name`, etc.) are unchanged in meaning.

### Enhanced
- **Depth exploration research performance** — Deep code research's Phase 1.5 depth-exploration step no longer fires one concurrent HTTP rerank call per exploration query (which could overload the reranking server); it now scores chunks via in-database cosine similarity, tracks found chunks globally across iterations to avoid re-scanning covered ground, and parallelizes gap-cluster unification — reducing wall-clock time on large research runs while improving output coverage. Per-step timings are now visible in the terminal progress tree, and the exploration query token budget is configurable.

### Performance
- **Skipped-file re-scan avoidance** — Files skipped during parsing (binary, unknown type, oversized config, timeout) are now recorded in the database with a skip reason, so unchanged skipped files are bypassed on subsequent indexing runs instead of being re-queued and re-skipped every time — saves up to ~10 minutes per run on large codebases.

### Fixed
- **Multi-source URL provenance in fact extraction** — URL-backed facts in
  multi-source clusters are now correctly skipped instead of being stored
  with the URL as a file-path, which broke file-scoped retrieval. New-style
  facts missing a `location` field are also skipped instead of defaulting
  to line 1-1.
- **MCP websearch traceback pollution** — Error output from research
  subprocesses strips internal Python traceback frames, keeping only the
  last meaningful error line.
- **MCP string return passthrough** — Tools returning raw strings (e.g.
  websearch results) now pass through as markdown instead of being wrapped
  in JSON objects.
- **OpenAI-compatible embedding config forwarding** — `timeout`, `batch_size`, and `max_retries` config values are now correctly forwarded to the OpenAI embedding provider factory path; previously they were silently dropped and every OpenAI-compatible provider ran with hardcoded defaults regardless of configuration.
- **Indexing batch_size forwarding** (issue #244) — `embedding_batch_size`, `db_batch_size`, and `max_concurrent_batches` config are now honored by `process_directory`, fixing silently-ignored `batch_size: 1` workarounds for limited providers.
- **tiktoken special-token crash** (issue #315) — Source files containing tokenizer special-token literals (e.g. `<|endoftext|>`) no longer abort the entire embedding batch with a "disallowed special token" error.
- **tiktoken stall on blocked networks** — Token estimation no longer stalls on the connect timeout when the tiktoken BPE-file download host is network-blocked; falls back to a character-count heuristic and negative-caches the failure so the warning fires at most once per model per process.
- **Embedding rate-limit backoff** (issue #298) — 429 responses now honor the `retry-after`/`x-ratelimit-reset-requests` header (or a parsed "try again in X seconds" message) with exponential backoff capped at 120s and jitter, instead of a flat 1–2s linear retry that hammered the provider.
- **Orphaned subprocess cleanup** — OpenCode CLI, the internal `_quickresearch` helper, and the MCP proxy no longer leave orphaned child processes behind when their parent exits, is cancelled, or dies unexpectedly.
- **Claude Code CLI subprocess auto-updates** — The Claude Code CLI auto-updater is now disabled for ChunkHound's subprocess invocations, preventing unexpected version changes mid-run.
- **Path-filter hidden file/directory misclassification** — Hidden directories (e.g. `.github`) and hidden files with extensions (e.g. `.eslintrc.js`) are no longer misclassified against each other in `path_filter` matching for regex/semantic search.
- **Multi-hop search result cap** — Multi-hop search now correctly bounds its initial fetch by `result_limit` (previously bypassed it), and a crash when `result_limit` is `None` in exhaustive mode is fixed.
- **LanceDB migration on PyArrow 23** — Metadata is now serialized correctly during schema migration, preventing an `ArrowTypeError` when restoring existing chunks after an embedding schema change.
- **Gitignore respected at repository roots** — Directory scans now honor `.gitignore` rules, including nested-gitignore-driven pruning, when scanning from a repository root; previously some ignored trees were still walked.

### Security
- **Path-filter SQL substring leak** — Fixed a path-filter normalization bug in `DuckDBProvider` where substring matches could leak results across directory boundaries (e.g. a filter for `src` could match `src_utils/`).

## [5.1.0] - 2026-05-20

### Breaking Changes
- **MCP `search` response format changed to markdown** — The `search` tool now returns lean
  markdown strings instead of JSON objects, with syntax-highlighted code fences, similarity
  percentages (semantic search), and a pagination footer. MCP clients that parse raw search
  output as JSON must migrate to the new format.

### Added
- **`--index-unknown-files` flag** — Files with unrecognized extensions are now indexable as
  plain text (binary files are still skipped). Enabled via `--index-unknown-files` CLI flag,
  `indexing.index_unknown_files` config key, or `CHUNKHOUND_INDEXING__INDEX_UNKNOWN_FILES` env var.
- **Proto, GraphQL, XML, config, and Dockerfile support** — `.proto`, `.graphql`, `.gql`,
  `.xml`, `.ini`, `.properties`, `.conf`, `.cfg`, and extensionless `Dockerfile`/`Jenkinsfile`
  files are now indexed by default. `.env` files are explicitly excluded to prevent secret leakage.
- **`chunkhound.ai` onboarding** — Interactive CLI setup is replaced with guided onboarding at
  chunkhound.ai; local backend is now configured explicitly rather than through prompts.

### Fixed
- **MCP startup HNSW crash** — MCP server no longer fails with a `CreateDeltaIndex` assertion
  on startup against databases missing the unique `(chunk_id, provider, model)` index from v5.0.0.
  HNSW recreation now runs outside the transaction (issue #280).
- **WAL validation HNSW crash** — WAL pre-flight validation now uses in-memory+ATTACH, preventing
  a C++ abort when the WAL contained HNSW operations from a prior session (issue #273).
- **`--db` nested directory bug** — Passing an explicit file path (e.g. `--db /path/to/chunks.db`)
  no longer creates a `chunks.db/chunks.db` nested directory; known DB extensions (`.db`,
  `.duckdb`) are now correctly identified as file paths (issue #215).
- **Parser install hints** — C# error messages now show the correct PyPI package
  `tree-sitter-c-sharp` (was `tree-sitter-csharp`); Makefile shows `tree-sitter-make`;
  SCSS points to `tree-sitter-language-pack` (issue #267).

## [5.0.0] - 2026-05-05

### Breaking Changes
- **Config precedence reordered** — Local `.chunkhound.json` now takes precedence over
  environment variables. If you relied on env vars overriding project-level settings,
  use CLI arguments instead.
- **`--config` now overrides local `.chunkhound.json`** — Previously, a project-local
  `.chunkhound.json` took precedence over an explicit `--config` path. Now `--config`
  wins. If you relied on local `.chunkhound.json` shadowing a shared config file, move
  that override into CLI arguments.
- **Missing `--config` / `CHUNKHOUND_CONFIG_FILE` path now raises** — A non-existent
  config file path used to be silently ignored; it now raises `ValueError` with an
  actionable message.
- **`DEFAULT_LLM_TIMEOUT` doubled** — Default LLM request timeout increased from 60 s
  to 120 s for all providers (was already 120 s for Gemini; now uniform).
- **HTTP MCP server removed** — ChunkHound now supports stdio transport only for MCP connections
  - `chunkhound mcp http` command removed
  - `--http`, `--port`, `--host` CLI flags removed
  - FastMCP dependency removed
  - Migration: Use `chunkhound mcp` (stdio) instead. All major MCP clients (Claude Code, Claude Desktop, VS Code) support stdio transport.
  - Rationale: Simplified codebase, reduced dependencies, focused on primary use case (stdio is the standard for MCP)
- **Unsupported file types no longer indexed as plain text** — Files with unrecognized extensions are now skipped instead of being force-parsed as plain text. Files with known text extensions (.txt, .log, .cfg, .conf, .ini) are unaffected.
- **Claude Code CLI default model changed** from `claude-sonnet-4-5-20250929` to `claude-haiku-4-5-20251001`. Users who relied on the default model will see different cost/quality characteristics. Set `llm.model`, `llm.utility_model`, or `llm.synthesis_model` explicitly to retain previous behavior.
- **Anthropic provider upgraded to Claude Opus 4.7/4.6 and Sonnet 4.6**
  - `anthropic` dependency minimum bumped to `>=0.96.0,<1.0.0`
  - Default Anthropic utility and synthesis models changed to ChunkHound's `claude-haiku` sentinel. This is intentional: current Claude Haiku is capable enough for synthesis, is Anthropic's cheapest available Claude model, and Anthropic does not currently offer a true low-cost utility tier. Users who prefer maximum synthesis quality can override `synthesis_model`.
  - Default Claude Code CLI model changed to the same `claude-haiku` sentinel. ChunkHound still honors its Claude env overrides first; otherwise it preserves the sentinel so Claude Code can resolve the latest matching alias itself.
  - Removed module symbols `BETA_EFFORT` and `EFFORT_SUPPORTED_MODELS`. Callers should use the `supports_effort(model)` / `supports_effort_level(model, level)` predicates instead.
  - `thinking_enabled=True` with `thinking_mode="auto"` resolves to adaptive only for adaptive-capable models such as Opus 4.6/4.7, Sonnet 4.6, and Mythos. The pinned Haiku fallback remains manual-mode thinking.
  - `anthropic_prompt_caching` defaults to `false` because ChunkHound requests rarely reuse prompt prefixes enough to offset Anthropic cache-write costs. To opt in, set `CHUNKHOUND_LLM_ANTHROPIC_PROMPT_CACHING=true` or pass `--llm-anthropic-prompt-caching`.
  - Invalid `thinking_mode` values and sub-20000 `task_budget_tokens` now raise `ValueError` instead of warning-and-coercing.

### Added
- **Elixir language support** — Full Elixir parsing (32nd language) via tree-sitter-elixir: modules, functions, macros, protocols, structs, specs, and import/alias/require statements.
- **TwinCAT/Structured Text parser** — IEC 61131-3 Structured Text (`.TcPOU`) files for PLC development are now fully searchable.
- **HTML, CSS, SCSS, and Jinja parsers** — Full tree-sitter parsing for web languages: HTML (`.html`, `.htm`, `.xhtml`), CSS (`.css`), SCSS/Sass (`.scss`, `.sass`), and Jinja templates (`.jinja`, `.j2`, `.njk`, `.erb`, `.ejs`). SCSS preprocessing handles `#{...}` interpolations for correct AST byte offsets. Import resolution is supported for all four languages.
- **Grok (xAI) LLM provider** — xAI Grok models are now supported for deep code research via the `code_research` tool.
- **Matryoshka embeddings** — OpenAI and VoyageAI providers now support Matryoshka truncation for flexible vector dimensions; default OpenAI model upgraded to `text-embedding-3-large`.
- **`openai_compatible` embedding provider** — Connect any OpenAI-compatible embedding endpoint with configurable SSL verification, auth, and dimension support.
- **Azure OpenAI embeddings** — Native Azure OpenAI embedding support with `azure_endpoint`, `api_version`, and `azure_deployment` configuration options.
- **VoyageAI ranking support** — VoyageAI provider now supports reranking for improved search result quality.
- **Claude Opus 4.7 / Opus 4.6 / Sonnet 4.6 support** — Adaptive thinking mode (auto / off / manual / adaptive selector), expanded effort levels (`low`, `medium`, `high`, `xhigh` (Opus 4.7 only), `max` (4.6+)), opt-in prompt caching with configurable TTL (`5m` / `1h`), and the task-budgets beta (Opus 4.7 only, advisory cap for agentic loops, min 20000 tokens).
- **New `LLMConfig` fields** — `anthropic_thinking_mode`, `anthropic_thinking_display`, `anthropic_prompt_caching`, `anthropic_cache_ttl`, `anthropic_task_budget_tokens` (and matching `CHUNKHOUND_LLM_ANTHROPIC_*` env vars and `--llm-anthropic-*` CLI flags). The pre-existing `anthropic_thinking_enabled`, `anthropic_thinking_budget_tokens`, `anthropic_interleaved_thinking`, `anthropic_effort`, `anthropic_context_management_enabled`, and `anthropic_clear_*` fields are now also readable from env and CLI.
- **Embedded SQL detection** — SQL embedded in string literals is detected and indexed by default across Python, Java, JavaScript, TypeScript, C#, Go, Rust, and PHP. Disable with `--no-detect-embedded-sql` or `CHUNKHOUND_INDEXING__DETECT_EMBEDDED_SQL=false`.
- **OpenAI Responses API** — Deep code research now supports reasoning models (gpt-5.1, gpt-5.1-codex, o-series, gpt-5-pro) via the Responses API, with automatic routing based on model compatibility across 30+ models.
- **Reasoning effort control** — Configurable LLM reasoning effort (`none`/`minimal`/`low`/`medium`/`high`) for deep research via `CHUNKHOUND_LLM_CODEX_REASONING_EFFORT` with per-role overrides.
- **Structured JSON output** — Responses API maintains schema validation consistency across both Chat Completions and Responses endpoints.
- **Multi-client MCP daemon** — Multiple MCP clients can share a single DuckDB connection via a background daemon, eliminating lock conflicts in multi-session workflows.
- **`--perf-diagnostics` mode** — `chunkhound index --perf-diagnostics` collects per-batch timing metrics and detects performance regressions via linear regression and z-score analysis, outputting a JSON diagnostics file.
- **`--path-filter` for research** — `chunkhound research --path-filter <dir>` scopes deep code research to a subdirectory.
- **PHP config-literal parsing** — PHP files with top-level `return [...]` arrays are now searchable.
- **Universal config-literal parsing** — Exported configuration objects and arrays in Python, JavaScript, TypeScript, and JSX/TSX are now discoverable through semantic search.
- **Watchman live-indexing operator docs** — Documents the private `.chunkhound/watchman/` sidecar, fail-fast startup/no-implicit-fallback behavior, `daemon_status` health interpretation, and the rollout/default-switch gate for making Watchman the primary backend.
- **Dart language support** — `.dart` files are now fully searchable via tree-sitter parsing: classes, functions, methods, constructors, and import/export statements (33rd language).
- **Lua language support** — `.lua` files are now parsed and indexed via tree-sitter, covering functions, tables, and module patterns.
- **T-SQL (SQL Server) parser** — SQL Server T-SQL (`.sql`) files are now fully parsed and searchable via tree-sitter.
- **`chunkhound autodoc` command** — Generates a static Astro documentation site from codebase research, with provenance citations linked to source references and byte-stable output across platforms.
- **`chunkhound codemap` command** — Maps areas of interest (POIs) in a codebase through deep code research; the `-j` flag enables parallel POI processing with automatic backoff to serial on failure.
- **Configurable disk storage limit** — `database.max_disk_usage_mb` config option (`--max-disk-usage-gb` CLI flag, `CHUNKHOUND_DATABASE__MAX_DISK_USAGE_GB` env var) caps database growth and raises a clear error instead of filling the disk.
- **Anthropic native structured outputs** — Anthropic provider now uses the `structured-outputs-2025-11-13` beta API for guaranteed schema-compliant JSON via constrained decoding, with type-safe Pydantic model responses and extended thinking compatibility.
- **Global gitignore support** — ChunkHound now reads the user's global gitignore file (via `git config --global core.excludesFile`) when building the exclusion list during indexing.

### Changed
- **Watchman default backend** — Watchman is now the default realtime backend on supported native-runtime platforms; `watchdog` and `polling` remain explicit fallback backends.

### Enhanced
- **MCP tool routing** — `code_research` and `search` tool descriptions rewritten for improved LLM routing; cross-references between tools are shown or hidden dynamically based on whether an LLM provider is configured.
- **Daemon overlap guard** — A user-scoped daemon registry is now validated against each project's `daemon.lock` before startup, preventing live parent/child root overlaps (e.g., running daemons for `/workspace` and `/workspace/project` simultaneously). Exact-root reuse across restarts is preserved; sibling roots are allowed.
- **`ChunkType.IMPORT`** — Import statements across all languages now use a dedicated chunk type instead of falling through to `UNKNOWN`, improving search precision.
- **Chunk size enforcement** — All parsers now enforce a central size guard before DB persistence; oversized chunks are split automatically, preventing embedding API failures.
- **Windows compatibility** — Cross-platform temp directory handling for Claude Code CLI provider; `shutil.which` replaces Unix-only `which` for git binary detection.
- **Version management** — Supports PEP 440 pre-release formats (alpha, beta, RC) with safety checks to prevent accidental releases from uncommitted work.
- **Multi-client MCP daemon — index lock conflict handling** — `chunkhound index` now detects a running daemon's lock file on DuckDB conflict: a healthy daemon prints an informational message and exits cleanly; an unresponsive daemon prompts the user to kill it and retry.
- **Python import resolution** — Import statements are now resolved more accurately in Python code research, improving cross-file symbol discovery.

### Performance
- **LanceDB dimension detection** — Table creation now detects embedding dimensions upfront from the configured provider, eliminating the O(n) table recreation penalty during first embedding insertion for large codebases (e.g. 16,000+ chunks no longer require full table migration).

### Fixed
- **Cross-repo data loss** — Re-indexing a subdirectory in a shared workspace no longer deletes other repositories' data from the database (fixes #87).
- **Global gitignore false exclusions** — `~/.gitignore` was incorrectly used as a global excludes fallback, causing all files to be excluded when a dotfiles repo contained broad patterns like `*` (fixes #216).
- **MCP startup error visibility** — DuckDB lock conflicts and config validation errors now surface as JSON-RPC error responses instead of silently exiting, with a specific hint to kill stale processes on lock conflicts.
- **Gemini LLM timeout** — All `code_research` calls no longer fail immediately; the 120s timeout was being passed as 120ms to the google-genai SDK.
- **Gemini LLM initialization** — Gemini provider no longer fails to register when `base_url` is present in config, restoring `code_research` availability.
- **VoyageAI `api_base`→`base_url`** — voyageai ≥0.3.7 renamed the parameter; ChunkHound now detects the correct key at runtime, preventing Azure ML endpoint rejections.
- **`tree-sitter-language-pack` 1.0.0 incompatibility** — Pinned to `<1.0.0` to prevent fresh installs from pulling the breaking release that made YAML, MATLAB, Swift, and other language-pack parsers fail at startup.
- **Global chunk deduplication** — YAML and Universal parsers now participate in chunk deduplication, preventing duplicate chunk IDs that caused indexing failures on repeated config values.
- **`hdbscan` startup crash under numpy 2.x** — Replaced `hdbscan` package (which uses the numpy 1.x ABI) with `sklearn.cluster.HDBSCAN` (already a dependency), eliminating MCP daemon startup failures on systems running numpy 2.x.
- **Windows MCP unicode safety** — MCP server stdout on Windows is now reconfigured with `errors='backslashreplace'` to prevent crashes when source files contain non-UTF-8 bytes; applied to both `main()` and `main_sync()` entry points (fixes #225).
- **HDBSCAN outlier cluster assignment** — Outliers in Phase 2 cluster merging were mapped to incorrect final cluster indices, causing code research results to be grouped with unrelated code. Fixed by threading the cluster-id-to-final-index mapping through the outlier merge step.
- **Symlink path preservation** — Worktree and repository symlink paths are now stored as their symlink paths during indexing instead of being silently resolved to their targets (fixes #102).

### Removed
- **`CHUNKHOUND_EMBEDDING_OPTIMIZATION_BATCH_FREQUENCY`** — Database optimization now runs once at indexing end; the per-batch frequency config option is removed.

## [4.0.1] - 2025-11-12

### Fixed
- Package build configuration now excludes test fixtures from distribution, reducing package size and removing unnecessary test data from published releases

## [4.0.0] - 2025-11-12

### Added
- Map-reduce synthesis for dramatically improved research accuracy - clusters related files and synthesizes them separately before combining insights
- Compact numbered citation system `[1][2][3]` replacing verbose `file.py:123` references for better readability
- Automatic query expansion with intelligent deduplication to find more relevant results
- Structured JSON output support for LLM providers enabling programmatic research workflows
- Tree progress display with event system for visual research feedback
- `chunkhound research <query>` command for direct code research without starting MCP server
- `chunkhound index --simulate [--json]` - Dry-run mode showing which files would be indexed without making changes
- `chunkhound diagnose [--json]` - Troubleshooting command comparing ChunkHound's decisions vs git's ignore rules
- `chunkhound calibrate` - Automatic batch size performance tuning for Qwen3 reranker
- `--show-sizes` flag for file size reporting during indexing
- Swift language support with tree-sitter parsing for classes, protocols, functions, and properties (`.swift`, `.swiftinterface`)
- Objective-C support with content detection to disambiguate from MATLAB (`.m` files)
- Zig language support with comprehensive tree-sitter parsing
- Haskell language support for functions, types, classes, and modules (`.hs`, `.lhs`, `.hs-boot`, `.hsig`, `.hsc`)
- HCL (HashiCorp Configuration Language) support for Terraform with nested object parsing (`.hcl`, `.tf`, `.tfvars`)
- Vue.js Single File Component (SFC) support with specialized parsing for template, script, and style sections
- Svelte Single File Component support with specialized parsing for template, script, and style sections (`.svelte`)
- Vue cross-reference tracking between template elements and script definitions for enhanced semantic understanding
- PHP language support with comprehensive parsing for classes, interfaces, traits, functions, methods, namespaces, and PHPDoc comments
- RapidYAML parser using native bindings (10-100x faster than tree-sitter for large YAML files)
- Helm template sanitizer for Go template syntax in Kubernetes manifests
- Automatic fallback to tree-sitter parser when RapidYAML encounters issues
- Benchmark harness comparing PyYAML, universal, and RapidYAML performance (`scripts/bench_yaml.py`)
- Repo-aware ignore engine respecting repository boundaries and preventing rule leakage between sibling repos
- Workspace overlay mode collecting .gitignore rules from root and nested files with correct anchoring
- Combined exclusion modes: `indexing.exclude_mode` supports `"combined"`, `"config_only"`, or `"gitignore_only"`
- Wildcard directory segment matching for patterns like `**/.venv*/` and `**/*.phar/`
- Git pathspec capping with fallback to prevent pathspec explosion (default: 128, env: `CHUNKHOUND_INDEXING__GIT_PATHSPEC_CAP`)
- Real-time telemetry for git pathspec usage and exclusion sources
- TEI (Text Embeddings Inference) reranking format support alongside Cohere format
- Automatic reranker format detection from response field names (Cohere vs TEI)
- Thread-safe format caching for consistent reranker behavior across requests
- Authorization header support for TEI endpoints with `--api-key` flag
- Qwen3 reranker with automatic batch size calibration for optimal performance
- Async regex search methods for concurrent search operations
- Claude Code CLI provider with direct integration (`claude-code-cli`)
- Codex CLI provider for synthesis workflows
- AWS Anthropic Bedrock provider using official Anthropic SDK
- Provider-specific synthesis concurrency limits: OpenAI (3), Bedrock (5), Claude CLI (1)
- Smart change detection using checksums for verification when mtime/size differ
- Content hash support in both DuckDB and LanceDB providers
- DuckDB schema migration with `files.content_hash` column (idempotent via `ALTER TABLE IF NOT EXISTS`)
- LanceDB execute_query adapter for lightweight batch SELECT operations
- In-memory database mode for simulate on fresh workspaces (no .chunkhound/ directory created)
- Checkpointing and recovery for more robust indexing coordinator
- Per-file timeout controls: `indexing.per_file_timeout_seconds`, `indexing.per_file_timeout_min_size_kb`
- Configurable host parameter for HTTP MCP server (`--host` for binding to specific interfaces)
- Size-based filtering threshold for structured config files (JSON/YAML/TOML)
- Environment variable override for DB executor timeout: `CHUNKHOUND_DB_EXECUTE_TIMEOUT`
- Comprehensive test suites for Swift, Objective-C, Zig, Java, C#, Python, PHP, Vue, HCL
- Test fixtures for refactored research modules with fake providers and better mocks

### Enhanced
- Native git bindings for gitignore exclusions replacing Python-based pattern matching (10-100x faster indexing)
- Parallel directory discovery with auto-scaling for enterprise monorepos
- Concurrent file parsing using ProcessPoolExecutor across CPU cores
- Lazy parser instantiation reducing startup time
- Single-file fast path using in-process handling (no ProcessPool overhead)
- Single-read checksum verification eliminating redundant file I/O
- Provider-aware embedding concurrency: OpenAI (8 concurrent batches), VoyageAI (40 concurrent batches)
- Automatic retry logic for VoyageAI embedding provider
- Real-time embedding pass: dedicated "embed" phase after quick parse/store for new chunks
- Removed redundant reranking passes from deep research pipeline
- xxHash3-64 replacing SHA-256 for faster file change detection
- Git pathspec capping preventing pathspec explosion (configurable via env)
- In-memory DuckDB for simulate mode on fresh workspaces
- Automatic parser worker auto-scaling to CPU count when timeouts enabled (capped at 32)
- Split progress reporting: "Parsing files" vs "Handling files" with live cumulative info
- Better error messages and truncation detection for LLM responses
- Non-TTY progress fallback properly working in CI environments
- Improved diagnostics for parse/store errors with clearer failure messages
- Post-run prompt to add timed-out files to `indexing.exclude` when interactive
- Skipped file counts broken out into "Unchanged" and "Filtered" buckets
- Raw markdown output from code_research tool for better formatting in Claude
- Lazy imports for MCP-safe stdio operation
- Proper JSON-RPC handshake reliability
- Test-mode patches for Codex CLI integration (env-gated, no production impact)
- Increased startup wait time for Mac CI stability (3s → 5s)
- TEI reranking format comprehensive guide in CLAUDE.md
- Test coverage documentation with refactoring progress
- README improvements with startup profile CAP notes and exclusions section updates
- Benchmark instructions for YAML parser performance testing
- MCP setup improvements with multi-client support and `--show-setup` flag

### Changed
- **BREAKING**: Removed `depth` parameter from `code_research` MCP tool - system now auto-scales synthesis budgets based on repository size
- **BREAKING**: Checksum algorithm switched from SHA-256 to xxHash3-64 for faster file change detection - all files will be reindexed on first run after upgrade
- **BREAKING**: Default exclusion behavior changed - providing `indexing.exclude` list no longer disables .gitignore (use `exclude_mode: "config_only"` for legacy behavior)
- **BREAKING**: RapidYAML is now the default YAML parser (set `CHUNKHOUND_YAML_ENGINE=tree` to revert to tree-sitter)
- **BREAKING**: LanceDB provider now requires `content_hash` column in files schema
- Default per-file timeout enabled: `indexing.per_file_timeout_seconds=3.0` (previously `0`, disabled)
- Parser workers auto-scale to CPU count when timeouts enabled (capped at 32)
- Combined exclusion mode is now default: overlays gitignore + config excludes instead of replacing
- Model defaults updated to Haiku 4.5 for claude-code-cli and bedrock providers
- Deep research service refactored into specialized modules: question_generator, synthesis_engine, budget_calculator, citation_manager, quality_validator
- Search service refactored into strategies: context_retriever, single_hop_strategy, multi_hop_strategy, result_enhancer
- Extracted research pipeline modules: unified_search, query_expander, file_reader, context_manager

### Fixed
- Fixed double "**/" prefix preventing root file matches in default excludes
- Fixed real-time indexing for newly added languages
- Fixed file diversity collapse in deep research using proper reranking
- Fixed TOML parser to extract only matched node content instead of entire file
- Fixed tree-sitter language names for C# and Makefile parsers
- Fixed .gitignore pattern handling and error logging
- Fixed symbol validation inconsistency in Chunk.from_dict()
- Fixed Config.__init__ to respect target_dir kwarg in tests
- Fixed DuckDB `get_file_by_path(as_model=True)` to return correct mtime and size_bytes for accurate skip checks
- Fixed registry provider instance handling (was storing lambda instead of provider)
- Fixed orphaned embeddings cleanup with proper per-call db_path configuration
- Fixed LanceDB optimize() API usage for 0.21.0+ (cleanup_older_than parameter)
- Fixed single-file indexing to use in-process path and call on_batch for immediate storage
- Fixed missing sources in synthesis by using correct chunk.content field (was chunk.code)
- Fixed flaky multi-hop semantic chain test
- Fixed reranker single-batch top_k filtering for consistency across backends
- Fixed concurrent rerank calls using aiohttp (replaced custom socket-based HTTP)
- Fixed MCP stdio flow for code_research end-to-end reliability
- Fixed non-TTY progress manager regression (added minimal Progress shim for CI)
- Fixed exception classes to allow __traceback__ assignment (removed frozen dataclass)
- Fixed Windows path separator issues in gitignore pattern generation and matching
- Fixed ProcessPoolExecutor segfault on Linux by forcing spawn multiprocessing
- Fixed flaky QA test with file processing completion polling
- Fixed real-time indexing flakiness with proper timeout handling and task cleanup

### Removed
- Removed AWS Bedrock provider (consolidated to Anthropic SDK-based Bedrock provider)
- Removed research tools setup section from CONTRIBUTING.md (obsolete)
- Removed obsolete tests incompatible with refactored modular architecture

### Security
- Removed embedded API key from `.chunkhound.json` - use environment variables instead (e.g., `CHUNKHOUND_EMBEDDING__API_KEY`)

## [3.3.1] - 2025-09-25

### Enhanced
- Dependency updates to latest stable versions for improved stability and performance
- Test infrastructure reliability with better provider detection and error handling

### Fixed
- Tree-sitter 0.25.x API compatibility ensuring parsing works with latest language parsers
- Code formatting and import organization for cleaner, more maintainable codebase

## [3.3.0] - 2025-09-21

### Added
- Official Windows support with full CI testing across Windows, macOS, and Ubuntu
- Command-line search functionality (`chunkhound search`) for semantic and regex queries without starting MCP
- CONTRIBUTING.md guidelines
- Setup wizard when `.chunkhound.json` isn't found in the directory

### Fixed
- File exclude patterns (**/tmp/**) on Linux systems
- Regex search path resolution across platforms

## [3.2.0] - 2025-08-24

### Enhanced
- Semantic search upgraded from two-hop to dynamic multi-hop expansion with intelligent stopping criteria, delivering more comprehensive and contextually relevant results while avoiding search explosion

## [3.1.0] - 2025-08-21

### Added
- PDF document parsing and indexing with full text extraction using PyMuPDF integration

### Enhanced
- Language support expanded to 29 languages with comprehensive documentation breakdown

### Fixed
- JSON file parsing now extracts specific node content instead of entire file content, improving search precision and reducing noise

## [3.0.1] - 2025-08-21

### Enhanced
- Documentation site improved with cross-linking between pages and hero image for better navigation
- OpenAI-compatible endpoint flexibility increased by making API keys optional for local deployments
- Test infrastructure reliability improved with comprehensive CI fixes and timeout handling

### Fixed
- JSON file parsing now handles empty chunks correctly, eliminating indexing failures on common JSON patterns
- Test suite stability enhanced with proper background task cleanup and configuration isolation
- GitHub Actions workflow simplified and made more reliable by removing redundant processes

## [3.0.0] - 2025-08-20

### Added
- VoyageAI embedding provider with advanced two-hop semantic search and reranking capabilities
- GitHub Pages documentation site with interactive examples and improved navigation
- Intelligent file exclusion system with .gitignore support and JSON size filtering
- Advanced makefile parsing with dependency analysis for better code comprehension
- Comprehensive test suite for database consistency and integration testing
- Real-time filesystem indexing with MCP integration for live code monitoring

### Enhanced
- Parsing system completely rebuilt with cAST (Code AST) algorithm for universal language support
- Configuration system dramatically simplified with fewer user-facing options for easier setup
- OpenAI provider unified to handle both standard and custom OpenAI-compatible endpoints
- MCP server reliability improved with proper initialization sequencing and watchdog coordination
- Test infrastructure enhanced with Ollama compatibility and extended timeouts
- Directory indexing consolidated between CLI and MCP with shared service architecture

### Fixed
- MCP server initialization blocking resolved - no more startup deadlocks during directory scanning
- Custom OpenAI endpoint configuration now properly recognized and applied
- Real-time indexing now generates missing embeddings for unchanged code chunks
- SSL verification disabled for custom OpenAI-compatible endpoints to support local deployments
- Watchdog filesystem monitoring no longer blocks MCP server startup process
- MCP server properly respects target directory path arguments across all operations

### Removed
- TEI (Text Embeddings Inference) provider support - simplified provider ecosystem
- BGE provider support - consolidated to core providers for better maintenance
- Legacy parsing system replaced with modern cAST algorithm
- Obsolete configuration documentation and setup files cleaned up

## [2.8.1] - 2025-07-20

### Enhanced
- Architecture documentation significantly improved for better LLM comprehension and AI-assisted development workflows

### Fixed
- Type annotation syntax errors that could cause import failures in Python 3.10+ environments
- Enhanced smoke tests now detect forward reference type annotation issues early

## [2.8.0] - 2025-07-20

### Added
- MCP HTTP transport support alongside stdio transport for flexible deployment options

### Enhanced
- Configuration system unified across CLI and MCP components for consistent behavior
- File change processing reliability improved in MCP servers with better debouncing and coordination
- Database portability enhanced with relative path storage

### Fixed
- MCP server initialization deadlocks and startup crashes resolved with proper async coordination
- File deletion handling improved using IndexingCoordinator for better reliability
- MCP server tool discovery enhanced with fallback logic for better error recovery
- File path resolution improved in DuckDB provider for cross-platform consistency

## [2.7.0] - 2025-07-12

### Fixed
- MCP server now uses configured embedding model instead of hardcoded text-embedding-3-small default, ensuring semantic search works with any configured model
- MCP test environment improvements with comprehensive test data and configuration files

## [2.6.3] - 2025-07-10

### Fixed
- Configuration merge precedence now correctly preserves environment variables over JSON config values
- MCP server semantic search now works properly when running from different directories

### Removed
- Removed obsolete Ubuntu 20 Dockerfile as issue was resolved in configuration system

## [2.6.2] - 2025-07-10

### Fixed
- MCP server now properly loads embedding provider configuration from target directory

## [2.6.1] - 2025-07-10

### Fixed
- MCP server now properly respects CLI-provided project root directory for configuration loading
- Configuration files (.chunkhound.json) are now correctly loaded when running MCP server from different directories

## [2.6.0] - 2025-07-10

### Fixed
- MCP server crashes on Ubuntu and Linux systems when running from different directories by fixing database path resolution and process coordination
- Enhanced TaskGroup error reporting to show underlying causes instead of generic wrapper errors
- Configuration file loading in MCP server now properly respects .chunkhound.json files in target directories
- Database lock conflicts between multiple MCP instances resolved with proper process detection

### Enhanced
- Docker test infrastructure for MCP server validation to prevent future regressions
- Improved error messages for debugging MCP server issues with detailed analysis

## [2.5.4] - 2025-07-10

### Fixed
- MCP server reliability on Ubuntu and other Linux distributions when running from different directories
- Database path resolution consistency across all MCP server components

## [2.5.3] - 2025-07-10

### Fixed
- MCP server communication reliability improved by removing debug logging that interfered with JSON-RPC protocol

## [2.5.2] - 2025-07-10

### Added
- Automatic database optimization during embedding generation to maintain performance with large datasets (every 1000 batches, configurable via `CHUNKHOUND_EMBEDDING_OPTIMIZATION_BATCH_FREQUENCY`)

### Fixed
- MCP server compatibility on Ubuntu and other strict platforms by preserving virtual environment context in subprocesses
- OpenAI embedding provider crash on Ubuntu due to async resource creation outside event loop context

## [2.5.1] - 2025-01-09

### Fixed
- Project detection now properly respects CHUNKHOUND_PROJECT_ROOT environment variable, ensuring MCP command works correctly when launched from any directory
- Removed duplicate MCP parser function that could cause confusion

## [2.5.0] - 2025-01-09

### Enhanced
- MCP positional path argument now controls complete project scope - database location, config file search, and watch paths are all set to the specified directory instead of just watch paths

### Fixed
- MCP launcher import path resolution when running from different directories, eliminating TaskGroup errors on Ubuntu and other strict platforms

## [2.4.4] - 2025-01-09

### Fixed
- Ubuntu TaskGroup crash fixed by removing problematic directory change in MCP launcher

## [2.4.3] - 2025-01-09

### Fixed
- MCP server now works correctly when launched from any directory, not just the project root
- Fixed path resolution inconsistencies that caused TaskGroup errors on Ubuntu deployments

## [2.4.2] - 2025-01-09

### Added
- MCP command now accepts optional path argument to specify directory for indexing and watching (defaults to current directory)

### Fixed
- Parser architecture inconsistencies resolved across C, Bash, and Makefile parsers for consistent search functionality
- MCP server database duplication eliminated through proper async task isolation
- LanceDB storage growth controlled with automatic optimization during quiet periods
- MCP server reliability improved with corrected import structure and dependency resolution
- Python parser behavior now consistent between CLI and MCP modes
- Search operation freezes after file deletion resolved with proper thread safety

## [2.4.1] - 2025-01-09

### Fixed
- Package structure consolidated under chunkhound/ directory for improved import reliability and Python packaging best practices

## [2.4.0] - 2025-01-09

### Fixed
- LanceDB storage growth issue resolved with automatic database optimization during quiet periods
- Configuration system project root detection for .chunkhound.json files improved

### Changed
- Enhanced database provider architecture with capability detection and activity tracking
- Modernized configuration system by removing legacy registry config building

## [2.3.1] - 2025-07-09

### Fixed
- MCP server communication reliability improved by preventing stderr output from corrupting JSON-RPC messages
- Enhanced configuration documentation with automatic .chunkhound.json detection examples

## [2.3.0] - 2025-07-08

### Changed
- **BREAKING**: Configuration system completely refactored with centralized management and clear precedence hierarchy
- **BREAKING**: Automatic configuration file loading removed - config files now only load with explicit `--config` flag
- **BREAKING**: Environment variables standardized to `CHUNKHOUND_*` prefix with `__` delimiters (e.g., `CHUNKHOUND_EMBEDDING__API_KEY`)
- **BREAKING**: Legacy `OPENAI_API_KEY` and `OPENAI_BASE_URL` environment variables no longer supported

### Added
- Complete CLI argument coverage for all configuration options
- Centralized configuration precedence: CLI args → Config file → Environment variables → Defaults
- Comprehensive migration guide for updating existing configurations
- Database file gitignore pattern for Lance database files

### Fixed
- MCP server database duplication caused by shared transaction state across async tasks
- Parser architecture inconsistencies for C, Bash, and Makefile language parsers
- Configuration auto-detection issues that caused deployment complexity

## [2.2.0] - 2025-01-07

### Fixed
- Database freezing during concurrent file operations through proper async/sync boundary handling
- Thread safety issues in DuckDB provider with synchronized WAL cleanup and operation timeouts
- LanceDB duplicate file entries through atomic merge operations and path normalization
- File deletion operations now properly handle async contexts without blocking the event loop

### Changed
- Aligned LanceDB provider with serial executor pattern for consistency with DuckDB
- Improved path normalization to handle symlinks and different path representations
- Enhanced database operation reliability with proper thread isolation

### Added
- Support for complete configuration storage including API keys in .chunkhound.json files
- Consolidated embedding provider creation system for consistent behavior across CLI and config files

## [2.1.4] - 2025-07-03

### Fixed
- CLI argument defaults no longer override config file values
- Updated dependencies via uv.lock

## [2.1.3] - 2025-07-03

### Changed
- Consolidated embedding provider creation to use single factory pattern for consistency
- Reduced embedding provider log verbosity for cleaner output

## [2.1.2] - 2025-07-03

### Fixed
- API key configuration loading from .chunkhound.json files
- Configuration precedence documentation to match actual behavior

### Added
- Complete configuration examples with API key and security guidance

## [2.1.1] - 2025-07-03

### Added
- Centralized version management system for consistent versioning across all components

### Changed
- Simplified version updates through automated scripts
- Enhanced installation and development documentation
- Code formatting improvements and linting cleanup

### Fixed
- Version consistency across CLI, MCP server, and package initialization
- Import statement in package `__init__.py` for better module exposure

## [2.1.0] - 2025-07-02

### Fixed
- Database duplication in MCP server by implementing single-threaded executor pattern
- WAL corruption handling during DuckDB catalog replay
- Parser architecture inconsistencies for C, Bash, and Makefile parsers
- DuckDB foreign key constraint transaction limitations
- Python parser CLI/MCP divergence through unified factory pattern
- Connection management architectural violations

### Changed
- Consolidated database operations through DuckDBProvider executor pattern
- Simplified ConnectionManager to handle only connection lifecycle
- Updated file discovery patterns to include all 16 supported languages
- Removed deprecated connection methods and schema fields
- Enhanced transaction handling with contextvars for task isolation

### Added
- Automatic database migration system for schema updates
- Enhanced parser functionality for C pointer functions and Bash function bodies
- Task-local transaction state management
- Comprehensive executor methods for database operations

## [2.0.0] - 2025-06-26

### Added
- 10 new language parsers: Rust, Go, C++, C, Kotlin, Groovy, Bash, TOML, Makefile, Matlab
- Search pagination with response size limits
- Registry-based parser architecture
- MCP search task coordinator
- Test coverage for file modification tracking
- Comment and docstring indexing for all language parsers
- Background periodic indexing for better performance
- Path filtering support for targeted searches
- HNSW index WAL recovery with enhanced checkpoints
- Embedding cache optimization with CRC32-based content tracking

### Changed
- **BREAKING**: 'run' command renamed to 'index' with current directory default
- **BREAKING**: Parser system refactored to registry pattern
- Centralized language support in Language enum
- Optimized embedding performance with token-aware batching
- Enhanced PyInstaller compatibility
- Improved cross-platform build support (Windows, Ubuntu Docker)
- Enhanced MCP server JSON-RPC communication with logging suppression

### Fixed
- Parser error handling and registry integration
- OpenAI token limit handling
- PyInstaller module path resolution
- Database WAL corruption issues on server exit
- File watcher cancellation responsiveness
- Signal handler safety by removing unsafe database operations
- Windows PyInstaller and MATLAB dependency issues
- Build workflow reliability across platforms

## [1.2.3] - 2025-06-23

### Changed
- Default database location changed to current directory for better persistence

### Fixed
- OpenAI token limit exceeded error with dynamic batching for large embedding requests
- Empty chunk filtering to reduce noise in search results
- Python parser validation for empty symbol names
- Windows build support with comprehensive GitHub Actions workflow
- macOS Intel build issues with UV package manager installation
- Cross-platform build workflow reliability

### Added
- Windows build support with automated testing
- Enhanced debugging for build processes across platforms

## [1.2.2] - 2024-12-15

### Added
- File watching CLI for real-time code monitoring

### Changed
- Unified JavaScript and TypeScript parsers
- Default database location to current directory

### Fixed
- Empty symbol validation in Python parser

## [1.2.1] - 2024-11-28

### Added
- Ubuntu 20.04 build support
- Token limit management for MCP search

### Fixed
- Duplicate chunks after file edits
- File modification detection race conditions

## [1.2.0] - 2024-11-15

### Added
- C# language support
- JSON, YAML, and plain text file support
- File watching with real-time indexing

### Fixed
- File deletion handling
- Database connection issues

## [1.1.0] - 2025-06-12

### Added
- Multi-language support: TypeScript, JavaScript, C#, Java, and Markdown
- Comprehensive CLI interface
- Binary distribution with faster startup

### Changed
- Improved CLI startup performance (90% faster)
- Binary startup performance (16x faster)

### Fixed
- Version display consistency
- Cross-platform build issues

## [1.0.1] - 2025-06-11

### Added
- Python 3.10+ compatibility
- PyPI publishing
- Standalone executable support
- MCP server integration

### Fixed
- Dependency conflicts
- OpenAI model parameter handling
- Binary compilation issues

## [1.0.0] - 2025-06-10

### Added
- Initial release of ChunkHound
- Python parsing with tree-sitter
- DuckDB backend for storage and search
- OpenAI embeddings for semantic search
- CLI interface for indexing and searching
- MCP server for AI assistant integration
- File watching for real-time indexing
- Regex search capabilities

For more information, visit: https://github.com/chunkhound/chunkhound

[Unreleased]: https://github.com/chunkhound/chunkhound/compare/v7.0.0...HEAD
[7.0.0]: https://github.com/chunkhound/chunkhound/compare/v6.3.0...v7.0.0
[6.3.0]: https://github.com/chunkhound/chunkhound/compare/v6.2.0...v6.3.0
[6.2.0]: https://github.com/chunkhound/chunkhound/compare/v6.1.0...v6.2.0
[6.1.0]: https://github.com/chunkhound/chunkhound/compare/v6.0.0...v6.1.0
[6.0.0]: https://github.com/chunkhound/chunkhound/compare/v5.2.1...v6.0.0
[5.2.0]: https://github.com/chunkhound/chunkhound/compare/v5.1.0...v5.2.0
[5.1.0]: https://github.com/chunkhound/chunkhound/compare/v5.0.0...v5.1.0
[5.0.0]: https://github.com/chunkhound/chunkhound/compare/v4.0.1...v5.0.0
[4.0.1]: https://github.com/chunkhound/chunkhound/compare/v4.0.0...v4.0.1
[4.0.0]: https://github.com/chunkhound/chunkhound/compare/v3.3.1...v4.0.0
[3.3.1]: https://github.com/chunkhound/chunkhound/compare/v3.3.0...v3.3.1
[3.3.0]: https://github.com/chunkhound/chunkhound/compare/v3.2.0...v3.3.0
[3.2.0]: https://github.com/chunkhound/chunkhound/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/chunkhound/chunkhound/compare/v3.0.1...v3.1.0
[3.0.1]: https://github.com/chunkhound/chunkhound/compare/v3.0.0...v3.0.1
[3.0.0]: https://github.com/chunkhound/chunkhound/compare/v2.8.1...v3.0.0
[2.8.1]: https://github.com/chunkhound/chunkhound/compare/v2.8.0...v2.8.1
[2.8.0]: https://github.com/chunkhound/chunkhound/compare/v2.7.0...v2.8.0
[2.7.0]: https://github.com/chunkhound/chunkhound/compare/v2.6.3...v2.7.0
[2.6.3]: https://github.com/chunkhound/chunkhound/compare/v2.6.2...v2.6.3
[2.6.2]: https://github.com/chunkhound/chunkhound/compare/v2.6.1...v2.6.2
[2.6.1]: https://github.com/chunkhound/chunkhound/compare/v2.6.0...v2.6.1
[2.6.0]: https://github.com/chunkhound/chunkhound/compare/v2.5.4...v2.6.0
[2.5.4]: https://github.com/chunkhound/chunkhound/compare/v2.5.3...v2.5.4
[2.5.3]: https://github.com/chunkhound/chunkhound/compare/v2.5.2...v2.5.3
[2.5.2]: https://github.com/chunkhound/chunkhound/compare/v2.5.1...v2.5.2
[2.5.1]: https://github.com/chunkhound/chunkhound/compare/v2.5.0...v2.5.1
[2.5.0]: https://github.com/chunkhound/chunkhound/compare/v2.4.4...v2.5.0
[2.4.4]: https://github.com/chunkhound/chunkhound/compare/v2.4.3...v2.4.4
[2.4.3]: https://github.com/chunkhound/chunkhound/compare/v2.4.2...v2.4.3
[2.4.2]: https://github.com/chunkhound/chunkhound/compare/v2.4.1...v2.4.2
[2.4.1]: https://github.com/chunkhound/chunkhound/compare/v2.4.0...v2.4.1
[2.4.0]: https://github.com/chunkhound/chunkhound/compare/v2.3.1...v2.4.0
[2.3.1]: https://github.com/chunkhound/chunkhound/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/chunkhound/chunkhound/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/chunkhound/chunkhound/compare/v2.1.4...v2.2.0
[2.1.4]: https://github.com/chunkhound/chunkhound/compare/v2.1.3...v2.1.4
[2.1.3]: https://github.com/chunkhound/chunkhound/compare/v2.1.2...v2.1.3
[2.1.2]: https://github.com/chunkhound/chunkhound/compare/v2.1.1...v2.1.2
[2.1.1]: https://github.com/chunkhound/chunkhound/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/chunkhound/chunkhound/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/chunkhound/chunkhound/compare/v1.2.3...v2.0.0
[1.2.3]: https://github.com/chunkhound/chunkhound/compare/v1.2.2...v1.2.3
[1.2.2]: https://github.com/chunkhound/chunkhound/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/chunkhound/chunkhound/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/chunkhound/chunkhound/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/chunkhound/chunkhound/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/chunkhound/chunkhound/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/chunkhound/chunkhound/releases/tag/v1.0.0
