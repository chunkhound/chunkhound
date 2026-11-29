---
layout: ../../layouts/DocsLayout.astro
title: "CLI Reference"
---

# CLI Reference

All ChunkHound commands and their options.

## Global options

These flags are accepted by every documented command:

| Flag | Description |
|---|---|
| `--config CONFIG` | Configuration file path |
| `--verbose` | Enable verbose logging |
| `--debug` | Enable debug mode |
| `--remote-config-url REMOTE_CONFIG_URL` | URL to fetch remote configuration on startup. HTTPS required; http:// is accepted only for loopback hosts (localhost, 127.0.0.0/8, ::1) as an escape hatch for local development. |
| `--remote-config-auth-header REMOTE_CONFIG_AUTH_HEADER` | Value for the Authorization header when fetching remote configuration. Supports ${VAR} interpolation against the environment at fetch time. |

## `chunkhound index`

Scan and index a directory for code search, generating embeddings for semantic search.

```bash
chunkhound index [path] [options]
```

| Argument | Description |
|---|---|
| `path` | Project directory to index (default: current directory) |

**Options:**

| Flag | Description | Example |
|---|---|---|
| `--simulate` | Dry run: list the files that would be indexed, without changing the database | `--simulate` |
| `--json` | Print --simulate or --check-ignores results as JSON | `--simulate --json` |
| `--all-discovered` | With --simulate: list every discovered file, before files that are unchanged since the last index are removed |  |
| `--show-sizes` | With --simulate: include file sizes in the text output |  |
| `--sort {path,size,size_desc}` | With --simulate: sort by path, by size, or by size descending (largest first) | `--sort size_desc` |
| `--debug-ignores` | With --simulate: print the root directory, the active ignore sources, and the first 10 default excludes to stderr |  |
| `--check-ignores` | Compare ChunkHound's ignore decisions with git's, and report the files where they differ | `--check-ignores --vs git` |
| `--vs {git}` | Tool to compare with, for --check-ignores (default: git) |  |
| `--profile-startup` | Print timings for discovery, cleanup, and the change scan to stderr as JSON |  |
| `--discovery-backend {auto,python,git,git_only}` | How to find files for this run: auto, python, git, or git_only (overrides the configured backend) |  |
| `--perf-diagnostics` | Record timing for each embedding batch and write an analysis report |  |
| `--perf-output PERF_OUTPUT` | Path for the performance report JSON (default: next to the database, with a timestamp) |  |

> **Config options:** settings for the database, embedding, indexing, and LLM providers can also be set with flags not listed here. See [Configuration precedence](/docs/configuration/#configuration-precedence).

> **Note:** `--simulate` is a dry run: it lists the files that would be indexed and does not change the database.

**Examples:**

```bash
chunkhound index
chunkhound index /path/to/project
chunkhound index --simulate
chunkhound index --simulate --json
chunkhound index --check-ignores --vs git
```


## `chunkhound search`

Perform semantic or regex search on indexed code

```bash
chunkhound search <query> [path] [options]
```

| Argument | Description |
|---|---|
| `query` | Search query (text for semantic search, pattern for regex search) |
| `path` | Directory path to search (default: current directory) |

**Options:**

| Flag | Description | Example |
|---|---|---|
| `--semantic` | Perform semantic search (default) |  |
| `--single-hop` | Force single-hop semantic search |  |
| `--multi-hop` | Force multi-hop semantic search |  |
| `--regex` | Perform regex pattern search |  |
| `--page-size PAGE_SIZE` | Number of results per page (default: 10) | `--page-size 5` |
| `--offset OFFSET` | Starting offset for pagination (default: 0) | `--offset 10` |
| `--path-filter PATH_FILTER` | Optional path filter (e.g., 'src/', 'tests/') | `--path-filter src/db/` |
| `--commit-range COMMIT_RANGE` | Git revision range (e.g. 'HEAD~10..HEAD', 'v1.0..v2.0'). |  |
| `--commit-hash COMMIT_HASH` | Single commit hash — searches only that commit's diff (<hash>^..<hash>). |  |
| `--last-n LAST_N_COMMITS` | Last N commits reachable from HEAD (merge commits count). A value above the available history covers the full history. With merged branches the range can include substantially more than N commits (up to ~100 extra in a large repository). |  |
| `--vector-source {diff,db,both}` | Search scope when commit input given: 'diff' (default), 'both', or 'db'. |  |

> **Config options:** settings for the database, embedding, indexing, and LLM providers can also be set with flags not listed here. See [Configuration precedence](/docs/configuration/#configuration-precedence).

> **Note:** Pass the project directory as the positional `path` so its `.chunkhound.json` resolves. A wrong `--db` subpath silently returns 0 results, so verify with a regex search first.

> **Note:** `--regex` ignores git diff flags (`--last-n`, `--commit-range`, `--commit-hash`). For diff-scoped search, use semantic search (default).

**Examples:**

```bash
chunkhound search "authentication flow"
chunkhound search --regex "def.*auth"
chunkhound search "database connection" --path-filter src/db/
chunkhound search "error handling" --page-size 5 --offset 10
chunkhound search "database migration" --commit-range main..HEAD
```


## `chunkhound websearch`

Search the web via DuckDuckGo, fetch the top pages, and run deep research over the fetched content to produce a cited answer. Use it to pinpoint external technical facts before connecting them to local code research.

```bash
chunkhound websearch <query> [options]
```

| Argument | Description |
|---|---|
| `query` | Natural-language or keyword search query (required) |

**Options:**

| Flag | Description |
|---|---|
| `--limit N` | Max results to fetch (1–100, default: 30) |

> **Requires** embedding + LLM + reranker providers. See [Configuration](/docs/configuration#web-search) for setup details.

**Examples:**

```bash
# Pinpoint a technical fact from external docs
chunkhound websearch "OAuth refresh token rotation best practices"

# Limit results
chunkhound websearch "Rust 2025 edition new features" --limit 50
```

## `chunkhound fetchurl`

Fetch a single URL (HTML or PDF), extract its content, and return a focused Markdown answer. Use it to pull a specific page into the loop without running a full web search.

```bash
chunkhound fetchurl <url> [options]
```

| Argument | Description |
|---|---|
| `url` | Absolute `http://` or `https://` URL (required) |

**Options:**

| Flag | Description |
|---|---|
| `--query TEXT`, `-q TEXT` | Optional question to focus the extraction. When set, enables rerank+elbow on long pages (default: `""`) |
| `--fetchurl-rerank-threshold-tokens N` | Token count above which chunk-rerank is used instead of truncate (default: 15000) |
| `--fetchurl-truncate-tokens N` | Token cap applied to the truncate-option input before the LLM call (default: 15000) |
| `--fetchurl-max-retries N` | Fetch attempts including the first, with exponential backoff (default: 3; range 1–10) |

> **Requires** LLM + reranker providers. See [Configuration](/docs/configuration#fetch-url) for setup details.
>
> **Note:** hosts resolving to loopback / private / link-local / reserved / multicast / unspecified addresses are rejected.

**Examples:**

```bash
# Extract a whole page into a Markdown summary
chunkhound fetchurl https://example.com/spec.html

# Focus the extraction on a specific question
chunkhound fetchurl https://example.com/rfc.pdf -q "how are retries bounded?"
```

## `chunkhound research`

Deep code research. Generates a synthesized answer with citations by searching the codebase, reading relevant files, and using an LLM to analyze the results.

```bash
chunkhound research <query> [path] [options]
```

| Argument | Description |
|---|---|
| `query` | Research question (required) |
| `path` | Project directory (default: `.`) |

**Options:**

| Flag | Description |
|---|---|
| `--path-filter PATH` | Filter results by file path |
| `--last-n N` | Research changes from the last N commits |
| `--commit-range RANGE` | Research a git revision range, such as `v2.4..HEAD` or `main..HEAD` |
| `--commit-hash HASH` | Research changes introduced by one commit |
| `--vector-source {diff,both,db}` | With git history options, choose changed code only (`diff`), diff plus indexed DB (`both`), or indexed DB only (`db`) |
| `--config PATH` | Path to configuration file |
| `--verbose` | Verbose output |
| `--debug` | Debug output |

**Examples:**

```bash
# Research a topic
chunkhound research "How does the auth system work?"

# Scoped to a subdirectory
chunkhound research "How are database migrations handled?" --path-filter src/db/

# Summarize a large PR or release range for reviewers
chunkhound research "Summarize behavior changes for reviewers" --commit-range main..HEAD

# Draft changelog-ready bullets from implementation changes
chunkhound research "What changed in billing since v2.4?" --commit-range v2.4..HEAD
```

## `chunkhound mcp`

Start the MCP server for integration with MCP-compatible clients

```bash
chunkhound mcp [path] [options]
```

| Argument | Description |
|---|---|
| `path` | Project directory to serve (default: current directory) |

**Options:**

| Flag | Description | Example |
|---|---|---|
| `--no-daemon` | Run in this process without the shared daemon (single-client mode). Implied by --stdio and by --read-only. |  |
| `--read-only` | Open the database read-only. Disables indexing and file watching, and runs without the daemon. DuckDB only. | `--read-only` |
| `--stdio` | Serve over stdio in this process, without the shared daemon. Ignored with --transport http. |  |
| `--show-setup` | Print client setup instructions and exit |  |
| `--transport {stdio,http}` | Transport for MCP clients: stdio (default) or http. HTTP serves over a local port and is needed for remote clients. |  |
| `--host HOST` | Address the HTTP transport listens on (default: 127.0.0.1). A non-loopback address requires --auth-token. |  |
| `--port PORT` | Port the HTTP transport listens on (default: 5173) |  |
| `--auth-token AUTH_TOKEN` | Bearer token that HTTP clients must send. Required for a non-loopback --host and for --cors. Generate one with: python -c "import secrets; print(secrets.token_urlsafe(32))" |  |
| `--cors` | Allow browser clients to call the HTTP transport. Requires --auth-token. |  |

> **Config options:** settings for the database, embedding, indexing, and LLM providers can also be set with flags not listed here. See [Configuration precedence](/docs/configuration/#configuration-precedence).

> **Note:** Binding a non-loopback `--host` without `--auth-token` is refused at startup. `--cors` also requires `--auth-token`, because without a token any website open in the same browser could read from the HTTP transport, even on the default loopback host.

> **Note:** For a project with its own `.chunkhound.json`, pass the project directory as the positional `path`. If you must use `--db`, use the exact `database.path` from that file, because a wrong subpath silently returns 0 results.

**Examples:**

```bash
chunkhound mcp
chunkhound mcp /path/to/project
chunkhound mcp --transport http --port 5173
chunkhound mcp --transport http --host 0.0.0.0 --port 5173 --auth-token "$TOKEN" --cors
```


## `chunkhound map`

Generate agent-facing documentation for a folder using a two-phase pipeline: plan points of interest, then run deep research per point and write topic artifacts plus an index.

```bash
chunkhound map [path] [options]
```

| Argument | Description |
|---|---|
| `path` | Directory to document (default: current directory) |

**Options:**

| Flag | Description | Example |
|---|---|---|
| `--plan` | Only plan: list the points of interest and stop before the research and writing steps | `--plan --out docs/` |
| `--audience AUDIENCE` | Audience the generated topics are written for: technical, balanced, or end-user (default: balanced) | `--audience end-user` |
| `--context CONTEXT` | Markdown or text file to use as the only planning context. When set, it replaces the context ChunkHound builds from the code (file lists and code snippets) |  |
| `--out OUT` | Output directory. Writes an index file and one markdown file per point of interest | `--out docs/` |
| `--combined` | Also write one combined markdown file. Without this flag, the CH_CODE_MAPPER_WRITE_COMBINED environment variable decides |  |
| `-j JOBS` | Number of points of interest researched in parallel (default: from CH_CODE_MAPPER_POI_CONCURRENCY, or a built-in default) |  |
| `--minimal` | Same as --comprehensiveness minimal: 1 point of interest |  |
| `--low` | Same as --comprehensiveness low: 5 points of interest |  |
| `--medium` | Same as --comprehensiveness medium: 10 points of interest (default) |  |
| `--high` | Same as --comprehensiveness high: 15 points of interest |  |
| `--ultra` | Same as --comprehensiveness ultra: 20 points of interest |  |
| `--comprehensiveness {minimal,low,medium,high,ultra}` | How many points of interest to plan and how much code to sample: minimal, low, medium (default), high, or ultra |  |

> **Config options:** settings for the database, embedding, indexing, and LLM providers can also be set with flags not listed here. See [Configuration precedence](/docs/configuration/#configuration-precedence).

> **Note:** `map` needs a database, an embedding provider for reranking, and an LLM provider. Set them in the configuration file, or with the flags on the configuration page.

> **Note:** `path` must be inside the project that was indexed. Paths are resolved relative to the project root used for indexing.

**Examples:**

```bash
chunkhound map /path/to/project --out docs/
chunkhound map /path/to/project --out docs/ --plan
chunkhound map /path/to/project --out docs/ --high -j 4
```


## `chunkhound autodoc`

Transform an existing AutoDoc output folder into a polished Astro documentation site with a final technical-writer cleanup pass.

```bash
chunkhound autodoc [map-in] [options]
```

| Argument | Description |
|---|---|
| `map_in` | Folder with the Code Mapper output (an index file and topic files). If omitted, AutoDoc offers to run `map` first (interactive terminals only) |

**Options:**

| Flag | Description | Example |
|---|---|---|
| `--out-dir OUT_DIR` | Folder where the Astro site is written |  |
| `--force` | Replace the existing generated topic pages in --out-dir. Required for non-interactive runs |  |
| `--assets-only` | Refresh only the layout, styles, and config in --out-dir. Keeps the existing topic pages | `--assets-only --out-dir docs-site/` |
| `--site-title SITE_TITLE` | Replace the generated site title |  |
| `--site-tagline SITE_TAGLINE` | Replace the generated site tagline |  |
| `--cleanup-mode {llm}` | Cleanup pass for the generated docs (only llm is supported) |  |
| `--cleanup-batch-size CLEANUP_BATCH_SIZE` | Number of topic sections to send per LLM cleanup batch. |  |
| `--cleanup-max-tokens CLEANUP_MAX_TOKENS` | Maximum completion tokens per cleanup response. |  |
| `--audience AUDIENCE` | Controls the intended audience for the generated docs (LLM cleanup only). Accepted: 1\|technical, 2\|balanced, 3\|end-user. |  |
| `--index-pattern INDEX_PATTERNS` | Override index filename glob(s). Can be provided multiple times, e.g. --index-pattern '*_autodoc_index.md'. |  |
| `--map-out-dir MAP_OUT_DIR` | When AutoDoc offers to run Code Mapper automatically (because the provided `map-in` directory does not contain an index), write the generated map outputs to this directory. If omitted, AutoDoc will prompt (TTY only). |  |
| `--map-minimal` | Same as --map-comprehensiveness minimal |  |
| `--map-low` | Same as --map-comprehensiveness low |  |
| `--map-medium` | Same as --map-comprehensiveness medium |  |
| `--map-high` | Same as --map-comprehensiveness high |  |
| `--map-ultra` | Same as --map-comprehensiveness ultra |  |
| `--map-comprehensiveness {minimal,low,medium,high,ultra}` | Mapping depth for the maps that AutoDoc runs for you. If omitted, AutoDoc asks (interactive terminals only) |  |
| `--map-audience MAP_AUDIENCE` | When AutoDoc offers to run Code Mapper automatically, controls the intended audience for generated map topics. If omitted, AutoDoc will prompt (TTY only). Accepted: 1\|2\|3 or technical\|balanced\|end-user. |  |
| `--map-context MAP_CONTEXT` | When AutoDoc offers to run Code Mapper automatically, pass a context file through to Code Mapper planning as `chunkhound map --context ...`. If omitted, AutoDoc will prompt (TTY only). |  |

> **Config options:** settings for the database, embedding, indexing, and LLM providers can also be set with flags not listed here. See [Configuration precedence](/docs/configuration/#configuration-precedence).

> **Note:** If the `map-in` folder has no index, AutoDoc offers to run `map` first. This works only in an interactive terminal. In scripts, pass a `map-in` folder that already has an index, or let AutoDoc run `map` with `--map-out-dir`.

> **Note:** `--assets-only` needs a site that was already generated into `--out-dir`.

**Examples:**

```bash
chunkhound autodoc map-output/ --out-dir docs-site/
chunkhound autodoc --assets-only --out-dir docs-site/
chunkhound autodoc --out-dir docs-site/ --map-out-dir map-output/ --map-comprehensiveness high
```


## `chunkhound calibrate`

Calibrate embedding and reranking batch sizes for optimal performance.

```bash
chunkhound calibrate [options]
```

**Options:**

| Flag | Description |
|---|---|
| `--embedding-batch-sizes N [N ...]` | Embedding batch sizes to test |
| `--reranking-batch-sizes N [N ...]` | Reranking batch sizes to test |
| `--test-document-count N` | Number of test documents (default: 500) |
| `--num-test-runs N` | Runs per size (default: 5) |
| `--output-format {text,json}` | Output format |
| `--output-file PATH` | Write results to file |
| `--config PATH` | Path to configuration file |
| `--verbose` | Verbose output |
| `--debug` | Debug output |

**Examples:**

```bash
# Run calibration with defaults
chunkhound calibrate

# Test specific batch sizes
chunkhound calibrate --embedding-batch-sizes 64 128 256 512

# Output as JSON
chunkhound calibrate --output-format json --output-file calibration.json
```
