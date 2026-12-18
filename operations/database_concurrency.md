# Database Concurrency Operations

This note captures the current, experiment-backed stance on database concurrency for ChunkHound. It is informational for operators and maintainers; the production rule remains **single-owner, single-threaded access per database path** enforced via `SerialDatabaseProvider`.

## Summary

- **DuckDB**: Designed for a single owning process per database file. When a second process attempts to connect to the same `.duckdb` file, DuckDB fails fast with a locking error.
- **ChunkHound policy**: ChunkHound deliberately treats each database path as owned by a single process and routes all access through `SerialDatabaseProvider`. This is a project-level simplification for predictability and consistency, not a statement that every backend is unable to handle concurrency.

## Experiments

A standalone script under `operations/experiments/` probes DuckDB with ChunkHound-like chunk + embedding data:

- `operations/experiments/duckdb_concurrency_probe.py`
  - Seeds a DuckDB database file with a `chunks` table using an `embedding FLOAT[dims]` column and similar metadata columns.
  - Runs a **1 writer + N readers** pattern with `multiprocessing` `spawn`.
  - Writer connects and performs updates/inserts successfully.
  - Reader processes fail at connect time with:
    - `_duckdb.IOException: IO Error: Could not set lock on file "...": Conflicting lock is held ...`
  - Result: no successful concurrent reads while the writer holds the file lock.

This experiment is intentionally isolated: it does **not** use ChunkHound providers or services and should not be treated as a production pattern.

## Operational Guidance

### Backend reality (from experiments)

- DuckDB:
  - A second process attempting to connect to a database file already opened by another process fails immediately with a locking error, even in read-only mode.
  - Practically, this means “one OS process at a time per DuckDB file” for the scenarios we tested.

### How ChunkHound uses DuckDB today

- ChunkHound is intentionally conservative and treats every configured database path as owned by a **single process**.
- All database access in the core system flows through `SerialDatabaseProvider` and its single-threaded executor to:
  - Serialize operations inside the owning process.
  - Keep the concurrency model simple and predictable.
- If you need multiple MCP endpoints or CLIs around a single index in a production-like setting:
  - Either route through the same owning process (e.g., via HTTP/RPC).
  - Or give each process its own independent database path rather than sharing one DuckDB file.
