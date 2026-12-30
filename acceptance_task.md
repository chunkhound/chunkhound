# Task: M4 manual acceptance steps B–D (wiki §11)

Repo: C:\projects\chunkhound, branch feature/rt-indexing-rust-m4-default-switch (M4a committed, PR #865 open). The Rust realtime consumer is now the DEFAULT. Native extension is built (source tree + site-packages). No chunkhound daemon is currently running.

## Objective
Execute sections B (bulk unchanged), C (realtime core), and D (MCP calls) of the post-M4 acceptance plan in https://github.com/chunkhound/chunkhound/wiki/Moving-the-Realtime-Indexing-Consumer-to-Rust §11. Section A (automated gate) is already done — do not redo it.

## Authority / boundaries (hard rules)
- READ-ONLY on repo source: do NOT edit/commit/push any repo files. Your only repo write is the report file `M4_ACCEPTANCE_BCD.md` in repo root.
- Put ALL fixtures, driver scripts, DBs, and logs outside the repo (e.g. %TEMP%\chunkhound-acceptance-bcd). Never index/edit the chunkhound repo itself as the fixture.
- Kill every daemon/server process you spawn when done (check for leaked `_daemon` python processes with your fixture Temp path and kill only those).
- Do not use paid embedding providers: fixture config must disable embeddings (text/regex search is sufficient) unless a step truly requires otherwise — note it if so.
- If a step cannot be run (e.g. code_research needs an LLM key, flush-by-count needs small max_files which is not user-configurable), mark it SKIP with the concrete reason — do not fake a pass.
- Timebox: if a single scenario stalls >3 minutes, record FAIL/TIMEOUT with evidence and move on.

## Setup
- Fixture git repo in Temp: 2–3 Python modules with named functions/classes, one .gitignore'd file, one excluded-by-extension file.
- Record baseline per scenario: chunk count, embedding count (0 if disabled), chunk IDs of unchanged chunks where relevant, wall-clock latency.
- Use DEFAULT config (no realtime_consumer key) so the Rust consumer is exercised. Note: daemon must be started from this repo's venv (`C:\projects\chunkhound\.venv\Scripts\chunkhound.exe`) with cwd = fixture repo.

## B — Bulk indexing unchanged
1. Fresh `chunkhound index` on fixture → search finds every expected symbol.
2. Re-run no changes → no duplicate chunk rows, no embedding regeneration (chunk count/IDs stable).
3. Edit one function in a large file, re-index → only that function's chunks replaced; unchanged chunk IDs preserved.
4. Delete a file → rows gone (orphan cleanup). Rename a file → old path gone, new searchable, no duplicates.
5. Empty file, binary/unknown-type file, oversized file → skipped cleanly, not searchable, no crash.
6. Ignored/excluded-extension file → never indexed.
7. Full-force reindex → identical result set to step 1.

## C — Realtime (the M4 core)
Start daemon with default config. First checkpoint: `daemon_status` shows Rust consumer batch state (idle/collecting/running/releasing), never `uninitialized`. For each step poll daemon_status + search, recording latency:
1. Create new file → searchable within max_wait + run time (~10s + run at defaults).
2. Modify one function → new content/location returned; unchanged chunks keep IDs.
3. Rapid saves (5 in <1s) → indexed once, final content correct.
4. Write during a running batch → lands in next batch, never lost.
5. Flush by count: only if a small-batch config is actually exposed to users; otherwise SKIP with reason (note automated coverage exists in tests/realtime/test_rust_consumer_integration.py).
6. Flush by age: single save under count limit → fires at ~max_wait.
7. Delete file → disappears within one batch window.
8. Delete-then-recreate same path in one burst → final content indexed, no stale delete.
9. Folder create with files → all indexed; folder delete → all rows removed; folder rename → old prefix gone, new searchable, no orphans. Record which producer events actually fired (delete+create vs move) if observable.
10. Ignored file edit → triggers nothing, stays unindexed.
11. Long batch (>30s, large folder if feasible): status shows database_held_by=realtime_batch, not degraded, no false stall; counts sane. If not feasible in timebox, SKIP with reason.
12. Stop daemon mid-batch → clean shutdown, restart → index intact, realtime resumes, re-saving produces no duplicates.
13. Repeat create/modify/delete on whichever producer backend is active; record backend from daemon_status.

## D — MCP calls
Connect a real MCP client over stdio (drive it with a Python script using subprocess + JSON-RPC over stdio; second pass HTTP transport only if straightforward):
1. tools/list → search, daemon_status, code_research present with expected schemas.
2. daemon_status shape: batch state, pending/in-flight, failed paths, last-batch outcome present; removed Python-internal fields absent (event_pressure, embed mutation); producer-owned fields unchanged (backend, filtered_event_count).
3. search before/during/after a realtime edit: during batch must fail fast cleanly or serve — never hang, never look like corruption; record actual behavior + latency to new result.
4. code_research end-to-end incl. just-edited file — SKIP with reason if LLM/embedding provider unavailable in this env.
5. Search while a bulk index runs on the live daemon → same clean fail-fast/recovery.
6. Error paths: daemon_status during initial scan (not crashed), search nonexistent symbol (empty not error), client disconnect/reconnect mid-session.

## Deliverable
Write `M4_ACCEPTANCE_BCD.md` in repo root: environment (OS, commit, backend, embedding mode), then a table per section: scenario / expected / actual / latency / chunk+embedding counts / verdict (PASS/FAIL/SKIP+reason). End with: exit-criteria assessment (bulk blocker check, latency, data integrity, status honesty), every FAIL with evidence (status snippets, log excerpts — keep excerpts short), and processes cleaned up confirmation. Your final chat message must summarize the same verdict counts and any FAILs; the file is the detailed record.
