# M4 Manual Acceptance — Sections B–D (wiki §11)

Repo: `C:\projects\chunkhound`, branch `feature/rt-indexing-rust-m4-default-switch`
Commit tested: `b9018063 feat(realtime): make the Rust consumer the default with full status (M4a)`
Date: 2026-12-30

## Environment

| Item | Value |
|---|---|
| OS | Windows (win32), PowerShell/bash |
| Python | 3.14.7 (repo venv `.venv`) |
| ChunkHound version | 7.0.1.dev40+gb6b8a2eed |
| Native extension | built, in use (Rust consumer active by default) |
| Realtime backend (producer) | **watchdog** (`configured_backend` = `effective_backend` = `watchdog` in `daemon_status`) |
| Realtime consumer | **rust** (default; no `realtime_consumer` key set anywhere in fixture config) |
| Embedding mode | **disabled** (`--no-embeddings` on CLI/MCP launch; fixture config `"embedding": null`). No paid providers used. Embedding count = 0 throughout (no embeddings table). |
| Fixture | Git repo at `%LOCALAPPDATA%\Temp\chunkhound-acceptance-bcd\fixture` — `alpha.py` (alpha_one/alpha_two/AlphaService/run_alpha), `beta.py`, `large.py` (10 functions), `ignored_secret.py` (.gitignore'd), `excluded.xyz` (unsupported extension). Chunk counts/IDs read directly from the fixture DuckDB (`chunks`/`files` tables) between phases. |
| Daemon launch | `C:\projects\chunkhound\.venv\Scripts\chunkhound.exe mcp <fixture> --no-embeddings`, cwd = fixture, isolated `CHUNKHOUND_DAEMON_RUNTIME_DIR` under Temp. MCP driven by a Python stdio JSON-RPC client script (in Temp, not repo). |
| Config check | No `realtime_consumer` key in fixture `.chunkhound.json` → Rust consumer exercised by default. |

Note on latencies: the first driver pass measured some realtime latencies as ~0–1 s. Follow-up
investigation showed those specific readings were a harness artifact (searches issued while the
daemon was still `initializing` returned pre-existing DB text that the poll heuristic counted as
"found"). The affected steps (C1, C2, C3, C6, C7) were **re-run in a second session after
`status=ready`, requiring the literal new symbol/marker in the search text**. The corrected
latencies below are all ≈11 s, consistent with `max_wait_seconds=10.0` default
(`chunkhound/services/realtime/rust_consumer.py:96`) + batch run time. Final-state correctness
was verified against the DuckDB snapshot after daemon shutdown in both passes.

---

## B — Bulk indexing unchanged

| Scenario | Expected | Actual | Latency | Chunks / embeddings | Verdict |
|---|---|---|---|---|---|
| B1 Fresh `chunkhound index` | Every expected symbol searchable | All 9 probed symbols found (alpha_one, alpha_two, AlphaService, run_alpha, beta_one, beta_two, large_func_00/05/09); rc=0 | 3.4 s | 35 chunks / 0 emb | **PASS** |
| B2 Re-run, no changes | No duplicates, no regeneration, IDs stable | Chunk rows and IDs byte-identical to B1; rc=0 | 2.4 s | 35 → 35 / 0 | **PASS** |
| B3 Edit one function in `large.py`, re-index | Only edited function's chunks replaced; unchanged chunk IDs preserved | Edited marker searchable, but **all `large.py` chunk IDs changed** (e.g. large_func_00 14→36, large_func_01 17→39, large_func_09 34→57). Other files' IDs preserved (alpha_one 1→1, beta_one 9→9). Whole-file delete+reinsert on change. | 3.2 s | 35 → 36 / 0 | **FAIL** (ID-preservation within edited file; content correct, no data loss) |
| B4 Delete file; rename file | Deleted rows gone; old path gone, new searchable, no duplicates | `deletable.py` gone from DB and search; `renameme.py`→`renamed.py`: old path absent, new path present/searchable, no duplicate (path,symbol,line) rows | 3.3 s | 42 → 39 / 0 | **PASS** |
| B5 Empty / binary / oversized file | Skipped cleanly, not searchable, no crash | rc=0. `empty.py`: empty file row, no chunks. `binary.bin`: no file row. `oversized.py` (~30 MB): attempted parse, timed out after 3 s, recorded `skip_reason='parse_error: parse timed out after 3.0s'`, not searchable, no crash. Caveat: not pre-skipped by the 10 MB size limit — it went through parse-timeout instead. | 6.6 s | 39 / 0 | **PASS** (with caveat) |
| B6 Ignored + excluded-extension files | Never indexed | `secret_ignored_symbol` and `excluded_xyz_symbol` both absent from search and DB; files table lists only alpha/beta/large/renamed | — | 39 / 0 | **PASS** |
| B7 `--force-reindex` | Identical result set to B1/baseline | (path, symbol, start_line) set identical to pre-force snapshot | 3.5 s | 39 → 39 / 0 | **PASS** |

---

## C — Realtime (Rust consumer, default config, watchdog producer)

Checkpoint: first `daemon_status` after connect showed
`scan_progress.realtime.rust_consumer.state = "idle"` with `pending`, `in_flight`,
`failed_paths`, `last_batch_outcome`, `batches_run` fields present. The string
`"uninitialized"` occurs only for the inapplicable startup phases
(`watchman_sidecar_start`, `watchman_scope_discovery`, `polling_setup`) under the watchdog
backend — never for `rust_consumer.state`. **Checkpoint PASS.**

| Scenario | Expected | Actual | Latency | Verdict |
|---|---|---|---|---|
| C1 Create new file | Searchable within max_wait + run (~10 s + run) | `gamma.py`/`gamma2_symbol` found (corrected re-run) | 13.2 s | **PASS** |
| C2 Modify one function | New content returned; unchanged chunks keep IDs | New marker found, old marker gone (corrected re-run). **Within-file ID caveat as B3**: editing `alpha_two` replaced all `alpha.py` chunk IDs (alpha_one 68→110 across the daemon period); unchanged *files* preserved (large_func_00 id 81→81 throughout). | 11.2 s | **FAIL** (IDs within edited file; content/location correct) |
| C3 Rapid saves (5 in <1 s) | Indexed once, final content correct | Only final version (`rapidv4`) searchable; `rapidv0` absent (corrected re-run) | 10.2 s | **PASS** |
| C4 Write during a running batch | Lands in next batch, never lost | Write issued while status showed `collecting`/`running`; seed and during-write files both present in final DB (`batchseed.py`, `during_next.py`) | ~11 s pattern (first-pass timing artifact superseded by corrected runs) | **PASS** |
| C5 Flush by count | Only if small-batch config is user-exposed | `max_files` is an internal constructor parameter of `RustRealtimeConsumer` (default 100), not a user config/CLI field (grep of `chunkhound/core/config` finds only unrelated `import_resolution_max_files`). Automated coverage: `test_real_consumer_flushes_by_count` in `tests/realtime/test_rust_consumer_integration.py`. | — | **SKIP** — not user-configurable |
| C6 Flush by age | Single save under count limit fires at ~max_wait | Status transitions sampled every 1 s: `idle → collecting` (pending held ~10 samples) `→ idle` exactly when symbol became searchable | 11.3 s | **PASS** |
| C7 Delete file | Disappears within one batch window | Symbol returns "No results found." after delete (corrected re-run) | 11.2 s | **PASS** |
| C8 Delete-then-recreate same path in one burst | Final content indexed, no stale delete | `beta_recreated_symbol` found; old `beta_one` absent | 9.2 s | **PASS** |
| C9 Folder create / delete / rename | All indexed; delete removes all; rename: old prefix gone, new searchable, no orphans | Create: both files searchable. Delete: absent (~10.2 s). Rename `pkg2`→`pkg3`: final DB has only `pkg3/pkg_c.py` (3 chunks), no `pkg1`/`pkg2` rows. (First-pass "FAIL" was a harness artifact: MCP search text omits paths; DB is authoritative.) Producer event type for rename (move vs delete+create) was **not observable** — no pkg/move lines in `daemon.log`. | create ~11 s, delete 10.2 s, rename ≤1 poll after window | **PASS** (event-type detail unobservable) |
| C10 Ignored file edit | Triggers nothing, stays unindexed | After 15 s (>1 batch window): still unindexed; `filtered_event_count` continued rising from other activity, rust_consumer `idle`, pending 0 | 15 s wait | **PASS** |
| C11 Long batch >30 s | `database_held_by=realtime_batch`, not degraded, no false stall | 120-file folder batch completed in 2.4 s (too fast to reach 30 s). Observed states during batch: `running`, `releasing`, `idle`; `database_held_by=realtime_batch` **was** observed; no degraded flag. A >30 s batch was not feasible within the timebox with small files. | 2.4 s (batch) | **SKIP** — >30 s batch not achievable in timebox; partial evidence positive |
| C12 Stop daemon mid-batch → restart | Clean shutdown; index intact; realtime resumes; re-save no duplicates | Stopped proxy while `collecting` (pending=1). Restart: `stopmid_symbol` found (initial scan) in 2.1 s; re-save +13 s still found; post-daemon DB shows exactly 1 chunk for `stopmid_symbol`, zero (path,symbol) duplicates anywhere | 2.1 s to found post-restart | **PASS** |
| C13 Repeat create/modify/delete on active backend | All three work; backend recorded | Full cycle on `delta.py` passed. Backend from `daemon_status`: `configured_backend=watchdog`, `effective_backend=watchdog`, `monitoring_mode=watchdog`, `observer_alive=true` | delete leg 11.2 s | **PASS** |

Final DB state after daemon stop (59 chunks, 11 files): ageflush.py, ageflush2.py, alpha.py,
batchseed.py, beta.py, during_batch.py, during_next.py, large.py, pkg3/pkg_c.py, renamed.py,
stopmid.py — all deleted paths (gamma, delta, pkg1, pkg2, bigbatch) absent; no duplicate
(path,symbol) pairs. Data integrity clean.

---

## D — MCP calls (real stdio JSON-RPC client → `chunkhound mcp` proxy → daemon)

| Scenario | Expected | Actual | Latency | Verdict |
|---|---|---|---|---|
| D1 `tools/list` | search, daemon_status, code_research present with expected schemas | `search` (properties incl. type/query/path/page_size/offset/commit_*/vector_source/strategy) and `daemon_status` (empty-object schema) present. **`code_research` absent** — also absent after `ready`. Cause is by-design filtering: `_build_filtered_tool_dicts` (base.py:1491) drops tools with `requires_embeddings` when no embedding manager exists, and this fixture runs `--no-embeddings` (mandated: no paid providers). Direct call nevertheless reaches the handler's error path. Re-test in a provider-configured env to confirm listing. | 0.02 s | **FAIL** (config-bound; expected-when-providers-configured) |
| D2 `daemon_status` shape | Batch state, pending/in-flight, failed paths, last-batch outcome present; `event_pressure` and embed-mutation fields absent; producer fields unchanged | Top-level keys: `status`, `server_version`, `query_ready`, `scan_progress`. `rust_consumer` contains state/pending/pending_changes/pending_deletes/pending_folders/in_flight/failed_paths/last_batch_outcome/last_batch_* present. `event_pressure` absent everywhere. Producer fields present: `configured_backend`, `effective_backend`, `filtered_event_count`. Minor residue: `pending_mutations.retry_counts_by_operation` still contains a zero-valued `"embed": 0` counter (the other operation counters also present); no embed *pending-mutation* field in `counts_by_operation`. | 0.02 s | **PASS** (with residue note) |
| D3 Search before/during/after realtime edit | During batch: fail-fast cleanly or serve; never hang/corrupt | Before: found 0.02 s. During: repeated searches returned in 0.01 s each, no timeout/EOF/error (served from DB snapshot). After batch: new content found. | 0.01–0.02 s per call | **PASS** |
| D4 `code_research` end-to-end | Works incl. just-edited file, or SKIP if no LLM/embedding provider | No LLM/embedding API keys in env (`env_llm_keys=[]`). Direct call returned `{"error": {"type": "ValueError", "message": "Tool code_research requires embedding provider"}}` in 0.01 s. | 0.01 s | **SKIP** — no provider configured (mandated no-paid-providers); not faked |
| D5 Search while bulk index runs on live daemon | Same clean fail-fast/serve behaviour + recovery | Search during bulk attempt: served in 0.02 s, no timeout. The bulk CLI itself exited rc=1 with DuckDB "file is already open / cannot access" (single-writer lock held by daemon — expected). Search after: found, 0.01 s. | 0.02 s | **PASS** (search side; bulk-vs-daemon lock contention is expected Windows/DuckDB behaviour, surfaced cleanly) |
| D6a Search nonexistent symbol | Empty, not error | `No results found.` returned, no error, no hang | 0.02 s | **PASS** |
| D6b `daemon_status` during initial scan (restart) | Not crashed | Returned immediately with `status=initializing`, rust_consumer `idle`, startup phases progressing; reached `ready` | ≤2.1 s sample | **PASS** |
| D6c Client disconnect/reconnect mid-session | Reconnect works | Proxy closed, new proxy connected + handshake, search found `alpha_one` | 0.03 s | **PASS** |
| D7 HTTP transport second pass | Optional if straightforward | Not run: would require a second daemon instance for the same fixture/DB while the stdio daemon owns it; not straightforward under the single-writer lock. | — | **SKIP** — optional per task, blocked by DB single-writer ownership |

---

## Exit-criteria assessment

- **Bulk blocker check**: Sections B1/B2/B4–B7 all PASS. The one bulk FAIL (B3) is chunk-ID
  churn *within the edited file* — content, counts, delete/rename/orphan handling, ignores,
  and force-reindex equivalence are all correct. This is a pre-existing indexer property
  (whole-file reparse), not an M4 regression: the Rust consumer follows the same pipeline.
  **Not a bulk blocker for M4**, but §11's "unchanged chunk IDs preserved" expectation is
  **not met within a changed file** anywhere (bulk B3, realtime C2) — only across untouched
  files. Suggest the wiki expectation be reworded or tracked as separate work.
- **Latency**: Realtime create/modify/delete/rapid-save all land in ~10–13 s at defaults =
  `max_wait_seconds=10` + run, matching spec (~10 s + run). Flush-by-age transitions observed
  directly (`collecting` held ~10 s → `idle`). Search latency during batches: 0.01–0.02 s.
- **Data integrity**: Final DB audited — no duplicates, no orphan paths after folder
  delete/rename, delete+recreate burst ends with final content only, mid-batch stop + restart
  + re-save produces exactly one chunk per symbol. Clean.
- **Status honesty**: `rust_consumer.state` cycles idle/collecting/running/releasing and was
  never `uninitialized`; `database_held_by=realtime_batch` observed during a real batch;
  pending/in-flight/failed_paths/last_batch_outcome all present and sane; `event_pressure`
  gone. No false stall/degraded observed. Two honesty nuances: (1) inapplicable startup
  sub-phases still report `uninitialized` (watchman/polling under watchdog) — cosmetic but
  can confuse a strict §11 checker; (2) residual zero-valued `embed` key in
  `retry_counts_by_operation`.
- **MCP contract**: stdio path fully functional; tools correctly capability-filtered
  (D1 code_research absence is by-design under no-embeddings, base.py:1491, but §11-D1 as
  written expects it listed — it will list once an embedding+LLM provider is configured;
  D4 remains SKIP until then).

### FAIL summary (evidence)

1. **B3 / C2 — unchanged chunk IDs not preserved within an edited file.**
   B3: `large_func_00` id 14→36, `large_func_01` 17→39, `large_func_02` 19→41,
   `large_func_09` 34→57 after editing only `large_func_05` (other files: alpha_one 1→1,
   beta_one 9→9). C2: `alpha_one` 68→110 after editing `alpha_two` only (large_func_00
   81→81 preserved). Content correct in both; no duplicates or loss.
2. **D1 — `code_research` absent from `tools/list`** under the mandated `--no-embeddings`
   fixture config (by-design `requires_embeddings` filter,
   `chunkhound/mcp_server/base.py` `_build_filtered_tool_dicts`). `tools/list` returned
   exactly `['search', 'daemon_status']` both during init and after `ready`.

### SKIP summary

- C5 flush-by-count: `max_files` not user-configurable (internal default 100); automated
  coverage exists (`test_real_consumer_flushes_by_count`).
- C11 long batch >30 s: 120-file batch finished in 2.4 s; >30 s not feasible in timebox
  (partial evidence: running/releasing + `database_held_by=realtime_batch`, not degraded).
- D4 `code_research`: SKIP — no LLM/embedding provider keys in env (no paid providers per task).
- D7 HTTP pass: SKIP — optional per task; single-writer DB ownership blocks a parallel daemon.

## Verdict counts

| Section | PASS | FAIL | SKIP |
|---|---|---|---|
| B (bulk) | 6 | 1 (B3) | 0 |
| C (realtime) | 10 | 1 (C2 IDs) | 2 (C5, C11) |
| D (MCP) | 6 | 1 (D1) | 2 (D4, D7) |
| **Total** | **22** | **3** | **4** |

## Cleanup confirmation

- All MCP proxy processes spawned by the driver/follow-up scripts were terminated; daemons
  shut down on client disconnect (verified `status=ready` restarts worked repeatedly).
- Post-run process check (`Win32_Process` command lines containing the fixture Temp path):
  **no leaked `_daemon`/mcp processes for the fixture** — the only match was the checking
  PowerShell itself. Pre-existing `_daemon` processes serving this session's own
  `C:\projects\chunkhound` workspace (different project-dir) were identified and **left
  untouched**.
- All fixtures, DBs, logs, and driver scripts remain outside the repo under
  `%LOCALAPPDATA%\Temp\chunkhound-acceptance-bcd\`. No repo source files were edited;
  `git status` shows only this report (and the pre-existing untracked `acceptance_task.md`).
