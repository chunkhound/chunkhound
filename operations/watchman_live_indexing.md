# Watchman Live Indexing

This note documents the Watchman-specific live-indexing model in ChunkHound.
It is written for operators running `chunkhound mcp` or the daemon-backed MCP
flow against a local project checkout.

## Current rollout posture

- `watchman` is the default realtime backend only in installs that already ship
  a packaged native Watchman runtime. Today that means the platform-specific
  Linux `x86_64` and Windows `x86_64` wheels.
- On macOS, ChunkHound stays fallback-only in this rollout: `watchdog` is the
  default, `polling` remains an explicit fallback, and `backend=watchman`
  should be treated as unsupported because no packaged Watchman runtime slot is
  shipped for macOS.
- Released sdists, ordinary source installs, and editable installs do not embed
  the native payloads, so they default to `watchdog` unless operators
  explicitly set `realtime_backend=watchman` and accept the pinned-source
  hydration path.
- Unsupported-host source/sdist installs may still build a local generic wheel
  as an installation byproduct, but that fallback-capable wheel is not a
  supported release artifact.
- That source-hydration path is network-bounded and fails fast on repeated
  download timeout/connection errors instead of waiting indefinitely.
- `watchdog` and `polling` remain available as explicit fallback backends.
- The rollout gate in [Rollout gate](#rollout-gate) is satisfied only for the
  current native Linux and Windows support paths once both hosted validations
  are green.

Override the default explicitly with either config or a CLI flag when you need
to force a fallback backend:

```json
{
  "indexing": {
    "realtime_backend": "watchdog"
  }
}
```

```bash
chunkhound mcp . --realtime-backend polling
```

## Tenancy and on-disk layout

- One ChunkHound daemon owns one private Watchman sidecar.
- ChunkHound clients do not connect to Watchman directly.
- Sidecar state is project-local under `<project>/.chunkhound/watchman/`.

Expected private-sidecar artifacts:

- `runtime/`: materialized packaged Watchman binary/runtime payload
- `sock`: private Watchman Unix socket on Linux; Windows uses a private named
  pipe endpoint instead of a filesystem socket artifact
- `pid`: private Watchman pidfile
- `state`: private Watchman statefile
- `watchman.log`: Watchman sidecar log
- `metadata.json`: ChunkHound-owned sidecar metadata

The regular daemon log remains `<project>/.chunkhound/daemon.log`.

## Startup and failure behavior

### Publish-then-barrier ordering

The daemon follows a **publish-then-barrier** startup sequence:

1. `initialize()` sets up services and spawns the deferred background work
   (DB connect + realtime monitoring start). Returns fast — `tools/list` can
   respond immediately.
2. **Daemon publish**: IPC socket bind, auth token generation, lock file write,
   and registry entry. After this step, proxy clients can discover and connect
   to the daemon even though realtime monitoring is not yet ready.
3. `tools/list` uses a **5-second timeout** when waiting for
   `_initialization_complete` (`asyncio.wait_for(..., timeout=5.0)`). If
   initialization hasn't finished within 5 seconds, `tools/list` still returns
   available tools — it never blocks the client indefinitely.
4. **Startup barrier** (`await_startup_barrier()`): blocks until the Watchman
   sidecar and session are ready, or raises `RuntimeError` on failure.

This means the daemon is **connectable** well before realtime indexing is
ready. Proxy clients see `tools/list` return tools immediately, while the
Watchman sidecar starts in the background.

### Watchman fallback gating

The fallback behavior depends on **how Watchman was selected as the backend**:

| Resolution type | Sidecar failure behavior |
|----------------|------------------------|
| **Explicit** (`realtime_backend=watchman` in config) | **Fail-fast** — raises `RuntimeError`. The daemon still follows publish-then-barrier ordering, but barrier failure triggers shutdown cleanup that removes the published lock/socket before the failed daemon can linger. |
| **Install default** (no explicit backend config; Watchman is the platform default) | **Graceful fallback** to polling. The daemon publishes its lock/socket first, then the barrier falls back. `effective_backend` reports `"polling"`; the daemon stays reachable and operational. |

If the installed `chunkhound-native` lacks methods realtime needs, neither row
applies: Watchman is not started and the barrier passes. The initial scan and
search work, and `daemon_status` is `degraded` with the missing methods in
`scan_progress.realtime.last_error`.

Key behavioural differences:

- **Explicit Watchman**: fail-fast with no fallback. If the sidecar fails to
  start, `await_startup_barrier()` raises `RuntimeError`. The daemon's
  `run()` catches this in its `finally` block and runs
  `_graceful_shutdown()`, which removes the lock file and socket.
- **Install-default Watchman**: graceful degradation. If the sidecar fails
  to start, the adapter falls back to `polling` mode. The
  `_coordinated_initial_scan()` still runs, the daemon stays reachable,
  and `scan_progress.realtime.effective_backend` reflects the degraded
  state as `"polling"`.

### Startup barrier failure handling

When `await_startup_barrier()` raises `RuntimeError`, every error path:

1. Persists the failure via `_set_startup_failure()` and
   `_record_realtime_failure()`
2. Updates the startup tracker with the failed phase
3. Raises `RuntimeError(message)` with a descriptive message

The daemon's `run()` method does NOT catch `RuntimeError` from the barrier —
it lets the exception propagate to the `finally` block, which runs
`_graceful_shutdown()` to remove the lock file and socket. This ensures
that a failed daemon never leaves a stale lock file on disk.

Proxy startup errors include recent daemon-log context; inspect both
`.chunkhound/daemon.log` and `.chunkhound/watchman/watchman.log`.

Common operator expectations:

- **Explicit Watchman, healthy**: daemon comes up, `daemon_status` shows
  Watchman as configured/effective backend, sidecar/session fields move
  to running/connected.
- **Explicit Watchman, failed**: proxy exits with a Watchman startup error,
  the daemon does not stay reachable, no silent backend downgrade.
- **Install-default Watchman, healthy**: same as explicit healthy.
- **Install-default Watchman, sidecar failure**: daemon stays reachable
  with `effective_backend="polling"`; indexing works without Watchman.

## Health checks via `daemon_status`

Use the MCP `daemon_status` tool as the primary health surface for Watchman.
Healthy Watchman-backed live indexing should normally show:

- `status == "ready"`
- `scan_progress.realtime.service_state == "running"`
- `scan_progress.realtime.configured_backend == "watchman"`
- `scan_progress.realtime.effective_backend == "watchman"`
- `scan_progress.realtime.watchman_sidecar_state == "running"`
- `scan_progress.realtime.watchman_connection_state == "connected"`
- `scan_progress.realtime.watchman_subscription_count == 1`

Fields that are useful during diagnosis:

- `startup.state`, `startup.mode`, `startup.current_phase`,
  `startup.last_error`: bounded daemon-side bootstrap summary for the current
  process
- `server_version`: the ChunkHound daemon build version serving this
  `daemon_status` response
- `startup.phases.*`: per-phase wall-clock timestamps plus monotonic
  `duration_seconds` for `initialize`, `db_connect`, `realtime_start`,
  `startup_barrier`, `daemon_publish`, and backend-specific setup such as
  `watchman_sidecar_start`, `watchman_watch_project`,
  `watchman_scope_discovery`, or `watchman_subscription_setup`
- `startup.exposure_ready_at`: in daemon mode, the first point after IPC bind
  and lock-file publication when a proxy client can connect; this remains
  `null` in stdio mode
- `startup.total_duration_seconds`: daemon-side blocking bootstrap budget only;
  it does not include the deferred initial directory scan that starts after
  realtime readiness
- `live_indexing_state` and `live_indexing_hint`: backend-neutral summary of
  whether live indexing is `uninitialized`, `idle`, `busy`, `stalled`, or
  `degraded`
- `pipeline.last_source_event_*`: the most recent source mutation observed
  before filtering/queueing
- `pipeline.last_accepted_event_*`: the most recent mutation accepted into the
  live-indexing pipeline by a real admission, not a coalesced refresh of
  already-pending work
- `pending_mutations`: Rust pending-work composition (`total`,
  `unique_paths`, `counts_by_operation` with `change`/`delete`/`dir_reconcile`,
  `oldest_pending_age_seconds`, `recovery_phase`)
- `pipeline.filtered_event_count`, `pipeline.suppressed_duplicate_count`,
  `pipeline.translation_error_count`: counts for common “connected but not
  converging” failure modes. Downstream processing progress is reported by
  the Rust consumer snapshot (`rust_consumer.last_batch_*`); the former
  Python-side `pipeline.last_processing_*` timestamps and
  `pipeline.processing_error_count` no longer exist
- `pipeline.filtered_event_count` and `pipeline.last_source_event_*`: rising
  counts with no corresponding `pipeline.last_accepted_event_*` progress mean
  watch traffic is being filtered out before queue admission (see the
  interpretation guide below). The former `event_pressure` hot-path sample was
  a Python-consumer internal and no longer exists; the Rust consumer reports
  backlog through the pending/in-flight status fields instead
- `watchman_watch_root` and `watchman_relative_root`: the resolved
  `watch-project` mapping
- `watchman_socket_path`, `watchman_statefile_path`, `watchman_logfile_path`,
  `watchman_metadata_path`: private-sidecar locations; on Windows,
  `watchman_socket_path` reports the named-pipe endpoint string rather than a
  filesystem socket path
- `last_warning` and `last_error`: operator-visible runtime warnings/errors
- `watchman_loss_of_sync`: counters and last observed fresh-instance/recrawl/
  disconnect/translation-failure/subscription-overflow signal
- `resync.needs_resync`, `resync.in_progress`, `resync.last_reason`,
  `resync.last_error`: ChunkHound-side reconciliation state
- These fields summarize observed mutations and pipeline progress only.
  If no filesystem mutations have been observed yet, they do not actively prove
  end-to-end live-indexing health.

Quick interpretation guide:

- `watchman_connection_state == "connected"`: sidecar and session are both up.
- `watchman_connection_state == "sidecar_only"`: sidecar is alive, but the MCP
  session bridge is not healthy.
- `startup.state == "running"`: bootstrap is still underway; inspect
  `startup.current_phase` and `startup.phases.*.duration_seconds`.
- `startup.state == "failed"`: bootstrap did not reach readiness; inspect
  `startup.last_error` and the failed `startup.phases.*` entry.
- `live_indexing_state == "idle"`: monitoring is ready and no backlog is
  pending.
- `live_indexing_state == "busy"`: ChunkHound is actively processing changes or
  advancing accepted backlog work.
- `live_indexing_state == "stalled"`: accepted events exist, but downstream
  processing has not advanced for at least 30 seconds.
- `live_indexing_state == "stalled"` now also degrades the top-level
  `daemon_status.status`; operators should not see a stalled daemon summarized
  as `ready`.
- `pipeline.filtered_event_count` rising while
  `pipeline.last_accepted_event_*` stays flat: noisy paths are dominating watch
  traffic but being filtered before queue admission; adjust your explicit
  include/exclude config or move that subtree outside the watched root if the
  noise is expected. (`pipeline.last_source_event_*` names the most recent
  filtered path.)
- `pipeline.last_accepted_event_*` advancing rapidly for one path with backlog
  not growing: one in-scope file is being rewritten continuously; the Rust
  consumer collapses same-path follow-up work into its batching/quiet-period
  logic instead of growing the queue without bound, and
  `pipeline.suppressed_duplicate_count` counts dropped duplicates.
- `status == "degraded"` or `service_state == "degraded"`: inspect
  `last_error`, `watchman_loss_of_sync`, and the daemon/Watchman log files.
- `query_ready == true` means the daemon has already completed an initial index
  successfully and remains searchable, even if later live-indexing freshness is
  degraded by a stall or reconciliation failure.
- `query_ready == false` still means the daemon has not yet completed a usable
  initial index successfully.

## Loss of sync and resync

ChunkHound treats Watchman loss-of-sync signals as a reconciliation problem, not
as a hidden backend swap.

- Watchman fresh-instance notifications increment
  `watchman_loss_of_sync.fresh_instance_count`.
- Watchman recrawl warnings increment
  `watchman_loss_of_sync.recrawl_count`.
- Unexpected Watchman session exits increment
  `watchman_loss_of_sync.disconnect_count`.
- Translation and scope-mapping failures increment
  `watchman_loss_of_sync.translation_failure_count`.
- Subscription queue-overflow incidents increment
  `watchman_loss_of_sync.subscription_pdu_dropped_count`.
- These events schedule a ChunkHound resync request and surface through
  `watchman_loss_of_sync.*`, `last_warning` or `last_error`, and `resync.*`.

During an incident, confirm that:

- `watchman_loss_of_sync.count` equals the sum of
  `fresh_instance_count`, `recrawl_count`, `disconnect_count`,
  `translation_failure_count`, and `subscription_pdu_dropped_count`
- `resync.last_reason == "realtime_loss_of_sync"` once the request is recorded
- `resync.needs_resync` eventually clears after reconciliation completes
- `watchman_reconnect.state` moves through `running` and, between attempts,
  `retrying`; normal recovery should finish at `restored` rather than a
  terminal reconnect-failed state
- `watchman_reconnect.retry_delay_seconds` is populated only while the adapter
  is waiting to retry the next reconnect attempt

## Reconnect and ownership safety

- A Watchman outage does not trigger a hidden fallback backend. ChunkHound
  keeps the effective backend at `watchman`, leaves top-level status degraded,
  and continues reconnect attempts with one owned reconnect task until recovery
  or daemon shutdown.
- Reconnect backoff is bounded-resource: exponential retry delay capped at
  60 seconds, no parallel reconnect loops, and no tight spin.
- `watchman_reconnect.attempt_count` is per outage/recovery cycle.
- `watchman_reconnect.last_result` reports the most recent completed attempt.
  During a long outage it may stay `failed` while `state == "retrying"` and a
  later attempt is still pending.
- Managed Watchman artifacts without `metadata.json` are treated as ambiguous
  ownership, not stale state. ChunkHound refuses automatic cleanup in that
  case and tells operators to inspect `.chunkhound/watchman/` manually before
  removing anything.

## Rollout gate

The Linux and Windows native Watchman rollout is gated on all of the following:

1. The `watchman-runtime-validation` job in
   `.github/workflows/ci.yml` is green on `ubuntu-latest` and
   `windows-latest`.
   - Each host-native lane builds its own wheel, proves host-native runtime
     resources, and proves installed-wheel live indexing for that host.
   - The downstream aggregate `watchman-rollout-gate` lane downloads both
     wheel artifacts, enforces the full supported wheel matrix, and proves
     the documented sdist/source/editable fallback contract once on a
     single aggregation host. The sdist/source/editable fallback default is
     platform-neutral Python behavior (config-driven selection plus forced
     runtime-hydration fail-fast), so a single aggregate proof is the
     intended contract — per-host duplication of this proof is not
     required, and the per-host runtime-validation lanes above already
     cover host-specific wheel hydration separately.
2. Built wheel artifacts pass
   `uv run python scripts/verify_watchman_runtime_resources.py --require-supported-matrix <wheel...>`.
3. A Watchman-backed daemon smoke run reaches steady state with
   `daemon_status.status == "ready"`,
   `scan_progress.realtime.service_state == "running"`,
   `watchman_sidecar_state == "running"`,
   `watchman_connection_state == "connected"`, and
   `watchman_subscription_count == 1`.
4. A forced fresh-instance, recrawl, or disconnect path proves that
   `watchman_loss_of_sync.count` increments and the resync contract surfaces
   through `resync.last_reason == "realtime_loss_of_sync"`.
5. A released sdist install, ordinary source checkout install, and editable
   install without packaged payloads each prove — on the single aggregate
   `watchman-rollout-gate` host — that `watchdog` remains the default
   fallback backend, while explicit `backend=watchman` still fails fast
   with startup diagnostics instead of silently downgrading. Because the
   selection logic and the forced runtime-hydration fail-fast path are
   platform-neutral, this single-host proof is the intended supported
   rollout contract and is not duplicated on every native host.

Current status:

- Native Watchman rollout is currently scoped to Linux `x86_64` and Windows
  `x86_64`.
- On installed Linux and Windows platform wheels, Watchman remains the default
  realtime backend.
- In released sdists, ordinary source installs, and editable installs,
  `watchdog` remains the default unless operators explicitly opt into
  `watchman`.
- On macOS, no Watchman runtime slot is staged in this rollout; `watchdog` is
  the default and `polling` remains an explicit fallback.
