//! Unified Rust indexing pipeline — main orchestration class.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::config::PipelineConfig;
use super::differ::DiffResult;
use super::report::PipelineReport;

use crate::cancellation::{receive, send, PipelineCancellationToken, StopToken};
use crate::db::{
    check_disk_usage_limit, create_backend, database_path_string, DbBackend, DbConfig,
    DuckDbHnswBackend, SINGLE_ROW_INSERT_BATCH_SIZE,
};
use crate::embed::{create_embed_fn, EmbedBatchFn};
use crate::error::{DbError, PipelineError};
use crate::types::{ChunkRecord, DbChunkEntry, DbFileEntry, DbWriterBatch, FileRecord};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// The main PyO3 class — Python calls `.run()` from `asyncio.to_thread`.
#[pyclass]
#[derive(Debug)]
pub(crate) struct IndexingPipeline {
    config: PipelineConfig,
}

/// Helper: call `progress_callback(phase, current, total)` if provided.
fn emit_progress(py: Python<'_>, cb: &Option<Py<PyAny>>, phase: &str, current: u64, total: u64) {
    if let Some(ref cb) = cb {
        let _ = cb.bind(py).call1((phase, current, total));
    }
}

/// Helper: call `progress_callback(phase, current, total)` from a
/// non-parse/embed worker thread, acquiring the GIL for the duration
/// of the call.
fn emit_progress_gil(cb: &Option<Py<PyAny>>, phase: &str, current: u64, total: u64) {
    if let Some(ref cb) = cb {
        Python::with_gil(|py| {
            let _ = cb.bind(py).call1((phase, current, total));
        });
    }
}

/// Like `emit_progress_gil` but passes a 4th `chunks` value (cumulative chunks
/// written so far). Used by the write-data phase so the Python progress bar can
/// display true throughput as chunks/s instead of cumulative batches/min. The
/// Python callback takes `chunks` as an optional trailing arg, so 3-arg callers
/// are unaffected.
fn emit_progress_gil_chunks(
    cb: &Option<Py<PyAny>>,
    phase: &str,
    current: u64,
    total: u64,
    chunks: u64,
) {
    if let Some(ref cb) = cb {
        Python::with_gil(|py| {
            let _ = cb.bind(py).call1((phase, current, total, chunks));
        });
    }
}

/// Resolve the database file this run indexes.
///
/// The configured path is used verbatim: a caller may point at any DuckDB
/// filename (`--db ./foo.duckdb`). Only the empty and `:memory:` sentinels
/// are normalized. File-vs-directory shape and lease identity are enforced
/// separately by `database_coordination::lease`.
pub(crate) fn requested_db_file(db_path: &Path) -> PathBuf {
    if db_path.as_os_str().is_empty() || db_path.as_os_str() == ":memory:" {
        PathBuf::from(":memory:")
    } else {
        db_path.to_path_buf()
    }
}

/// Delete file rows (and their chunks/embeddings) by relative database key.
///
/// Milestone 2's small delete entry point on top of the backend's
/// `delete_paths_and_prefixes` (the Rust name is [`delete_indexed_paths`];
/// Python still imports it as `chunkhound_native.delete_paths`). The opt-in
/// realtime consumer runs batches inside the database handover window, where
/// Python's connection is released; this opens the database under the native
/// lease, deletes the paths, and closes/checkpoints again. Returns the number
/// of `files` rows actually removed.
///
/// `cancellation_token` is honoured before and inside the backend's delete
/// loop: a cancelled delete raises `PipelineCancelledError` instead of
/// reporting a partial delete as done.
#[pyfunction]
#[pyo3(name = "delete_paths", signature = (db_path, paths, directory_prefixes=None, cancellation_token=None))]
pub(crate) fn delete_indexed_paths(
    py: Python<'_>,
    db_path: String,
    paths: Vec<String>,
    directory_prefixes: Option<Vec<String>>,
    cancellation_token: Option<Py<PipelineCancellationToken>>,
) -> PyResult<u64> {
    let prefixes = directory_prefixes.unwrap_or_default();
    if paths.is_empty() && prefixes.is_empty() {
        return Ok(0);
    }
    let stop = cancellation_token
        .as_ref()
        .map(|token| token.borrow(py).stop.clone())
        .unwrap_or_default();
    let requested = requested_db_file(Path::new(&db_path));
    let db_config = DbConfig {
        db_path: requested.to_string_lossy().into_owned(),
        compaction_threshold: None,
        compaction_min_size_bytes: 0,
        // Delete-only: this entry point never inserts a chunk.
        insert_batch_size: SINGLE_ROW_INSERT_BATCH_SIZE,
    };
    let removed = py.allow_threads(move || -> Result<u64, DbError> {
        let mut backend = create_backend(db_config);
        backend.open()?;
        let result = backend.delete_paths_and_prefixes(&paths, &prefixes, &stop);
        let close_result = backend.close();
        match (result, close_result) {
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Ok(removed), Ok(())) => Ok(removed),
        }
    })?;
    Ok(removed)
}

/// Result of the store thread in the 3-stage streaming pipeline.
struct StoreOutcome {
    chunks_written: u64,
    embeddings_written: u64,
    /// Per-file parse AND embed errors, collected from the parse/embed
    /// threads — merged in after all three threads join (see
    /// `pipeline_parse_embed_store`). Named `errors` (not `parse_errors`)
    /// because it carries both kinds, matching `PipelineReport.errors`.
    errors: Vec<String>,
    /// Parse-time skips (binary/unknown/large config), not timeouts.
    skipped_paths: Vec<(String, String)>,
    /// Set when a mid-run disk-usage check tripped: `(current_mb, limit_mb)`.
    disk_limit_exceeded: Option<(f64, f64)>,
    /// Orphaned DB rows actually deleted during scoped cleanup.
    files_removed: u64,
    /// Wall-clock seconds spent applying orphan deletes.
    cleanup_secs: f64,
}

/// Result of one `embed_batch_parallel` call — one streamed batch.
struct EmbedBatchOutcome {
    /// Count of chunks that actually received an embedding vector (excludes
    /// chunks in sub-batches whose callback invocation failed).
    embedded: u64,
    /// One formatted `"{file}: embedding failed for {n} chunk(s): {message}"`
    /// entry per (file, failed sub-batch) — mirrors the parse thread's
    /// `parse_errors` format so both flow into `PipelineReport.errors`
    /// identically on the Python side (see pipeline_bridge.py's
    /// `_split_rust_error`).
    errors: Vec<String>,
}

#[pymethods]
impl IndexingPipeline {
    /// Create a new pipeline from a Python configuration dict.
    #[new]
    fn new(config_dict: &Bound<'_, PyDict>) -> PyResult<Self> {
        let config = PipelineConfig::from_py_dict(config_dict)?;
        Ok(Self { config })
    }

    /// Run the full indexing pipeline synchronously.
    ///
    /// Called from Python via `asyncio.to_thread(pipeline.run, ...)`.
    ///
    /// Pipeline order: parse ∥ embed ∥ store, streamed through bounded
    /// channels (see `pipeline_parse_embed_store`).
    ///
    /// progress_callback receives ``(phase: str, current: int, total: int)``
    /// at phase transitions.  Phases: ``"diff"``, ``"parse"``, ``"embed"``,
    /// ``"write-prepare"``, ``"write-data"``, ``"write-index"``,
    /// ``"write-compact"``, ``"write-done"``, ``"done"``. Only one of
    /// ``"write-index"``/``"write-compact"`` fires per run — compaction
    /// rebuilds indexes as part of its own rewrite, so the two never both
    /// run. ``"write-index"`` arrives as ``(0, 1)`` when the indexes are
    /// about to be rebuilt and as ``(1, 1)`` when the run changed no rows
    /// and they were left in place.
    #[pyo3(signature = (files, parse_batch_callback, embed_batch_callback=None, progress_callback=None, incremental=false, analytics_recorder=None, analytics_handle=0, cancellation_token=None))]
    // Existing Python API plus an optional cancellation token.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        py: Python<'_>,
        // (absolute_path, relative_key) pairs. relative_key is computed once
        // by Python's get_relative_path_safe() — the single symlink-aware
        // source of truth (git-worktree support: a symlink's logical path is
        // preserved even when its target resolves outside project_root) —
        // instead of being re-derived here via a naive strip_prefix, which
        // previously diverged from Python's DB-write path for symlinked
        // files and could misclassify their DB rows as removed.
        files: Vec<(String, String)>,
        parse_batch_callback: Py<PyAny>,
        embed_batch_callback: Option<Py<PyAny>>,
        progress_callback: Option<Py<PyAny>>,
        incremental: bool,
        analytics_recorder: Option<Py<crate::analytics::AnalyticsRecorder>>,
        analytics_handle: u64,
        cancellation_token: Option<Py<PipelineCancellationToken>>,
    ) -> PyResult<PipelineReport> {
        let stop = cancellation_token
            .as_ref()
            .map(|token| token.borrow(py).stop.clone())
            .unwrap_or_default();
        stop.begin()?;
        if stop.is_cancelled() {
            stop.finish(true);
            return Err(crate::cancellation::PipelineCancelledError::new_err(
                "indexing cancelled",
            ));
        }
        let requested_db_file = requested_db_file(&self.config.db_path);
        let run_lease = match py.allow_threads(move || {
            crate::database_coordination::lease::acquire_shared(&requested_db_file)
        }) {
            Ok(lease) => lease,
            Err(error) => {
                stop.finish(true);
                return Err(error.into());
            }
        };
        let cleanup_ok = AtomicBool::new(true);
        let db_file = run_lease.target().to_path_buf();
        let result = (|| -> PyResult<PipelineReport> {
            stop.check()?;
            // Validate before even the empty-run shortcut; diff and writer must
            // use exactly the canonical target covered by run_lease.
            let db_path = database_path_string(&db_file)?;
            let started = Instant::now();
            // Extracted once here, while the GIL is still held (this whole
            // method releases it via py.allow_threads() below) -- the resulting
            // Arc is Send+Sync and needs no further GIL access to record calls
            // from the embed rayon threads.
            let analytics: Option<(Arc<crate::analytics::Inner>, u64)> = analytics_recorder
                .as_ref()
                .and_then(|r| r.borrow(py).inner_arc())
                .map(|inner| (inner, analytics_handle));

            if files.is_empty() {
                // Only short-circuit when there's no DB yet to clean up (first-ever
                // run on an empty directory). Otherwise an empty file list must
                // still flow through the incremental diff + streaming pipeline
                // below — files removed from disk since the last run (down to
                // zero) need their orphaned DB rows deleted. The store thread
                // applies `delete_paths` once at start, before the insert loop.
                let probe = db_file.clone();
                let no_db_yet =
                    py.allow_threads(move || probe == Path::new(":memory:") || !probe.exists());
                if no_db_yet {
                    stop.check()?;
                    return Ok(PipelineReport::empty());
                }
            }

            let mut file_count = files.len() as u64;
            let mut batch_paths: Vec<PathBuf> =
                files.iter().map(|(p, _)| PathBuf::from(p)).collect();
            // Applies to every file for the whole run, independent of the diff's
            // own verdict — built once here rather than routed through
            // `DiffResult`, since `build_db_batch` needs it for files the diff
            // never touches too (e.g. the "no DB yet" early-return path above
            // doesn't apply, but a fresh DB with no prior rows still needs every
            // file's relative key to write its first row).
            let rel_keys: std::collections::HashMap<PathBuf, String> = files
                .into_iter()
                .map(|(p, rel)| (PathBuf::from(p), rel))
                .collect();

            // ── Incremental diff (Phase 3) ─────────────────────────
            let delete_paths: Vec<String>;
            // Content hash for every scanned file the diff already had a DB row
            // for (see `differ::compute_diff_cancellable`) — freshly computed
            // for files that must be reprocessed, or the DB's existing hash
            // carried forward unchanged otherwise. Covers files that never
            // reach `batch_paths` too (mtime-unchanged, or hash-confirmed
            // unchanged despite a differing mtime) so a force-reindex caller
            // — which reprocesses every file regardless — still writes back
            // the correct hash for one it didn't need to change, instead of
            // nulling it out.
            let new_hashes: std::collections::HashMap<PathBuf, String>;
            let existing_ids: std::collections::HashMap<PathBuf, i64>;
            // (size_bytes, mtime) per scanned file — produced once by the diff
            // phase and reused by parse_one_batch to avoid a third stat pass.
            let disk_stats: std::collections::HashMap<PathBuf, (u64, f64)>;
            let mut files_skipped_by_hash = 0u64;
            if incremental {
                let diff = self.compute_diff_blocking(
                    py,
                    &progress_callback,
                    &batch_paths,
                    &rel_keys,
                    db_path.clone(),
                    &stop,
                    &cleanup_ok,
                )?;
                stop.check()?;
                // Only process changed files
                batch_paths = diff.changed;
                // Respect do_cleanup flag: skip orphan deletion when cleanup is disabled.
                delete_paths = if self.config.do_cleanup {
                    diff.removed
                } else {
                    Vec::new()
                };
                new_hashes = diff.new_hashes;
                existing_ids = diff.existing_ids;
                disk_stats = diff.disk_stats;
                files_skipped_by_hash = diff.skipped_by_hash;
                // Update file_count to reflect what will actually be processed
                file_count = batch_paths.len() as u64;
            } else {
                // force_reindex re-indexes every scanned file. Still run the diff
                // so new_hashes/existing_ids/disk_stats are populated — otherwise
                // parse writes content_hash as NULL (empty map → unwrap_or_default).
                // do_cleanup only gates orphan deletion, not the hash maps.
                let diff = self.compute_diff_blocking(
                    py,
                    &progress_callback,
                    &batch_paths,
                    &rel_keys,
                    db_path.clone(),
                    &stop,
                    &cleanup_ok,
                )?;
                stop.check()?;
                delete_paths = if self.config.do_cleanup {
                    diff.removed
                } else {
                    Vec::new()
                };
                new_hashes = diff.new_hashes;
                existing_ids = diff.existing_ids;
                disk_stats = diff.disk_stats;
            }

            let db_config = DbConfig {
                db_path,
                compaction_threshold: self.config.compaction_threshold,
                compaction_min_size_bytes: self.config.compaction_min_size_mb * 1024 * 1024,
                insert_batch_size: self.config.db_batch_size.max(1),
            };

            // ── Parse ∥ Embed ∥ Store: 3-stage streaming pipeline ──
            let provider = self.config.embedding_provider.clone();
            let model = self.config.embedding_model.clone();
            let total_files = batch_paths.len() as u64;

            stop.check()?;
            emit_progress(py, &progress_callback, "parse", 0, total_files);
            stop.check()?;

            // Built once per run (invariant across every batch) and handed to
            // every parse_batch_callback() call — see ParseCallConfig's doc
            // comment for why this is a single typed object rather than a
            // growing list of positional arguments.
            let parse_config: Py<super::parse_call_config::ParseCallConfig> = Py::new(
                py,
                super::parse_call_config::ParseCallConfig {
                    detect_embedded_sql: self.config.detect_embedded_sql,
                    per_file_timeout_secs: self.config.per_file_timeout_secs,
                    per_file_timeout_min_size_kb: self.config.per_file_timeout_min_size_kb,
                    config_file_size_threshold_kb: self.config.config_file_size_threshold_kb,
                    parse_thread_pool_size: self.config.parse_thread_pool_size,
                },
            )?;

            // Clone Python references before releasing the GIL — Py<T>::clone()
            // panics without the GIL held, and this whole call runs inside
            // py.allow_threads() below.
            let parse_cb = parse_batch_callback.clone_ref(py);
            stop.check()?;
            let callback = embed_batch_callback.as_ref().map(|cb| cb.clone_ref(py));
            let mut embed_cfg = self.config.embed_config();
            embed_cfg.analytics = analytics.clone();
            let progress_cb = progress_callback.as_ref().map(|cb| cb.clone_ref(py));
            let store_progress_cb = progress_callback.as_ref().map(|cb| cb.clone_ref(py));
            let t_run = Instant::now();
            let outcome = py.allow_threads(|| {
                stop.check()?;
                let embed_fn = if self.config.skip_embeddings {
                    None
                } else {
                    Some(Arc::from(
                        create_embed_fn(&embed_cfg, callback)
                            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
                    ))
                };
                self.pipeline_parse_embed_store(
                    &batch_paths,
                    parse_cb,
                    parse_config,
                    embed_fn,
                    &provider,
                    &model,
                    progress_cb,
                    store_progress_cb,
                    delete_paths,
                    db_config,
                    new_hashes,
                    existing_ids,
                    disk_stats,
                    rel_keys,
                    &stop,
                    &cleanup_ok,
                )
                .map_err(PyErr::from)
            })?;
            stop.check()?;
            log::info!(
                "pipeline parse+embed+store: {:.2}s",
                t_run.elapsed().as_secs_f64()
            );

            let total_secs = started.elapsed().as_secs_f64();
            emit_progress(py, &progress_callback, "done", file_count, file_count);
            stop.check()?;
            log::info!(
                "pipeline total: {total_secs:.2}s (files={file_count}, chunks={}, embeds={})",
                outcome.chunks_written,
                outcome.embeddings_written
            );

            Ok(PipelineReport {
                files_processed: file_count,
                files_skipped: files_skipped_by_hash,
                chunks_written: outcome.chunks_written,
                embeddings_generated: outcome.embeddings_written,
                elapsed_secs: total_secs,
                files_removed: outcome.files_removed,
                cleanup_secs: outcome.cleanup_secs,
                errors: outcome.errors,
                skipped_paths: outcome.skipped_paths,
                peak_rss_mb: None,
                disk_limit: outcome.disk_limit_exceeded,
            })
        })();
        // Also release on early/error returns, after all worker joins.
        py.allow_threads(move || drop(run_lease));
        stop.finish(cleanup_ok.load(Ordering::Acquire));
        result
    }
}

// ── Internal helpers ────────────────────────────────────────────

impl IndexingPipeline {
    /// Read the DB state and compute which files changed.
    ///
    /// DuckDB snapshot, `stat`, and xxh3 hashing run under `py.allow_threads`
    /// so the GIL is not held across that IO/CPU. Progress ticks re-acquire
    /// it via `emit_progress_gil`, same as parse/embed/store workers.
    // Diff also borrows run control and cleanup state.
    #[allow(clippy::too_many_arguments)]
    fn compute_diff_blocking(
        &self,
        py: Python<'_>,
        progress_callback: &Option<Py<PyAny>>,
        files: &[PathBuf],
        rel_keys: &std::collections::HashMap<PathBuf, String>,
        db_path: String,
        stop: &StopToken,
        cleanup_ok: &AtomicBool,
    ) -> PyResult<DiffResult> {
        stop.check()?;
        let total_files = files.len() as u64;
        emit_progress(py, progress_callback, "diff", 0, total_files);
        stop.check()?;

        if db_path == ":memory:" {
            emit_progress(py, progress_callback, "diff", total_files, total_files);
            stop.check()?;
            return Ok(DiffResult {
                changed: files.to_vec(),
                removed: Vec::new(),
                ..Default::default()
            });
        }

        // Deliberately NOT short-circuited on `!db_file.exists()` here: a
        // crashed compaction swap (compaction.rs's 3-phase protocol) renames
        // the live file aside to `.old` for its entire pre-swap/phase1/phase2
        // window, so a missing `db_file` does not necessarily mean "no DB
        // yet" — it can also mean "the real DB is one `recover_swap_intent()`
        // call away, at `.old`". An early return here would run before
        // `read_file_states()` ever gets a chance to recover it, silently
        // downgrading recovery into "reprocess every file from scratch"
        // instead of a correct incremental diff. `read_file_states()` runs
        // that recovery first and only then falls back to `Ok(Vec::new())`
        // if the DB is genuinely absent, so it's always safe to call
        // unconditionally here — the fresh-project case just costs one cheap
        // `.swap_intent` existence check more than before.
        let progress_cb = progress_callback.as_ref().map(|cb| cb.clone_ref(py));
        let files_owned: Vec<PathBuf> = files.to_vec();
        let rel_keys_owned = rel_keys.clone();
        let compaction_threshold = self.config.compaction_threshold;
        let compaction_min_size_bytes = self.config.compaction_min_size_mb * 1024 * 1024;
        let insert_batch_size = self.config.db_batch_size.max(1);
        let mtime_epsilon = self.config.mtime_epsilon_seconds;
        let cleanup_scope = self.config.cleanup_scope.clone();

        let result = py.allow_threads(|| -> Result<DiffResult, DbError> {
            let db_config = DbConfig {
                db_path,
                compaction_threshold,
                compaction_min_size_bytes,
                insert_batch_size,
            };
            let backend: Box<dyn DbBackend> = create_backend(db_config);
            stop.check()?;
            let db_entries: Vec<DbFileEntry> = match backend.read_file_states() {
                Ok(entries) => entries,
                Err(error) => {
                    // The read owns its own connection. Any failed read/close is
                    // conservatively unavailable; do not infer safety from this unopened
                    // backend's close(), or from a stringified exception.
                    cleanup_ok.store(false, Ordering::Release);
                    return Err(error);
                }
            };
            stop.check()?;

            // Read mtime AND size in a single pass so that
            // compute_diff_cancellable (which needs mtime for change
            // detection) and parse_one_batch (which needs mtime + size for
            // ParsedFile) can both reuse these values instead of
            // calling stat() again — collapsing two stat passes into one.
            //
            // `db_entries`' mtime already reverses the write-side local-timezone
            // cast (see `FILE_STATE_SELECT` in duckdb_backend/read.rs), so it's
            // directly comparable to these on-disk values with no further
            // normalization needed.
            let mut precomputed_stats = std::collections::HashMap::new();
            for p in &files_owned {
                stop.check()?;
                if let Ok(meta) = std::fs::metadata(p) {
                    let mtime = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_secs_f64())
                        .unwrap_or(0.0);
                    precomputed_stats.insert(p.clone(), (meta.len(), mtime));
                }
            }
            super::differ::compute_diff_cancellable(
                &db_entries,
                &files_owned,
                &rel_keys_owned,
                mtime_epsilon,
                Some(&precomputed_stats),
                Some(&mut |current, total| {
                    emit_progress_gil(&progress_cb, "diff", current as u64, total as u64);
                }),
                stop,
                cleanup_scope.as_deref(),
            )
        })?;

        // Unconditional final tick: small diffs (< DIFF_TICK_INTERVAL files)
        // may never hit the in-loop modulo, so the bar wouldn't otherwise
        // reach 100%.
        emit_progress(py, progress_callback, "diff", total_files, total_files);
        stop.check()?;

        Ok(result)
    }

    // ── Pipeline-parallel parse+embed+store (Phase 8/9) ───────────

    /// Run the full 3-stage streaming pipeline: parse ∥ embed ∥ store.
    ///
    /// Three persistent OS threads, connected by two *bounded* channels
    /// (capacity 2 each): a parse thread batches files and parses them via
    /// the batch callback; a dedicated embed thread receives parsed
    /// batches, embeds them (via its own long-lived rayon pool, built once
    /// for the whole run), converts each embedded batch into a
    /// `DbWriterBatch`, and forwards it to a dedicated store thread —  so
    /// while the store thread writes batch N to DuckDB (and, after the
    /// final batch, rebuilds HNSW indexes or compacts), the embed thread is
    /// already embedding batch N+1, and the parse thread is already
    /// parsing batch N+2. Both bounds provide backpressure: parsed batches
    /// hold source text, and embedded batches additionally hold float
    /// vectors — both are memory-heavy.
    ///
    /// The store thread owns the single DB connection for the whole run,
    /// using the same native HNSW "bulk mode" bracket
    /// (`drop_all_hnsw_indexes()` → N incremental writes →
    /// `ensure_all_hnsw_indexes()`), so no new DB-layer mechanism is required.
    /// A run with nothing to write, delete or compact skips the bracket and
    /// leaves the indexes in place.
    ///
    /// **Caller must release the GIL** before entering this method.
    /// Each thread re-acquires the GIL independently via ``Python::with_gil()``.
    // Each parameter is moved or borrowed into a different one of the three
    // spawned threads (parse/embed/store) with its own ownership needs
    // (owned `Py<PyAny>` callbacks moved into one specific thread each,
    // borrowed `&str`, owned collections consumed once) -- already collapsed
    // where possible (`parse_config` bundles five scalars into one typed
    // object, see `ParseCallConfig`'s doc comment). Grouping the rest into a
    // struct would just move the same fields behind one more layer without
    // reducing what each thread actually needs to take ownership of.
    #[allow(clippy::too_many_arguments)]
    fn pipeline_parse_embed_store(
        &self,
        files: &[PathBuf],
        parse_cb: Py<PyAny>,
        parse_config: Py<super::parse_call_config::ParseCallConfig>,
        embed_fn: Option<Arc<dyn EmbedBatchFn>>,
        provider: &str,
        model: &str,
        progress_cb: Option<Py<PyAny>>,
        store_progress_cb: Option<Py<PyAny>>,
        delete_paths: Vec<String>,
        db_config: DbConfig,
        new_hashes: std::collections::HashMap<PathBuf, String>,
        existing_ids: std::collections::HashMap<PathBuf, i64>,
        disk_stats: std::collections::HashMap<PathBuf, (u64, f64)>,
        rel_keys: std::collections::HashMap<PathBuf, String>,
        stop: &StopToken,
        cleanup_ok: &AtomicBool,
    ) -> Result<StoreOutcome, DbError> {
        std::thread::scope(|scope| {
            use std::sync::mpsc;
            use std::sync::{Arc, Mutex};

            let batch_size = self.config.parse_batch_size.max(1);
            let embed_thread_pool_size = self.config.embed_thread_pool_size;
            let embed_batch_size = self.config.embed_batch_size.max(1);
            let skip_embeddings = self.config.skip_embeddings;
            let disk_usage_limit_mb = self.config.disk_usage_limit_mb;
            let provider = provider.to_string();
            let model = model.to_string();

            // Realtime chunk-diff mode: read the existing chunks for the
            // files that already have a DB row before any thread starts, so
            // the embed thread can match parsed chunks against them and skip
            // re-embedding the ones that did not change. A failed read is
            // treated as a database availability failure, like a failed
            // `read_file_states` in the diff phase.
            //
            // Connection ordering (Windows rejects a second DuckDB
            // connection to an already-open file): this read must stay
            // before the threads start. `read_file_chunks` never opens the
            // backend's own connection — it opens and closes a short-lived
            // raw connection — and the backend created here is dropped at
            // the end of this block, so by the time the store thread spawns
            // and opens the writer connection, no other connection holds
            // the database file. The diff phase's `read_file_states`
            // connections are likewise closed by now.
            //
            // Snapshot race (Rust-specific): Python has no equivalent
            // window — it reads existing chunks and plans inside its
            // single DB-thread store transaction
            // (`_executor_store_file_result` + `_plan_chunk_changes`), so
            // its baseline is always current at store time. Here the
            // snapshot is taken once, before the threads start, so a
            // concurrent writer during parse/embed could make it stale
            // (duplicate inserts). Guard: the store thread re-reads each
            // chunk-diff file's current chunk ids through its own open
            // connection immediately before writing the batch
            // (`verify_chunk_diff_baseline`) and aborts the run on any
            // mismatch instead of writing against a stale plan. The
            // single-writer invariant this relies on: within a run the
            // store thread is the only writer, and an external writer
            // cannot open the same DuckDB file while it holds the
            // connection (rejected on Windows; shared-lease coordination
            // is the in-process backstop elsewhere).
            let chunk_diff_baseline: Option<std::collections::HashMap<String, Vec<DbChunkEntry>>> =
                if self.config.chunk_diff {
                    let mut ids: Vec<i64> = Vec::new();
                    let mut id_to_rel: std::collections::HashMap<i64, String> =
                        std::collections::HashMap::new();
                    for path in files {
                        if let (Some(id), Some(rel)) = (existing_ids.get(path), rel_keys.get(path))
                        {
                            if id_to_rel.insert(*id, rel.clone()).is_none() {
                                ids.push(*id);
                            }
                        }
                    }
                    let mut by_rel: std::collections::HashMap<String, Vec<DbChunkEntry>> =
                        std::collections::HashMap::new();
                    if !ids.is_empty() {
                        let backend = create_backend(db_config.clone());
                        let entries = match backend.read_file_chunks(&ids) {
                            Ok(entries) => entries,
                            Err(error) => {
                                cleanup_ok.store(false, Ordering::Release);
                                return Err(error);
                            }
                        };
                        for entry in entries {
                            if let Some(rel) = id_to_rel.get(&entry.file_id) {
                                by_rel.entry(rel.clone()).or_default().push(entry);
                            }
                        }
                    }
                    Some(by_rel)
                } else {
                    None
                };

            // Store-time baseline guard data: the snapshot's chunk ids per
            // file (an entry for every file that had a DB row at snapshot
            // time, empty when the row had no chunks). The store thread
            // compares these against the live chunk ids before writing.
            let chunk_diff_baseline_ids: Option<std::collections::HashMap<String, Vec<i64>>> =
                chunk_diff_baseline.as_ref().map(|baseline| {
                    let mut map: std::collections::HashMap<String, Vec<i64>> =
                        std::collections::HashMap::new();
                    for path in files {
                        if let (Some(_id), Some(rel)) = (existing_ids.get(path), rel_keys.get(path))
                        {
                            let ids = baseline
                                .get(rel)
                                .map(|entries| entries.iter().map(|e| e.id).collect())
                                .unwrap_or_default();
                            map.insert(rel.clone(), ids);
                        }
                    }
                    map
                });

            // Separate clones of the progress callback for the parse and embed
            // threads — the original `progress_cb` is kept in this function's
            // own scope to emit the final landing progress after both threads
            // join.
            let progress_cb_parse = progress_cb
                .as_ref()
                .map(|cb| Python::with_gil(|py| cb.clone_ref(py)));
            let progress_cb_embed = progress_cb
                .as_ref()
                .map(|cb| Python::with_gil(|py| cb.clone_ref(py)));

            // Build file batches (indices into `files` slice).
            let batches: Vec<(usize, Vec<PathBuf>)> = files
                .chunks(batch_size)
                .enumerate()
                .map(|(i, chunk)| (i, chunk.to_vec()))
                .collect();
            let batch_count = batches.len();
            let total_files = files.len() as u64;

            // Bounded backpressure keeps any one stage from running arbitrarily
            // far ahead of the next — parsed batches hold source text, embedded
            // batches additionally hold float vectors, and both are memory-heavy.
            // The embed->store hop is deeper (8): instrumentation showed embed and
            // store were mutually starving (~600-800s each) through a 2-slot buffer,
            // so a deeper buffer lets embed run ahead during store's write bursts
            // and absorbs embed's large per-batch time variance (2s-28s).
            let (parse_tx, parse_rx) =
                mpsc::sync_channel::<(usize, Vec<super::types::ParsedFile>)>(2);
            let (store_tx, store_rx) = mpsc::sync_channel::<DbWriterBatch>(8);
            let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
            // Per-file parse errors (e.g. one file's parse callback raised) —
            // these don't abort the run, unlike `error` above, which is for
            // whole-batch-callback failures.
            let parse_errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let parse_skips: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
            // Per-file embed errors (e.g. an embed API call for one sub-batch
            // failed) — same non-fatal treatment as `parse_errors`: those chunks
            // are written without an embedding rather than aborting the run.
            let embed_errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

            // ── Parse thread ──────────────────────────────────────
            let parse_handle = {
                let error = Arc::clone(&error);
                let parse_errors = Arc::clone(&parse_errors);
                let parse_skips = Arc::clone(&parse_skips);
                scope.spawn(move || {
                    let mut parsed_files_count: u64 = 0;
                    for (batch_idx, batch) in batches {
                        if stop.is_cancelled() {
                            break;
                        }
                        if error.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                            break;
                        }

                        let t_batch = Instant::now();
                        let paths: Vec<String> = batch
                            .iter()
                            .map(|p| p.to_string_lossy().into_owned())
                            .collect();

                        let parsed = match Python::with_gil(|gil_py| {
                            Self::parse_one_batch(
                                gil_py,
                                &parse_cb,
                                &parse_config,
                                &paths,
                                &batch,
                                &new_hashes,
                                &disk_stats,
                                &rel_keys,
                            )
                        }) {
                            Ok(parsed) => parsed,
                            Err(e) => {
                                let mut err = error.lock().unwrap_or_else(|e| e.into_inner());
                                if err.is_none() {
                                    *err = Some(e);
                                }
                                break;
                            }
                        };
                        if stop.is_cancelled() {
                            break;
                        }

                        {
                            let mut errs = parse_errors.lock().unwrap_or_else(|e| e.into_inner());
                            let mut skips = parse_skips.lock().unwrap_or_else(|e| e.into_inner());
                            for pf in &parsed {
                                if let Some(e) = &pf.error {
                                    errs.push(format!("{}: {}", pf.path.display(), e));
                                } else if let Some(reason) = &pf.skip_reason {
                                    let skip_path = if pf.rel_path.is_empty() {
                                        pf.path.display().to_string()
                                    } else {
                                        pf.rel_path.clone()
                                    };
                                    skips.push((skip_path, reason.clone()));
                                }
                            }
                        }

                        log::debug!(
                            "[parse] batch {batch_idx} done in {:.3}s",
                            t_batch.elapsed().as_secs_f64()
                        );

                        // Report real parse throughput as soon as this batch is
                        // parsed — not gated on the embed thread consuming it —
                        // so the "parse" progress bar reflects actual parse
                        // completion instead of tracking embed's consumption
                        // rate (see the removed piggyback emit in the embed
                        // thread's loop below).
                        parsed_files_count += batch.len() as u64;
                        emit_progress_gil(
                            &progress_cb_parse,
                            "parse",
                            parsed_files_count,
                            total_files,
                        );

                        if !send(&parse_tx, (batch_idx, parsed), stop) {
                            // Receiver dropped (main thread error) — stop.
                            break;
                        }
                    }
                    parsed_files_count
                })
            };

            // ── Store thread ───────────────────────────────────────
            // Owns the single DB connection for the whole run. Uses the native
            // HNSW bulk-mode bracket: drop all HNSW indexes once, write each
            // streamed batch incrementally (prepare_write's own HNSW-drop step
            // is a no-op
            // while bulk mode is on), then either compact (which rebuilds
            // indexes as part of its own rewrite) or rebuild indexes directly
            // once at the very end — never both, see the comment below.
            // An empty diff must leave existing indexes in place unless
            // compaction is due. open() still restores any index a crash lost.
            let store_handle: std::thread::ScopedJoinHandle<'_, Result<StoreOutcome, DbError>> = {
                scope.spawn(move || {
                    // Captured before `db_config` is moved into the backend —
                    // used only to stat the DB and WAL files for per-batch size
                    // tracing below.
                    let db_path = db_config.db_path.clone();
                    Self::store_batches(
                        create_backend(db_config),
                        db_path,
                        batch_count,
                        delete_paths,
                        store_rx,
                        disk_usage_limit_mb,
                        |phase, current, total, chunks| match chunks {
                            Some(chunks) => emit_progress_gil_chunks(
                                &store_progress_cb,
                                phase,
                                current,
                                total,
                                chunks,
                            ),
                            None => emit_progress_gil(&store_progress_cb, phase, current, total),
                        },
                        stop,
                        cleanup_ok,
                        chunk_diff_baseline_ids.as_ref(),
                    )
                })
            };

            // ── Embed thread ───────────────────────────────────────
            // Owns one rayon pool for the life of the run (built once, not
            // rebuilt per batch), so worker OS threads — and the Python-side
            // per-thread embedding-provider/HTTP-client cache keyed on them
            // (see chunkhound/pipeline_bridge.py's `threading.local()` usage)
            // — are reused across every streamed batch instead of being torn
            // down and rebuilt on each one.
            let embed_handle: std::thread::ScopedJoinHandle<'_, Result<u64, String>> = {
                let error = Arc::clone(&error);
                let embed_errors = Arc::clone(&embed_errors);
                scope.spawn(move || {
                    let pool = Self::build_embed_pool(embed_thread_pool_size)?;
                    let mut received_files: u64 = 0;
                    let mut seen_chunks: u64 = 0;
                    let mut embedded_chunks: u64 = 0;

                    // Anchor the embed-rate clock before any batch is processed
                    // — the Python side starts its speed-tracking timer on the
                    // first "embed" call it receives, so an early (0, 0) call
                    // here (mirroring the "parse" phase's own early call in
                    // `run()`) ensures that timer starts before batch 0's
                    // embedding work, not after it. Without this, the first
                    // real per-batch call already carries batch 0's full chunk
                    // count with ~0 elapsed time behind it, producing a
                    // nonsensical "chunks/s" figure.
                    if !skip_embeddings {
                        emit_progress_gil(&progress_cb_embed, "embed", 0, 0);
                    }

                    // Pipeline diagnostic: cumulative time the embed thread spends
                    // BLOCKED on its channels — recv (upstream parse empty) and send
                    // (downstream store full). Together with the store thread's
                    // recv-wait this reveals which stage actually gates the pipeline.
                    let mut embed_wait_parse = 0f64;
                    let mut embed_wait_store = 0f64;
                    loop {
                        let t_recv = Instant::now();
                        let recv = receive(&parse_rx, stop);
                        embed_wait_parse += t_recv.elapsed().as_secs_f64();
                        let Some((batch_idx, mut parsed_files)) = recv else {
                            break;
                        };
                        if error.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                            break;
                        }

                        // Chunk-diff mode: keep unchanged chunks (and their
                        // embeddings) in place, embed only the added chunks.
                        if let Some(ref baseline) = chunk_diff_baseline {
                            Self::apply_chunk_diff(&mut parsed_files, baseline);
                        }

                        let t_batch = Instant::now();
                        received_files += parsed_files.len() as u64;

                        if !skip_embeddings && !parsed_files.is_empty() {
                            // Embed this batch's chunks.
                            let mut embed_targets: Vec<(usize, usize, String)> = Vec::new();
                            for (fi, pf) in parsed_files.iter().enumerate() {
                                if pf.error.is_some() {
                                    continue;
                                }
                                for (ci, ch) in pf.chunks.iter().enumerate() {
                                    let text =
                                        ch.embed_text.as_deref().unwrap_or(&ch.code).to_string();
                                    embed_targets.push((fi, ci, text));
                                }
                            }
                            // In chunk-diff mode `embed_targets` holds only
                            // the added chunks (unchanged chunks keep their
                            // embeddings), so seen/embedded counts — and the
                            // estimated_total extrapolated from them below —
                            // are biased low for the run's true chunk count.
                            // Progress reporting only; no correctness impact.
                            seen_chunks += embed_targets.len() as u64;

                            if !embed_targets.is_empty() {
                                if let Some(ref batch_fn) = embed_fn {
                                    // `None` progress arg is deliberate:
                                    // embed_batch_parallel's internal progress
                                    // callback reports a total scoped to just
                                    // this batch's chunk count, which isn't
                                    // useful for a cross-batch running estimate
                                    // — progress is instead computed and
                                    // emitted once per batch below, using
                                    // running totals.
                                    match Self::embed_batch_parallel(
                                        &pool,
                                        embed_batch_size,
                                        &mut parsed_files,
                                        &embed_targets,
                                        batch_fn.as_ref(),
                                        &provider,
                                        &model,
                                        None,
                                        stop,
                                    ) {
                                        Ok(outcome) => {
                                            if !outcome.errors.is_empty() {
                                                embed_errors
                                                    .lock()
                                                    .unwrap_or_else(|e| e.into_inner())
                                                    .extend(outcome.errors);
                                            }
                                            embedded_chunks += outcome.embedded;
                                        }
                                        Err(PipelineError::Cancelled) => break,
                                        Err(e) => {
                                            let mut err =
                                                error.lock().unwrap_or_else(|e| e.into_inner());
                                            if err.is_none() {
                                                *err = Some(e.to_string());
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        if !skip_embeddings {
                            // Exact chunk total isn't known upfront in a
                            // pipelined/streaming design — estimate it from the
                            // chunk density observed so far, refined every batch.
                            // Converges to the exact count as received_files
                            // approaches total_files (exact on the final batch).
                            let estimated_total = if received_files > 0 {
                                ((seen_chunks as f64 / received_files as f64) * total_files as f64)
                                    .round() as u64
                            } else {
                                seen_chunks
                            }
                            .max(embedded_chunks);
                            emit_progress_gil(
                                &progress_cb_embed,
                                "embed",
                                embedded_chunks,
                                estimated_total,
                            );
                        }

                        log::debug!(
                            "[embed] batch {batch_idx} done in {:.3}s",
                            t_batch.elapsed().as_secs_f64()
                        );

                        // Orphan deletes are applied once by the store thread at
                        // start — batches here are inserts only.
                        if stop.is_cancelled() {
                            break;
                        }
                        let db_batch =
                            Self::build_db_batch(&parsed_files, Vec::new(), &existing_ids);
                        let t_send = Instant::now();
                        let sent = send(&store_tx, db_batch, stop);
                        embed_wait_store += t_send.elapsed().as_secs_f64();
                        if !sent {
                            // Store thread exited early (DB error) — stop feeding
                            // it; the real error surfaces via store_handle.join().
                            break;
                        }
                    }
                    log::debug!(
                        "[pipe] embed blocked: parse-recv {embed_wait_parse:.1}s  \
                     store-send {embed_wait_store:.1}s"
                    );

                    Ok(embedded_chunks)
                })
            };

            // Join every stage before inspecting results, so the store thread's
            // DB connection is always closed (it closes the backend in both its
            // success and error paths) regardless of where an upstream error
            // occurred — never leak the connection.
            let parse_join = parse_handle.join();
            let embed_join = embed_handle.join();
            let store_join = store_handle.join();
            if store_join.is_err() {
                cleanup_ok.store(false, Ordering::Release);
            }

            // A parse-thread error takes priority — it explains the incomplete
            // run even though later stages may have run to partial completion
            // (or hit their own errors) on whatever batches were already sent.
            // A panic (as opposed to a returned Err stashed in `error`) never
            // sets `error`, so it must be checked explicitly here — otherwise
            // the run falls through and reports success on an incomplete parse.
            let parsed_files_count = match parse_join {
                Ok(n) => n,
                Err(_) => return Err(DbError::Other("pipeline parse thread panicked".to_string())),
            };
            if let Some(e) = Arc::try_unwrap(error)
            .expect("parse/embed threads already joined above and drop their clone on exit, so this is the sole remaining owner")
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
        {
            return Err(DbError::Other(e));
        }
            // Per-file parse errors don't abort the run (unlike `error` above) —
            // collected here so they can be merged into the final report below.
            let file_parse_errors = Arc::try_unwrap(parse_errors)
            .expect("parse thread already joined above and drops its clone on exit, so this is the sole remaining owner")
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
            let file_parse_skips = Arc::try_unwrap(parse_skips)
            .expect("parse thread already joined above and drops its clone on exit, so this is the sole remaining owner")
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());

            let embedded_chunks = match embed_join {
                Ok(Ok(n)) => n,
                Ok(Err(e)) => return Err(DbError::Other(e)),
                Err(_) => return Err(DbError::Other("pipeline embed thread panicked".to_string())),
            };
            // Per-batch embed errors don't abort the run (unlike `error` above) —
            // collected here so they can be merged into the final report below,
            // instead of only reaching a log::warn! line as before.
            let file_embed_errors = Arc::try_unwrap(embed_errors)
            .expect("embed thread already joined above and drops its clone on exit, so this is the sole remaining owner")
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());

            if stop.is_cancelled() {
                return match store_join {
                    Ok(Err(error)) => Err(error),
                    Err(_) => Err(DbError::Other("pipeline store thread panicked".into())),
                    Ok(Ok(_)) => Err(DbError::Cancelled),
                };
            }

            // Emit final parse/embed progress — both stages are fully done by
            // the time every batch has been received and embedded here, even
            // though the store thread may still be writing the last batch(es).
            // These land the bars on their exact final counts (the per-batch
            // embed estimate above should already match, but this is a cheap,
            // guaranteed-exact landing rather than relying on that convergence).
            // Uses the parse thread's own tally, not `total_files`, so a run cut
            // short by the disk-limit shutdown cascade (which stops the parse
            // thread before it reaches the last batch) reports how much was
            // actually parsed instead of falsely claiming full completion.
            emit_progress_gil(&progress_cb, "parse", parsed_files_count, total_files);
            if !skip_embeddings {
                emit_progress_gil(&progress_cb, "embed", embedded_chunks, embedded_chunks);
            }

            match store_join {
                Ok(Ok(mut result)) => {
                    result.errors = file_parse_errors;
                    result.errors.extend(file_embed_errors);
                    result.skipped_paths = file_parse_skips;
                    Ok(result)
                }
                Ok(Err(e)) => Err(e),
                Err(_) => Err(DbError::Other("pipeline store thread panicked".to_string())),
            }
        })
    }

    /// Whether the store thread can leave the HNSW indexes exactly as
    /// `open()` left them, instead of dropping them and building them again.
    ///
    /// True only when the run changes no rows (`nothing_to_write`: no batch
    /// to insert, no orphan to delete) and no compaction is due. Compaction
    /// is excluded because it rebuilds the indexes itself, through
    /// `reopen()`, with the metrics `drop_all_hnsw_indexes()` captures.
    fn can_skip_hnsw_bracket(
        backend: &dyn DbBackend,
        nothing_to_write: bool,
    ) -> Result<bool, DbError> {
        Ok(nothing_to_write && !backend.needs_compaction()?)
    }

    /// Store-time chunk-diff baseline guard. The embed thread planned
    /// chunk matches against the snapshot taken before the pipeline
    /// threads started; a concurrent writer in that window (parse +
    /// embed latency) could have changed a file's stored chunks, and
    /// writing the stale plan would silently duplicate chunks. Before
    /// `prepare_write` deletes anything, re-read the live chunk ids for
    /// each chunk-diff file in the batch (through the store backend's
    /// already-open connection — no second DuckDB connection) and abort
    /// the run if they differ from the snapshot. Files with no snapshot
    /// entry (no DB row then) have no baseline to stale-check; a row
    /// appearing for them concurrently is out of scope here because the
    /// plan for a new file deletes nothing (`replaced_chunk_ids` empty in
    /// practice; the DB layer warns on non-empty ids with no row).
    fn verify_chunk_diff_baseline(
        backend: &dyn DbBackend,
        batch: &DbWriterBatch,
        baseline_ids: &std::collections::HashMap<String, Vec<i64>>,
    ) -> Result<(), DbError> {
        let mut checks: Vec<(String, i64, Vec<i64>)> = Vec::new();
        for file in &batch.files {
            if file.replaced_chunk_ids.is_none() {
                continue;
            }
            if let (Some(file_id), Some(expected)) =
                (file.existing_file_id, baseline_ids.get(&file.path))
            {
                checks.push((file.path.clone(), file_id, expected.clone()));
            }
        }
        if checks.is_empty() {
            return Ok(());
        }
        let ids: Vec<i64> = checks.iter().map(|(_, file_id, _)| *file_id).collect();
        let entries = backend.read_file_chunks(&ids)?;
        let mut current: std::collections::HashMap<i64, Vec<i64>> =
            std::collections::HashMap::new();
        for entry in entries {
            current.entry(entry.file_id).or_default().push(entry.id);
        }
        for (path, file_id, expected) in &checks {
            let mut exp = expected.clone();
            exp.sort_unstable();
            let mut actual = current.get(file_id).cloned().unwrap_or_default();
            actual.sort_unstable();
            if actual != exp {
                return Err(DbError::Other(format!(
                    "chunk-diff baseline for '{path}' changed since the snapshot \
                     (expected chunk ids {exp:?}, found {actual:?}); a concurrent \
                     writer modified the file during this run — aborting instead \
                     of risking duplicate chunks"
                )));
            }
        }
        Ok(())
    }

    /// Own the store stage's backend through setup, prepared writes, index
    /// restoration and close. Called by the production store thread; accepting
    /// the database boundary here also lets contracts inject storage failures.
    // The store stage takes its channel, progress, limits and run control.
    #[allow(clippy::too_many_arguments)]
    fn store_batches(
        mut backend: Box<dyn DbBackend>,
        db_path: String,
        batch_count: usize,
        delete_paths: Vec<String>,
        store_rx: std::sync::mpsc::Receiver<DbWriterBatch>,
        disk_usage_limit_mb: Option<f64>,
        progress: impl Fn(&str, u64, u64, Option<u64>),
        stop: &StopToken,
        cleanup_ok: &AtomicBool,
        chunk_diff_baseline_ids: Option<&std::collections::HashMap<String, Vec<i64>>>,
    ) -> Result<StoreOutcome, DbError> {
        let batch_count_u64 = batch_count as u64;
        let mut store_wait_s = 0f64;
        let store_work = (|| -> Result<StoreOutcome, DbError> {
            if stop.is_cancelled() {
                return Ok(StoreOutcome {
                    chunks_written: 0,
                    embeddings_written: 0,
                    errors: Vec::new(),
                    skipped_paths: Vec::new(),
                    disk_limit_exceeded: None,
                    files_removed: 0,
                    cleanup_secs: 0.0,
                });
            }
            backend.open()?;
            let nothing_to_write = batch_count == 0 && delete_paths.is_empty();
            let skip_hnsw_bracket = stop.is_cancelled()
                || Self::can_skip_hnsw_bracket(backend.as_ref(), nothing_to_write)?;
            if skip_hnsw_bracket {
                log::info!("[hnsw-drop] skipped: nothing to write, delete or compact");
            } else {
                let t_hnsw_drop = Instant::now();
                backend.drop_all_hnsw_indexes()?;
                log::info!(
                    "[hnsw-drop] done in {:.3}s",
                    t_hnsw_drop.elapsed().as_secs_f64()
                );
            }
            // Orphan deletes free space and must run even when the DB is
            // already over disk_usage_limit_mb — that guard exists to
            // stop inserts (growth), not cleanup. Applied here, before
            // the insert loop, so a pre-recv disk-limit trip +
            // drop(store_rx) cannot discard them.
            // Chunked so a cancel stops between deletes. Each chunk commits on its
            // own and the paths are already gone from disk, so a partial set is safe.
            let t_cleanup = Instant::now();
            let mut files_removed = 0u64;
            for paths in delete_paths.chunks(DuckDbHnswBackend::IN_LIST_BATCH) {
                if stop.is_cancelled() {
                    break;
                }
                backend.prepare_write(&DbWriterBatch {
                    files: Vec::new(),
                    delete_paths: paths.to_vec(),
                })?;
                // Count the delete instructions once prepare_write succeeds; a
                // path with no matching row still counts (prepare_write returns
                // Ok), so this is "requested deletes applied", not rows removed.
                files_removed += paths.len() as u64;
            }
            let cleanup_secs = t_cleanup.elapsed().as_secs_f64();
            progress("write-prepare", 0, batch_count_u64, None);

            // Write each batch as soon as it arrives (no window). The
            // 10-batch window was left over from a reverted multi-batch
            // transaction; it now only serves to make the store thread
            // block collecting a full window before writing, which
            // instrumentation showed cost ~793s of store idle time and
            // ping-ponged with the embed stage. Per-batch commits (the
            // default write path) are unchanged. checkpoint_threshold —
            // not commit frequency — now governs WAL checkpoint cost.
            const STORE_COMMIT_INTERVAL: usize = 1;

            let mut chunks_written = 0u64;
            let mut embeddings_written = 0u64;
            let mut batch_no = 0usize;
            // Set when a mid-run disk-usage check trips (see below).
            let mut disk_limit_hit: Option<(f64, f64)> = None;

            loop {
                if stop.is_cancelled() {
                    break;
                }
                // Pre-write guard, mirroring Python's
                // _check_disk_usage_limit: is the DB already over the
                // limit from prior commits, before this window writes
                // anything? Never inspects whether this window's own
                // writes would push it over. Checked once per window
                // — BEFORE any batch in it is received — rather than
                // once per received batch, so this is safe regardless
                // of STORE_COMMIT_INTERVAL: either the whole window is
                // left completely untouched, or it's fully processed
                // (prepare_write's deletes AND the matching inserts).
                // Checking mid-fill instead would let a tripped check
                // land after some batches in the window already had
                // prepare_write's un-rollback-able deletes applied but
                // before write_batches_in_one_txn ever inserted their
                // replacements — silent data loss the moment this
                // constant is ever raised above 1.
                if let Some(hit) = check_disk_usage_limit(Path::new(&db_path), disk_usage_limit_mb)
                {
                    log::warn!(
                        "[store] disk usage limit exceeded: \
                                 {:.1} MB >= {:.1} MB — stopping further writes",
                        hit.0,
                        hit.1
                    );
                    disk_limit_hit = Some(hit);
                    break;
                }

                let mut window = Vec::with_capacity(STORE_COMMIT_INTERVAL);
                for _ in 0..STORE_COMMIT_INTERVAL {
                    let t_recv = Instant::now();
                    let received = receive(&store_rx, stop);
                    store_wait_s += t_recv.elapsed().as_secs_f64();
                    let Some(batch) = received else {
                        break;
                    };
                    if stop.is_cancelled() {
                        break;
                    }
                    // Chunk-diff guard: the embed thread planned against
                    // the pre-thread snapshot; re-read the live chunk ids
                    // through this backend's open connection and abort on
                    // any change before prepare_write's deletes run.
                    if let Some(baseline_ids) = chunk_diff_baseline_ids {
                        Self::verify_chunk_diff_baseline(backend.as_ref(), &batch, baseline_ids)?;
                    }
                    let t_prep = Instant::now();
                    backend.prepare_write(&batch)?;
                    let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
                    log::debug!("[store] prep batch {} in {prep_ms:.1}ms", window.len() + 1);
                    window.push(batch);
                    progress(
                        "write-data",
                        (batch_no + window.len()) as u64,
                        batch_count_u64,
                        Some(chunks_written),
                    );
                }
                if window.is_empty() {
                    break;
                }

                // Always commit prepared replacements, even after stop. A partial window
                // commits without waiting for additional upstream batches.
                let t_write = Instant::now();
                let results = backend.write_batches_in_one_txn(&window)?;
                let write_s = t_write.elapsed().as_secs_f64();

                let db_mib = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0) / (1 << 20);
                let wal_mib = std::fs::metadata(format!("{db_path}.wal"))
                    .map(|m| m.len())
                    .unwrap_or(0)
                    / (1 << 20);

                let window_start = batch_no + 1;
                for result in &results {
                    chunks_written += result.chunks_written;
                    embeddings_written += result.embeddings_written;
                    batch_no += 1;
                }
                // Emit final progress for this window now that batch_no and
                // chunks_written are accurate.
                progress(
                    "write-data",
                    batch_no as u64,
                    batch_count_u64,
                    Some(chunks_written),
                );
                log::debug!(
                    "[store] window {window_start}-{batch_no} done in {write_s:.3}s \
                             (chunks={chunks_written} embeds={embeddings_written} \
                             db={db_mib}MiB wal={wal_mib}MiB)",
                );
            }
            drop(store_rx);
            if disk_limit_hit.is_some() {
                if skip_hnsw_bracket {
                    log::info!(
                        "[store] skipping compaction after disk-limit trip; \
                         existing HNSW indexes left in place"
                    );
                } else {
                    log::info!(
                        "[store] skipping compaction after disk-limit trip; \
                         rebuilding HNSW indexes only"
                    );
                }
            }
            let compact = !skip_hnsw_bracket
                && disk_limit_hit.is_none()
                && !stop.is_cancelled()
                && backend.needs_compaction()?;
            let mut compacted = false;
            if compact {
                progress("write-compact", 0, 1, None);
                if !stop.is_cancelled() {
                    backend.run_compaction()?;
                    compacted = true;
                }
            }
            if !skip_hnsw_bracket && !compacted {
                progress("write-index", 0, 1, None);
                backend.ensure_all_hnsw_indexes()?;
            } else if skip_hnsw_bracket {
                progress("write-index", 1, 1, None);
            }
            Ok(StoreOutcome {
                chunks_written,
                embeddings_written,
                errors: Vec::new(),
                skipped_paths: Vec::new(),
                disk_limit_exceeded: disk_limit_hit,
                files_removed,
                cleanup_secs,
            })
        })();
        log::debug!("[pipe] store blocked: embed-recv {store_wait_s:.1}s");
        let closed = backend.close();
        if closed.is_err() || store_work.is_err() {
            cleanup_ok.store(false, Ordering::Release);
        }
        drop(backend);
        match (store_work, closed) {
            (Err(error), Err(_)) => {
                log::error!("native store operation and cleanup both failed");
                Err(error)
            }
            (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
            (Ok(outcome), Ok(())) => {
                progress("write-done", 1, 1, None);
                Ok(outcome)
            }
        }
    }

    /// Apply the realtime chunk-diff plan to one parsed batch.
    ///
    /// For each parsed file: match parsed chunks against the existing stored
    /// chunks of that file, keep the matched (unchanged) chunks and their
    /// embeddings untouched, replace `pf.chunks` with the added chunks after
    /// the same chunk-size validation the Python path applies, and record the
    /// unmatched existing chunk ids in `replaced_chunk_ids` for the store
    /// phase to delete before inserting.
    ///
    /// Parse errors and parser skip tokens (unknown type, binary, large
    /// config, timeout) never reach the Python realtime chunk planner either,
    /// so they leave existing chunks and embeddings in place: parity pinned by
    /// the differential tests.
    ///
    /// The file row still goes through the store phase with this run's
    /// `content_hash`/`skip_reason` (and empty `chunks`, no replaced ids).
    /// That is deliberate, not a copied quirk: for parser skips it matches
    /// Python's `record_skipped_file` upsert, which rewrites hash (NULL for
    /// skip tokens) and skip_reason while leaving chunks in place so change
    /// detection bypasses the file next run; for parse errors it preserves
    /// the pre-existing Rust bulk behaviour of persisting an error row (see
    /// `build_db_batch`) so the diff phase does not rediscover the file
    /// forever. Chunk-diff mode only adds the keep-existing-chunks part.
    fn apply_chunk_diff(
        parsed: &mut [super::types::ParsedFile],
        baseline: &std::collections::HashMap<String, Vec<DbChunkEntry>>,
    ) {
        let empty: &[DbChunkEntry] = &[];
        for pf in parsed.iter_mut() {
            if pf.keep_existing_chunks {
                pf.chunks = Vec::new();
                pf.replaced_chunk_ids = Some(Vec::new());
                continue;
            }
            let existing = baseline.get(&pf.rel_path).map_or(empty, |v| v.as_slice());
            let plan = super::chunk_diff::plan_chunk_diff(&pf.chunks, existing);
            if plan.added.is_empty() {
                // Every chunk kept (the common unchanged re-save): nothing
                // to embed or validate, and no per-chunk move-out needed.
                pf.chunks = Vec::new();
            } else if plan.added.len() == pf.chunks.len() {
                // Nothing kept: validate the whole parsed list in place.
                let all = std::mem::take(&mut pf.chunks);
                pf.chunks = super::chunk_diff::validate_and_split_chunks(all);
            } else {
                // Move the added chunks out instead of cloning them: `take`
                // leaves None behind for matched chunks, which are dropped.
                let mut available: Vec<Option<super::types::NewChunk>> =
                    std::mem::take(&mut pf.chunks)
                        .into_iter()
                        .map(Some)
                        .collect();
                let added: Vec<super::types::NewChunk> = plan
                    .added
                    .iter()
                    .map(|&idx| {
                        available[idx]
                            .take()
                            .expect("plan.added indices are unique and in bounds")
                    })
                    .collect();
                pf.chunks = super::chunk_diff::validate_and_split_chunks(added);
            }
            pf.replaced_chunk_ids = Some(plan.deleted_ids);
        }
    }

    /// Convert parsed files into a `DbWriterBatch`. Each file's relative
    /// path (`pf.rel_path`) was already computed by Python's
    /// `get_relative_path_safe()` and carried through parsing on
    /// `ParsedFile` — this function no longer re-derives it, which used to
    /// diverge from Python's DB-write path for symlinked files (see
    /// `differ::compute_diff_cancellable`'s doc comment for the full history).
    /// Shared by the single-shot write path and the 3-stage streaming path, which
    /// calls this once per batch.
    fn build_db_batch(
        parsed: &[super::types::ParsedFile],
        delete_paths: Vec<String>,
        existing_ids: &std::collections::HashMap<PathBuf, i64>,
    ) -> DbWriterBatch {
        let mut file_records = Vec::with_capacity(parsed.len());

        for pf in parsed {
            // Files with a parse error or with zero chunks and no detected
            // language (images, binaries, generated data — anything with
            // nothing to index) still get a row here, with empty `chunks`
            // and `pf.skip_reason` set. Without this, such a file has no DB
            // row at all, so every future run's diff phase (which only ever
            // asks "does a row with a matching mtime exist for this path?")
            // rediscovers it as new and reprocesses it forever.
            let chunks: Vec<ChunkRecord> = pf
                .chunks
                .iter()
                .map(|ch| ChunkRecord {
                    chunk_type: ch.chunk_type.clone(),
                    symbol: ch.symbol.clone(),
                    code: ch.code.clone(),
                    start_line: ch.start_line,
                    end_line: ch.end_line,
                    start_byte: ch.start_byte,
                    end_byte: ch.end_byte,
                    language: ch.language.clone(),
                    metadata: ch.metadata.clone(),
                    embedding: ch.embedding.clone(),
                    provider: ch.provider.clone(),
                    model: ch.model.clone(),
                })
                .collect();

            file_records.push(FileRecord {
                existing_file_id: existing_ids.get(&pf.path).copied(),
                path: pf.rel_path.clone(),
                mtime: Some(pf.mtime),
                size_bytes: Some(pf.file_size as i64),
                content_hash: if pf.content_hash.is_empty() {
                    None
                } else {
                    Some(pf.content_hash.clone())
                },
                language: pf.language.clone(),
                skip_reason: pf.skip_reason.clone(),
                replaced_chunk_ids: pf.replaced_chunk_ids.clone(),
                chunks,
            });
        }

        DbWriterBatch {
            files: file_records,
            delete_paths,
        }
    }

    /// Call the Python batch callback and extract ParsedFile results.
    // `rel_keys` pushed this to 8 args — each is a distinct read-only lookup
    // map produced once by the diff phase (new_hashes/disk_stats/rel_keys)
    // or a borrowed callback/path slice; bundling them into a struct would
    // just move the same fields behind one more layer without reducing what
    // this function actually needs, matching the same tradeoff already made
    // for `pipeline_parse_embed_store` and `embed_batch_parallel` below.
    #[allow(clippy::too_many_arguments)]
    fn parse_one_batch(
        py: Python<'_>,
        cb: &Py<PyAny>,
        parse_config: &Py<super::parse_call_config::ParseCallConfig>,
        paths: &[String],
        batch: &[PathBuf],
        new_hashes: &std::collections::HashMap<PathBuf, String>,
        disk_stats: &std::collections::HashMap<PathBuf, (u64, f64)>,
        rel_keys: &std::collections::HashMap<PathBuf, String>,
    ) -> Result<Vec<super::types::ParsedFile>, String> {
        let cb = cb.bind(py);
        let py_paths = PyList::new_bound(py, paths);
        let ret = cb
            .call1((py_paths, parse_config.bind(py)))
            .map_err(|e| e.to_string())?;

        let tuple_list: &Bound<'_, PyList> = ret.downcast::<PyList>().map_err(|e| e.to_string())?;

        if tuple_list.len() != batch.len() {
            return Err(format!(
                "parse callback returned {} results for {} paths",
                tuple_list.len(),
                batch.len()
            ));
        }

        let mut parsed = Vec::with_capacity(batch.len());

        for (i, item) in tuple_list.iter().enumerate() {
            let path = &batch[i];

            let lang: String = item
                .get_item(0)
                .ok()
                .and_then(|v| v.extract::<String>().ok())
                .unwrap_or_default();

            // Optional 3rd tuple element: per-file error message from the
            // Python callback (e.g. `_parse_one_file` caught an exception
            // for this file). A `None` Python value, or a callback that only
            // returns 2-tuples, both fall through to `None` here — extracting
            // `String` from `None` fails, same lenient pattern as the other
            // per-item helpers below.
            let py_error: Option<String> = item
                .get_item(2)
                .ok()
                .and_then(|v| v.extract::<String>().ok());
            let callback_skip: Option<String> = item
                .get_item(3)
                .ok()
                .and_then(|v| v.extract::<String>().ok());

            if let Some(err) = py_error {
                let (file_size, mtime) = Self::disk_stats_or_stat(path, disk_stats);
                parsed.push(super::types::ParsedFile {
                    path: path.clone(),
                    rel_path: rel_keys.get(path).cloned().unwrap_or_default(),
                    language: None,
                    file_size,
                    mtime,
                    content_hash: new_hashes.get(path).cloned().unwrap_or_default(),
                    chunks: Vec::new(),
                    skip_reason: Some(Self::truncate_skip_reason(&format!("parse_error: {err}"))),
                    keep_existing_chunks: true,
                    replaced_chunk_ids: None,
                    error: Some(err),
                });
                continue;
            }

            let chunks_py = match item
                .get_item(1)
                .ok()
                .and_then(|v| v.downcast_into::<PyList>().ok())
            {
                Some(l) => l,
                None => {
                    let (file_size, mtime) = Self::disk_stats_or_stat(path, disk_stats);
                    parsed.push(super::types::ParsedFile {
                        path: path.clone(),
                        rel_path: rel_keys.get(path).cloned().unwrap_or_default(),
                        language: None,
                        file_size,
                        mtime,
                        content_hash: new_hashes.get(path).cloned().unwrap_or_default(),
                        chunks: Vec::new(),
                        skip_reason: Some("parse_error: invalid chunk list".into()),
                        keep_existing_chunks: true,
                        replaced_chunk_ids: None,
                        error: Some("invalid chunk list".into()),
                    });
                    continue;
                }
            };

            let chunks = Self::extract_chunks(py, &chunks_py);

            // Reuse the size + mtime already read by the diff phase — avoids
            // a third stat() pass per changed file. Falls back to a fresh
            // metadata() call for non-incremental runs (where disk_stats is
            // empty) or any file that wasn't in the precomputed map.
            let (file_size, mtime) = Self::disk_stats_or_stat(path, disk_stats);
            let language = if lang.is_empty() { None } else { Some(lang) };
            let keep_existing_chunks = callback_skip.is_some();
            let skip_reason = if let Some(reason) = callback_skip {
                Some(Self::truncate_skip_reason(&reason))
            } else if chunks.is_empty() && language.is_none() {
                Some("unrecognized_or_empty".to_string())
            } else {
                None
            };

            parsed.push(super::types::ParsedFile {
                path: path.clone(),
                rel_path: rel_keys.get(path).cloned().unwrap_or_default(),
                language,
                file_size,
                mtime,
                // Parse-time skip rows carry no content_hash, matching the
                // parser's skip contract (skip reasons: unknown type, binary,
                // an oversized structured config). Only successfully parsed and
                // error rows keep the diff phase's hash, so a later mtime
                // bump on a skipped file re-parses it rather than trusting a
                // digest the parser never actually consumed.
                content_hash: if skip_reason.is_some() {
                    String::new()
                } else {
                    new_hashes.get(path).cloned().unwrap_or_default()
                },
                chunks,
                skip_reason,
                keep_existing_chunks,
                replaced_chunk_ids: None,
                error: None,
            });
        }

        Ok(parsed)
    }

    /// Resolve a file's (size, mtime) from the diff phase's precomputed map,
    /// falling back to a fresh `stat()` when absent (non-incremental runs,
    /// where the map is empty, or any file the diff phase didn't cover).
    /// Shared by every `ParsedFile` construction site in `parse_one_batch` —
    /// including the error branches, which must populate real values here
    /// too: a `FileRecord` written with a zeroed mtime would never match the
    /// file's real on-disk mtime on a later run, defeating the whole point
    /// of persisting a skip row (see `build_db_batch`).
    fn disk_stats_or_stat(
        path: &std::path::Path,
        disk_stats: &std::collections::HashMap<PathBuf, (u64, f64)>,
    ) -> (u64, f64) {
        disk_stats.get(path).copied().unwrap_or_else(|| {
            let meta = std::fs::metadata(path).ok();
            let mtime = meta
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0);
            (meta.map_or(0, |m| m.len()), mtime)
        })
    }

    /// Bound a skip_reason string's length — parse error messages can
    /// theoretically echo file content or a long traceback.
    fn truncate_skip_reason(reason: &str) -> String {
        const MAX_LEN: usize = 500;
        if reason.len() <= MAX_LEN {
            reason.to_string()
        } else {
            let mut truncated = reason.chars().take(MAX_LEN).collect::<String>();
            truncated.push_str("...");
            truncated
        }
    }

    /// Size and build the rayon thread pool used for parallel embed
    /// dispatch.
    ///
    /// Built once per pipeline run (by the embed thread) and reused across
    /// every streamed batch — avoids spinning up a fresh OS thread pool
    /// (and discarding the Python-side per-thread embedding-provider/
    /// HTTP-client cache) on every batch.
    fn build_embed_pool(embed_thread_pool_size: usize) -> Result<rayon::ThreadPool, String> {
        // Respect embed_thread_pool_size if set, else cap to half of CPUs
        // to avoid overwhelming the embedding API with concurrent requests.
        let embed_threads = if embed_thread_pool_size > 0 {
            embed_thread_pool_size
        } else {
            let cpu = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            (cpu / 2).clamp(1, 4)
        };

        rayon::ThreadPoolBuilder::new()
            .num_threads(embed_threads)
            .build()
            .map_err(|e| e.to_string())
    }

    /// Dispatch embed batches via rayon to the selected embedding adapter.
    ///
    /// Each batch returns one ordered result slot per input text. Python is
    /// involved only when the selected adapter is `PythonEmbedCallback`.
    /// Results are collected and applied to ``parsed`` after all batches complete.
    ///
    /// **Caller must release the GIL** before entering this method (via
    /// ``py.allow_threads()``).  Each rayon thread re-acquires the GIL
    /// independently via ``Python::with_gil()``.
    // `pool`/`embed_batch_size` were split out of `&self` so this fn can be
    // called from a thread that doesn't hold `&IndexingPipeline` — that's
    // the 8th argument; splitting further would obscure the parameter list.
    #[allow(clippy::too_many_arguments)]
    fn embed_batch_parallel(
        pool: &rayon::ThreadPool,
        embed_batch_size: usize,
        parsed: &mut [super::types::ParsedFile],
        targets: &[(usize, usize, String)],
        embed_fn: &dyn EmbedBatchFn,
        provider: &str,
        model: &str,
        progress_callback: Option<Py<PyAny>>,
        stop: &StopToken,
    ) -> Result<EmbedBatchOutcome, PipelineError> {
        use rayon::prelude::*;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Mutex;

        stop.check()?;
        let batch_size = embed_batch_size.max(1);
        let total = targets.len() as u64;
        let completed = AtomicU64::new(0);

        let all_results: Mutex<Vec<(usize, usize, Vec<f32>)>> = Mutex::new(Vec::new());
        // Per-batch callback failures don't abort the run (like Python's
        // asyncio.gather(return_exceptions=True) path) — collected here
        // instead of only reaching a log::warn! line, so the chunks that
        // ended up written without an embedding are still visible to the
        // caller in `PipelineReport.errors`.
        let batch_errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
        // Cloned once upfront (read-only, cheap — paths only) so the failure
        // path below can name the affected file without holding a borrow of
        // `parsed` across the parallel section (`parsed` is mutated after).
        let file_paths: Vec<PathBuf> = parsed.iter().map(|pf| pf.path.clone()).collect();

        pool.install(|| {
            targets.par_chunks(batch_size).for_each(|batch| {
                if stop.is_cancelled() {
                    return;
                }
                let texts: Vec<String> = batch.iter().map(|(_, _, t)| t.clone()).collect();
                let indices: Vec<(usize, usize)> =
                    batch.iter().map(|(fi, ci, _)| (*fi, *ci)).collect();
                let batch_len = batch.len() as u64;

                match embed_fn.embed_batch_cancellable(&texts, stop) {
                    Ok(embed_result) => {
                        log::trace!(
                            "embedding batch requests={} retries={}",
                            embed_result.stats.requests,
                            embed_result.stats.retries
                        );
                        let mut batch_results = Vec::with_capacity(batch.len());
                        // Indices for which the callback returned no vector at
                        // all (a well-formed but short response — e.g. a
                        // provider that silently truncates — rather than a
                        // raised exception, which is handled below instead).
                        let mut missing: Vec<(usize, usize)> = Vec::new();
                        for (i, (fi, ci)) in indices.iter().enumerate() {
                            if let Some(Some(vec)) = embed_result.vectors.get(i) {
                                batch_results.push((*fi, *ci, vec.clone()));
                            } else {
                                missing.push((*fi, *ci));
                            }
                        }
                        all_results
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .extend(batch_results);
                        if !missing.is_empty() {
                            log::warn!(
                                "embed batch returned {} vector(s) for {} chunk(s), {} missing",
                                embed_result.vectors.len(),
                                batch_len,
                                missing.len()
                            );
                            let reason = format!(
                                "provider returned {} vector(s) for {} requested",
                                embed_result.vectors.iter().filter(|v| v.is_some()).count(),
                                batch_len
                            );
                            let reason = if embed_result.errors.is_empty() {
                                reason
                            } else {
                                format!("{} ({})", reason, embed_result.errors.join("; "))
                            };
                            batch_errors
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .extend(Self::format_batch_errors(&missing, &file_paths, &reason));
                        }
                    }
                    Err(PipelineError::Cancelled) => return,
                    Err(e) => {
                        log::warn!("embed batch failed ({} chunks), continuing: {e}", batch_len);
                        batch_errors
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .extend(Self::format_batch_errors(
                                &indices,
                                &file_paths,
                                &e.to_string(),
                            ));
                    }
                };

                // Always advance progress — even on failure, like Python's
                // asyncio.gather(return_exceptions=True) path does.
                let done = completed.fetch_add(batch_len, Ordering::Relaxed) + batch_len;
                if let Some(ref prog) = progress_callback {
                    Python::with_gil(|gil_py| {
                        let cb = prog.bind(gil_py);
                        let _ = cb.call1(("embed", done, total));
                    });
                }
            });
        });

        stop.check()?;

        // Apply embeddings to parsed chunks (single-threaded, after all batches).
        // Mutating pure-Rust Vec<f32> fields — no GIL required.
        let results = all_results.into_inner().unwrap_or_else(|e| e.into_inner());
        let embedded = results.len() as u64;
        for (fi, ci, vec) in results {
            let chunk = &mut parsed[fi].chunks[ci];
            chunk.embedding = Some(vec);
            chunk.provider = Some(provider.to_string());
            chunk.model = Some(model.to_string());
        }

        stop.check()?;
        Ok(EmbedBatchOutcome {
            embedded,
            errors: batch_errors.into_inner().unwrap_or_else(|e| e.into_inner()),
        })
    }

    /// Group `(file_index, chunk_index)` pairs by file and format one
    /// `"{path}: embedding failed for {n} chunk(s): {reason}"` line per
    /// affected file — shared by `embed_batch_parallel`'s two failure paths
    /// (a raised exception, and a well-formed-but-short response) so both
    /// produce errors at the same per-file granularity as `parse_errors`.
    fn format_batch_errors(
        indices: &[(usize, usize)],
        file_paths: &[PathBuf],
        reason: &str,
    ) -> Vec<String> {
        let mut per_file: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        for (fi, _ci) in indices {
            *per_file.entry(*fi).or_insert(0) += 1;
        }
        per_file
            .into_iter()
            .map(|(fi, count)| {
                let path = file_paths
                    .get(fi)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "<unknown>".to_string());
                format!("{path}: embedding failed for {count} chunk(s): {reason}")
            })
            .collect()
    }

    /// Extract NewChunk structs from a Python list[dict].
    fn extract_chunks(
        py: Python<'_>,
        chunks_py: &Bound<'_, PyList>,
    ) -> Vec<super::types::NewChunk> {
        let mut chunks = Vec::with_capacity(chunks_py.len());

        for item in chunks_py.iter() {
            let cd: &Bound<'_, PyDict> = match item.downcast::<PyDict>() {
                Ok(d) => d,
                Err(_) => continue,
            };

            chunks.push(super::types::NewChunk {
                chunk_type: Self::str_from_dict(py, cd, "chunk_type"),
                symbol: Self::opt_str_from_dict(py, cd, "symbol"),
                code: Self::str_from_dict(py, cd, "code"),
                start_line: Self::opt_i64_from_dict(py, cd, "start_line"),
                end_line: Self::opt_i64_from_dict(py, cd, "end_line"),
                start_byte: Self::opt_i64_from_dict(py, cd, "start_byte"),
                end_byte: Self::opt_i64_from_dict(py, cd, "end_byte"),
                language: Self::opt_str_from_dict(py, cd, "language"),
                metadata: Self::opt_str_from_dict(py, cd, "metadata"),
                embed_text: Self::opt_str_from_dict(py, cd, "embed_text"),
                embedding: None,
                provider: None,
                model: None,
            });
        }

        chunks
    }

    fn str_from_dict(_py: Python<'_>, dict: &Bound<'_, PyDict>, key: &str) -> String {
        dict.get_item(key)
            .ok()
            .flatten()
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_default()
    }

    fn opt_str_from_dict(_py: Python<'_>, dict: &Bound<'_, PyDict>, key: &str) -> Option<String> {
        dict.get_item(key)
            .ok()
            .flatten()
            .and_then(|v| v.extract::<String>().ok())
    }

    fn opt_i64_from_dict(_py: Python<'_>, dict: &Bound<'_, PyDict>, key: &str) -> Option<i64> {
        dict.get_item(key)
            .ok()
            .flatten()
            .and_then(|v| v.extract::<i64>().ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BatchResult;
    use std::sync::Mutex;

    /// Faults are injected only at the database boundary. The real store stage
    /// owns this backend and must close/drop it before returning its result.
    struct FakeBackend {
        fail_at: Option<&'static str>,
        fail_close: bool,
        events: Arc<Mutex<Vec<&'static str>>>,
        /// `None` makes `needs_compaction()` fail.
        compaction_due: Option<bool>,
        /// Cancelled when `prepare_write` runs, as a Ctrl-C landing mid-run.
        cancel_on_prepare: Option<StopToken>,
        /// Chunk rows `read_file_chunks` reports (the live DB state the
        /// store-time baseline guard compares against).
        chunk_entries: Vec<DbChunkEntry>,
    }

    impl FakeBackend {
        fn record(&self, operation: &'static str) -> Result<(), DbError> {
            self.events
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(operation);
            if self.fail_at == Some(operation) || (operation == "close" && self.fail_close) {
                Err(DbError::Other(format!("simulated {operation} failure")))
            } else {
                Ok(())
            }
        }
    }

    impl Drop for FakeBackend {
        fn drop(&mut self) {
            self.events
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push("drop-backend");
        }
    }

    impl DbBackend for FakeBackend {
        fn open(&mut self) -> Result<(), DbError> {
            self.record("open")
        }

        fn close(&mut self) -> Result<(), DbError> {
            self.record("close")
        }

        fn prepare_write(&mut self, _batch: &DbWriterBatch) -> Result<(), DbError> {
            if let Some(stop) = &self.cancel_on_prepare {
                stop.cancel();
            }
            self.record("prepare")
        }

        fn write_batch(&mut self, _batch: &DbWriterBatch) -> Result<BatchResult, DbError> {
            self.record("write")?;
            Ok(BatchResult {
                file_ids: vec![1],
                chunks_written: 1,
                embeddings_written: 1,
            })
        }

        fn needs_compaction(&self) -> Result<bool, DbError> {
            self.record("needs_compaction")?;
            self.compaction_due
                .ok_or_else(|| DbError::Other("simulated needs_compaction failure".into()))
        }

        fn run_compaction(&mut self) -> Result<(), DbError> {
            self.record("compact")
        }

        fn drop_all_hnsw_indexes(&mut self) -> Result<(), DbError> {
            self.record("drop-hnsw")
        }

        fn ensure_all_hnsw_indexes(&mut self) -> Result<(), DbError> {
            self.record("restore-hnsw")
        }

        fn read_file_chunks(&self, file_ids: &[i64]) -> Result<Vec<DbChunkEntry>, DbError> {
            Ok(self
                .chunk_entries
                .iter()
                .filter(|e| file_ids.contains(&e.file_id))
                .cloned()
                .collect())
        }
    }

    fn run_store(
        backend: FakeBackend,
        writing: bool,
        cleanup_ok: &AtomicBool,
    ) -> Result<StoreOutcome, DbError> {
        run_store_with(backend, writing, cleanup_ok, &StopToken::default())
    }

    fn run_store_with(
        backend: FakeBackend,
        writing: bool,
        cleanup_ok: &AtomicBool,
        stop: &StopToken,
    ) -> Result<StoreOutcome, DbError> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        if writing {
            tx.send(DbWriterBatch {
                files: Vec::new(),
                delete_paths: Vec::new(),
            })
            .unwrap();
        }
        drop(tx);
        IndexingPipeline::store_batches(
            Box::new(backend),
            String::new(),
            usize::from(writing),
            Vec::new(),
            rx,
            None,
            |_, _, _, _| {},
            stop,
            cleanup_ok,
            None,
        )
    }

    #[test]
    fn test_store_open_failure_still_closes_backend() {
        let mut backend = backend_with_compaction(Some(false));
        backend.fail_at = Some("open");
        let events = Arc::clone(&backend.events);
        let cleanup_ok = AtomicBool::new(true);
        let result = run_store(backend, true, &cleanup_ok);
        assert!(
            matches!(result, Err(DbError::Other(message)) if message == "simulated open failure")
        );
        assert_eq!(
            *events.lock().unwrap_or_else(|e| e.into_inner()),
            ["open", "close", "drop-backend"]
        );
        assert!(!cleanup_ok.load(Ordering::Acquire));
    }

    #[test]
    fn test_store_drop_hnsw_failure_still_closes_backend() {
        let mut backend = backend_with_compaction(Some(false));
        backend.fail_at = Some("drop-hnsw");
        let events = Arc::clone(&backend.events);
        let cleanup_ok = AtomicBool::new(true);
        let result = run_store(backend, true, &cleanup_ok);
        assert!(
            matches!(result, Err(DbError::Other(message)) if message == "simulated drop-hnsw failure")
        );
        assert_eq!(
            *events.lock().unwrap_or_else(|e| e.into_inner()),
            ["open", "drop-hnsw", "close", "drop-backend"]
        );
        assert!(!cleanup_ok.load(Ordering::Acquire));
    }

    #[test]
    fn test_store_hnsw_rebuild_failure_surfaces() {
        // Ports the Python HNSW DDL/rebuild-failure contract: a failing
        // `ensure_all_hnsw_indexes()` at the end of the bracket must surface as
        // an error (and mark cleanup not-ok), not be swallowed.
        let mut backend = backend_with_compaction(Some(false));
        backend.fail_at = Some("restore-hnsw");
        let events = Arc::clone(&backend.events);
        let cleanup_ok = AtomicBool::new(true);
        let result = run_store(backend, true, &cleanup_ok);
        assert!(
            matches!(result, Err(DbError::Other(message)) if message == "simulated restore-hnsw failure")
        );
        let events = events.lock().unwrap_or_else(|e| e.into_inner());
        assert!(events.contains(&"restore-hnsw"));
        assert_eq!(*events.last().unwrap(), "drop-backend");
        assert!(!cleanup_ok.load(Ordering::Acquire));
    }

    #[test]
    fn test_store_orphan_delete_failure_surfaces_and_counts_nothing() {
        // Ports the Python orphan-cleanup failure-mode contract: a failed
        // delete must abort the store (not silently report success), leave
        // cleanup_ok false, and count no removed rows.
        let mut backend = backend_with_compaction(Some(false));
        backend.fail_at = Some("prepare");
        let events = Arc::clone(&backend.events);
        let cleanup_ok = AtomicBool::new(true);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        drop(tx); // delete-only run: no insert batches arrive
        let result = IndexingPipeline::store_batches(
            Box::new(backend),
            String::new(),
            0,
            vec!["gone.py".to_string()],
            rx,
            None,
            |_, _, _, _| {},
            &StopToken::default(),
            &cleanup_ok,
            None,
        );
        assert!(
            matches!(result, Err(DbError::Other(message)) if message == "simulated prepare failure")
        );
        assert_eq!(
            *events.lock().unwrap_or_else(|e| e.into_inner()),
            ["open", "drop-hnsw", "prepare", "close", "drop-backend"]
        );
        assert!(!cleanup_ok.load(Ordering::Acquire));
    }

    /// One chunk-diff file batch for `a.py` (file id 7) replacing no chunks.
    fn chunk_diff_store_batch() -> DbWriterBatch {
        DbWriterBatch {
            files: vec![FileRecord {
                existing_file_id: Some(7),
                path: "a.py".to_string(),
                mtime: Some(1.0),
                size_bytes: Some(10),
                content_hash: Some("hash".to_string()),
                language: Some("python".to_string()),
                skip_reason: None,
                replaced_chunk_ids: Some(Vec::new()),
                chunks: Vec::new(),
            }],
            delete_paths: Vec::new(),
        }
    }

    fn chunk_entry(id: i64) -> DbChunkEntry {
        DbChunkEntry {
            id,
            file_id: 7,
            code: "x".to_string(),
            start_line: Some(1),
            end_line: Some(1),
            start_byte: None,
            end_byte: None,
        }
    }

    #[test]
    fn test_store_aborts_when_chunk_diff_baseline_changed() {
        // The embed thread planned against a snapshot holding chunk ids
        // [1, 2] for a.py, but the live DB now holds [1, 2, 99] — a
        // concurrent writer changed the file during parse/embed. The
        // store must abort before prepare_write (no deletes, no writes)
        // instead of inserting against the stale plan.
        let mut backend = backend_with_compaction(Some(false));
        backend.chunk_entries = vec![chunk_entry(1), chunk_entry(2), chunk_entry(99)];
        let events = Arc::clone(&backend.events);
        let cleanup_ok = AtomicBool::new(true);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        tx.send(chunk_diff_store_batch()).unwrap();
        drop(tx);
        let baseline_ids = std::collections::HashMap::from([("a.py".to_string(), vec![1, 2])]);
        let result = IndexingPipeline::store_batches(
            Box::new(backend),
            String::new(),
            1,
            Vec::new(),
            rx,
            None,
            |_, _, _, _| {},
            &StopToken::default(),
            &cleanup_ok,
            Some(&baseline_ids),
        );
        assert!(
            matches!(result, Err(DbError::Other(message)) if message.contains("chunk-diff baseline")),
            "expected baseline abort"
        );
        let events = events.lock().unwrap_or_else(|e| e.into_inner());
        assert!(
            !events.contains(&"prepare"),
            "no deletes may run: {events:?}"
        );
        assert!(!events.contains(&"write"), "no writes may run: {events:?}");
        assert!(!cleanup_ok.load(Ordering::Acquire));
    }

    #[test]
    fn test_store_writes_when_chunk_diff_baseline_matches() {
        let mut backend = backend_with_compaction(Some(false));
        backend.chunk_entries = vec![chunk_entry(2), chunk_entry(1)];
        let cleanup_ok = AtomicBool::new(true);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        tx.send(chunk_diff_store_batch()).unwrap();
        drop(tx);
        let baseline_ids = std::collections::HashMap::from([("a.py".to_string(), vec![1, 2])]);
        let outcome = IndexingPipeline::store_batches(
            Box::new(backend),
            String::new(),
            1,
            Vec::new(),
            rx,
            None,
            |_, _, _, _| {},
            &StopToken::default(),
            &cleanup_ok,
            Some(&baseline_ids),
        )
        .expect("matching baseline stores normally");
        assert_eq!(outcome.chunks_written, 1);
        assert!(cleanup_ok.load(Ordering::Acquire));
    }

    #[test]
    fn test_store_success_restores_indexes_before_close() {
        let backend = backend_with_compaction(Some(false));
        let events = Arc::clone(&backend.events);
        let cleanup_ok = AtomicBool::new(true);
        let outcome = run_store(backend, true, &cleanup_ok).unwrap();
        assert_eq!((outcome.chunks_written, outcome.embeddings_written), (1, 1));
        let events = events.lock().unwrap_or_else(|e| e.into_inner());
        let position = |name| events.iter().position(|event| *event == name).unwrap();
        assert!(position("restore-hnsw") < position("close"));
        assert!(cleanup_ok.load(Ordering::Acquire));
    }

    #[test]
    fn test_store_cancelled_before_start_never_opens_but_closes_backend() {
        let backend = backend_with_compaction(Some(false));
        let events = Arc::clone(&backend.events);
        let stop = StopToken::default();
        stop.cancel();
        let cleanup_ok = AtomicBool::new(true);
        let outcome = run_store_with(backend, true, &cleanup_ok, &stop).unwrap();
        assert_eq!(outcome.chunks_written, 0);
        assert_eq!(
            *events.lock().unwrap_or_else(|e| e.into_inner()),
            ["close", "drop-backend"]
        );
        assert!(cleanup_ok.load(Ordering::Acquire));
    }

    #[test]
    fn test_store_cancel_during_prepare_commits_batch_and_restores_indexes() {
        let stop = StopToken::default();
        let mut backend = backend_with_compaction(Some(true));
        backend.cancel_on_prepare = Some(stop.clone());
        let events = Arc::clone(&backend.events);
        let cleanup_ok = AtomicBool::new(true);
        let outcome = run_store_with(backend, true, &cleanup_ok, &stop).unwrap();
        assert_eq!(outcome.chunks_written, 1);
        let events = events.lock().unwrap_or_else(|e| e.into_inner());
        let position = |name| events.iter().position(|event| *event == name).unwrap();
        assert!(position("write") < position("restore-hnsw"));
        assert!(position("restore-hnsw") < position("close"));
        assert!(!events.contains(&"compact"));
        assert!(cleanup_ok.load(Ordering::Acquire));
    }

    #[test]
    fn test_store_close_failure_is_unavailable_and_preserves_primary_error() {
        for fail_open in [false, true] {
            let mut backend = backend_with_compaction(Some(false));
            backend.fail_at = fail_open.then_some("open");
            backend.fail_close = true;
            let events = Arc::clone(&backend.events);
            let cleanup_ok = AtomicBool::new(true);
            let result = run_store(backend, false, &cleanup_ok);
            let expected = if fail_open {
                "simulated open failure"
            } else {
                "simulated close failure"
            };
            assert!(matches!(result, Err(DbError::Other(message)) if message == expected));
            let expected_events = if fail_open {
                vec!["open", "close", "drop-backend"]
            } else {
                vec!["open", "needs_compaction", "close", "drop-backend"]
            };
            assert_eq!(
                *events.lock().unwrap_or_else(|e| e.into_inner()),
                expected_events
            );
            assert!(!cleanup_ok.load(Ordering::Acquire));
        }
    }

    fn backend_with_compaction(compaction_due: Option<bool>) -> FakeBackend {
        FakeBackend {
            fail_at: None,
            fail_close: false,
            events: Arc::new(Mutex::new(Vec::new())),
            compaction_due,
            cancel_on_prepare: None,
            chunk_entries: Vec::new(),
        }
    }

    #[test]
    fn test_hnsw_bracket_skipped_only_for_a_run_that_changes_nothing() {
        let idle = backend_with_compaction(Some(false));
        assert!(
            IndexingPipeline::can_skip_hnsw_bracket(&idle, true).unwrap(),
            "no rows to write or delete and no compaction due: leave the indexes alone"
        );
        assert!(
            !IndexingPipeline::can_skip_hnsw_bracket(&idle, false).unwrap(),
            "a run that writes or deletes rows must drop and rebuild"
        );
    }

    #[test]
    fn test_hnsw_bracket_kept_when_compaction_is_due() {
        // Compaction rebuilds the indexes through reopen(), using the metrics
        // drop_all_hnsw_indexes() captures — so the drop must still happen.
        let compacting = backend_with_compaction(Some(true));
        assert!(!IndexingPipeline::can_skip_hnsw_bracket(&compacting, true).unwrap());
        assert!(!IndexingPipeline::can_skip_hnsw_bracket(&compacting, false).unwrap());
    }

    #[test]
    fn test_store_hnsw_bracket_decision_failure_still_closes_backend() {
        let backend = backend_with_compaction(None);
        let events = Arc::clone(&backend.events);
        let cleanup_ok = AtomicBool::new(true);
        let result = run_store(backend, false, &cleanup_ok);
        assert!(
            matches!(result, Err(DbError::Other(message)) if message == "simulated needs_compaction failure")
        );
        assert_eq!(
            *events.lock().unwrap_or_else(|e| e.into_inner()),
            ["open", "needs_compaction", "close", "drop-backend"]
        );
        assert!(!cleanup_ok.load(Ordering::Acquire));
    }

    #[test]
    fn test_hnsw_bracket_decision_does_not_ask_about_compaction_when_writing() {
        // A failing compaction check must not turn an ordinary writing run
        // into an error at this point; the post-write check reports it.
        let backend = backend_with_compaction(None);
        assert!(!IndexingPipeline::can_skip_hnsw_bracket(&backend, false).unwrap());
    }
}

#[cfg(test)]
mod requested_db_file_tests {
    use super::requested_db_file;
    use std::path::{Path, PathBuf};

    #[test]
    fn uses_the_configured_path_verbatim() {
        assert_eq!(
            requested_db_file(Path::new("/tmp/custom.duckdb")),
            PathBuf::from("/tmp/custom.duckdb")
        );
        assert_eq!(
            requested_db_file(Path::new("/tmp/chunks.db")),
            PathBuf::from("/tmp/chunks.db")
        );
    }

    #[test]
    fn keeps_the_memory_sentinel_for_empty_and_memory_paths() {
        assert_eq!(
            requested_db_file(Path::new(":memory:")),
            PathBuf::from(":memory:")
        );
        assert_eq!(requested_db_file(Path::new("")), PathBuf::from(":memory:"));
    }
}
