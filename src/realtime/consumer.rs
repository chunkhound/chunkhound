//! Milestone 2: the realtime consumer runtime and its PyO3 surface.
//!
//! [`ConsumerRuntime`] is the pure-Rust engine: it owns the Milestone 1
//! [`RealtimeConsumerCore`] and drives it against the outside world through two
//! traits, so the whole loop is testable with fakes and no Python interpreter:
//!
//! - [`BatchRunner`] runs one batch (release the database, run the pipeline,
//!   reconnect). The production implementation calls the shared Rust pipeline
//!   run core with Python parse/embed callbacks.
//! - [`FolderExpander`] reconciles a folder request into files to change and
//!   files to delete, using Python's existing folder discovery so filtering
//!   rules cannot drift.
//!
//! Concurrency: the core sits behind its own `Mutex`, held only for the brief
//! `poll` / `on_event` / `on_run_finished` calls, never across a batch run. A
//! producer thread therefore keeps feeding events (they accumulate for the next
//! batch) while the worker runs a batch — exactly the Python consumer's
//! behavior, where events arrive while a run is in progress.
//!
//! [`RustRealtimeConsumer`] is the thin PyO3 wrapper: a thread-safe
//! `submit_event`, a worker thread that polls and runs batches, and a compact
//! status snapshot. The worker thread is what lets the watchdog thread, the
//! Watchman adapter and the polling task push events directly, with no
//! `asyncio` hop.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::state_machine::{RealtimeConsumerConfig, RealtimeConsumerCore};
use super::types::{
    Batch, EventKind, ResyncRequest, RunOutcome, Stats, SubmitOutcome, SubmitRejectReason,
};
use crate::cancellation::PipelineCancellationToken;

/// Upper bound on the failed-path list reported in the compact status, so a
/// long-running daemon with many failures cannot bloat the status payload.
const FAILED_PATHS_STATUS_LIMIT: usize = 50;

// ── Clock ───────────────────────────────────────────────────────────

/// Injected clock, in seconds since the Unix epoch. Tests drive time directly.
pub trait Clock: Send + Sync {
    fn now(&self) -> f64;
}

/// Production clock reading the wall clock.
#[derive(Debug, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }
}

// ── Callback traits ─────────────────────────────────────────────────

/// Runs one batch and reports its outcome. The production adapter performs the
/// database handover around the shared pipeline run core; tests use a fake.
///
/// `cancel` is the cancellation token for this one pipeline run. The runner
/// must hand it to the pipeline (`cancellation_token=…`) so a `stop()` during a
/// long run aborts it instead of blocking the join. A token is single-use: the
/// runtime creates a fresh one per `run` call.
pub trait BatchRunner: Send + Sync {
    fn run(&self, batch: &Batch, cancel: &PipelineCancellationToken) -> RunOutcome;
}

/// Expands a folder reconcile request into `(files_to_change,
/// files_to_delete)`. The production adapter calls Python's folder discovery
/// and reads the database rows under the prefix.
pub trait FolderExpander: Send + Sync {
    fn expand(&self, dir: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>), String>;
}

/// A folder expander that reports no files. Used when folder expansion is not
/// wired (tests, and daemons that never see folder events).
pub struct NoopFolderExpander;

impl FolderExpander for NoopFolderExpander {
    fn expand(&self, _dir: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>), String> {
        Ok((Vec::new(), Vec::new()))
    }
}

// ── Status snapshot ─────────────────────────────────────────────────

/// Compact status the wrapper reports to `daemon_status`.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsumerStatus {
    /// Derived activity state: `idle`, `collecting`, `running` or `stopped`.
    /// `releasing` is layered on by the Python adapter while it holds the
    /// database for a batch.
    pub state: String,
    pub pending: usize,
    pub in_flight: usize,
    pub retries: u64,
    pub failed: usize,
    /// Distinct paths recorded as failed, bounded for the status payload.
    pub failed_paths: Vec<String>,
    pub suppressed_duplicates: u64,
    pub last_batch_size: usize,
    pub last_batch_age_seconds: Option<f64>,
    pub last_batch_outcome: Option<String>,
    pub event_buffer_len: usize,
    pub accepted_events: u64,
    pub dropped_events: u64,
    pub overflow_bursts: u64,
    pub batches_run: u64,
    pub started: bool,
    pub stopped: bool,
    pub last_error: Option<String>,
}

// ── Runtime ─────────────────────────────────────────────────────────

/// The consumer engine. All entry points take `&self`; the core lock is only
/// ever held for the brief state-machine calls.
pub struct ConsumerRuntime {
    core: Mutex<RealtimeConsumerCore>,
    max_files: usize,
    runner: Arc<dyn BatchRunner>,
    folder: Mutex<Box<dyn FolderExpander>>,
    clock: Arc<dyn Clock>,
    stopping: AtomicBool,
    started: AtomicBool,
    batches_run: AtomicU64,
    last_error: Mutex<Option<String>>,
    /// The cancellation token of the pipeline run currently in flight, if any.
    /// `stop()` cancels it so a long run aborts instead of blocking the join.
    current_cancel: Mutex<Option<PipelineCancellationToken>>,
}

impl ConsumerRuntime {
    pub fn new(
        config: RealtimeConsumerConfig,
        runner: Arc<dyn BatchRunner>,
        folder: Box<dyn FolderExpander>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let max_files = config.max_files.max(1);
        ConsumerRuntime {
            core: Mutex::new(RealtimeConsumerCore::new(config)),
            max_files,
            runner,
            folder: Mutex::new(folder),
            clock,
            stopping: AtomicBool::new(false),
            started: AtomicBool::new(false),
            batches_run: AtomicU64::new(0),
            last_error: Mutex::new(None),
            current_cancel: Mutex::new(None),
        }
    }

    pub fn now(&self) -> f64 {
        self.clock.now()
    }

    /// Hand one event to the core. Thread-safe and non-blocking while a batch
    /// is running: the core lock is held only for the push.
    pub fn submit_event(&self, kind: EventKind, path: impl Into<PathBuf>) -> SubmitOutcome {
        let now = self.now();
        self.core.lock().unwrap().on_event(kind, path, now)
    }

    /// Poll once and, when a batch is ready, run it and report the outcome.
    /// Returns `true` when a batch was run. Safe to call from the worker thread.
    pub fn step(&self) -> bool {
        // A shutdown that raced in before this call must not start a new batch.
        if self.is_stopping() {
            return false;
        }
        let Some(batch) = self.poll_batch() else {
            return false;
        };
        let outcome = self.execute(&batch);
        self.finish_batch(batch.id, outcome);
        self.batches_run.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Poll the core for the next batch (holds the core lock only for the poll).
    fn poll_batch(&self) -> Option<Batch> {
        let now = self.now();
        self.core.lock().unwrap().poll(now)
    }

    /// Report a finished batch to the core.
    fn finish_batch(&self, batch_id: u64, outcome: RunOutcome) {
        let now = self.now();
        let _ = self
            .core
            .lock()
            .unwrap()
            .on_run_finished(batch_id, outcome, now);
    }

    /// Run one pipeline batch under a fresh cancellation token, registering the
    /// token so [`Self::stop`] can cancel it while it is in flight.
    ///
    /// A token is single-use (see `crate::cancellation`), so each runner call
    /// gets its own. The registration and the `stopping` re-check are ordered so
    /// a `stop()` racing in either before or after registration still cancels
    /// the run: `stop()` cancels whatever token is registered, and a run that
    /// registers after `stopping` was set cancels its own token here.
    fn run_with_cancel(&self, batch: &Batch) -> RunOutcome {
        let token = PipelineCancellationToken::default();
        {
            let mut guard = self.current_cancel.lock().unwrap();
            *guard = Some(token.clone());
        }
        if self.is_stopping() {
            token.stop.cancel();
        }
        let outcome = self.runner.run(batch, &token);
        self.current_cancel.lock().unwrap().take();
        outcome
    }

    /// Run a batch: expand its folders, execute deletes once, then run the
    /// changes in chunks of `max_files`, releasing the database between chunks.
    /// No core lock is held here, so the producer keeps feeding events.
    fn execute(&self, batch: &Batch) -> RunOutcome {
        let mut changes: Vec<PathBuf> = batch.files_to_change.clone();
        let mut deletes: Vec<PathBuf> = batch.files_to_delete.clone();

        // Folder expansion. A failed expansion is reported, not swallowed: the
        // caller turns it into a run failure so the retry budget applies.
        for dir in &batch.dirs_to_index {
            match self.folder.lock().unwrap().expand(dir) {
                Ok((mut c, mut d)) => {
                    changes.append(&mut c);
                    deletes.append(&mut d);
                }
                Err(message) => {
                    self.set_error(format!("folder expansion failed for {dir:?}: {message}"));
                    return RunOutcome::Failed;
                }
            }
        }
        // A dir_delete removes the whole subtree by prefix.
        for dir in &batch.dirs_to_delete {
            deletes.push(dir.clone());
        }

        // Deletes run once, before the changes, so cleanup cannot fight the
        // chunked writes.
        if !deletes.is_empty() {
            let delete_batch = Batch {
                id: batch.id,
                files_to_change: Vec::new(),
                files_to_delete: deletes,
                dirs_to_index: Vec::new(),
                dirs_to_delete: Vec::new(),
            };
            let outcome = self.run_with_cancel(&delete_batch);
            if outcome != RunOutcome::Done {
                return outcome;
            }
        }

        if changes.is_empty() {
            return RunOutcome::Done;
        }

        // `plan_chunks` is the single source of the chunking rule. The change
        // list is already complete here, so pass an empty pending list.
        let chunks = RealtimeConsumerCore::plan_chunks(&changes, &[], self.max_files);
        for chunk in chunks {
            let chunk_batch = Batch {
                id: batch.id,
                files_to_change: chunk.files,
                files_to_delete: Vec::new(),
                dirs_to_index: Vec::new(),
                dirs_to_delete: Vec::new(),
            };
            let outcome = self.run_with_cancel(&chunk_batch);
            if outcome != RunOutcome::Done {
                return outcome;
            }
        }
        RunOutcome::Done
    }

    /// Request a stop: no new batch starts and the in-flight pipeline run, if
    /// any, is cancelled through its token.
    pub fn stop(&self) {
        self.stopping.store(true, Ordering::SeqCst);
        let in_flight = self.current_cancel.lock().unwrap().clone();
        if let Some(token) = in_flight {
            token.stop.cancel();
        }
    }

    pub fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::SeqCst)
    }

    pub fn mark_started(&self) {
        self.started.store(true, Ordering::SeqCst);
    }

    pub fn set_error(&self, message: String) {
        *self.last_error.lock().unwrap() = Some(message);
    }

    /// Take the resync requests the core raised, clearing them.
    pub fn take_resync_requests(&self) -> Vec<ResyncRequest> {
        self.core.lock().unwrap().take_resync_requests()
    }

    pub fn complete_overflow_burst(&self, success: bool) {
        let now = self.now();
        self.core
            .lock()
            .unwrap()
            .complete_overflow_burst(success, now);
    }

    /// Current status snapshot.
    pub fn status(&self) -> ConsumerStatus {
        let (stats, failed_paths): (Stats, Vec<PathBuf>) = {
            let core = self.core.lock().unwrap();
            (core.stats(self.now()), core.failed_paths())
        };
        let stopped = self.is_stopping();
        let state = if stopped {
            "stopped"
        } else if stats.in_flight > 0 {
            "running"
        } else if stats.pending > 0 || stats.event_buffer_len > 0 {
            "collecting"
        } else {
            "idle"
        };
        ConsumerStatus {
            state: state.to_string(),
            pending: stats.pending,
            in_flight: stats.in_flight,
            retries: stats.retries,
            failed: stats.failed,
            failed_paths: failed_paths
                .into_iter()
                .take(FAILED_PATHS_STATUS_LIMIT)
                .map(|p| p.to_string_lossy().to_string())
                .collect(),
            suppressed_duplicates: stats.suppressed_duplicates,
            last_batch_size: stats.last_batch_size,
            last_batch_age_seconds: stats.last_batch_age_seconds,
            last_batch_outcome: stats
                .last_batch_outcome
                .map(outcome_name)
                .map(str::to_string),
            event_buffer_len: stats.event_buffer_len,
            accepted_events: stats.accepted_events,
            dropped_events: stats.dropped_events,
            overflow_bursts: stats.overflow_bursts,
            batches_run: self.batches_run.load(Ordering::Relaxed),
            started: self.started.load(Ordering::SeqCst),
            stopped,
            last_error: self.last_error.lock().unwrap().clone(),
        }
    }
}

// ── Event-kind parsing (shared by the PyO3 surface) ─────────────────

/// Parse a producer event type into an [`EventKind`]. Unknown types (including
/// watchdog's `moved`) are ignored by returning `None`.
pub fn parse_event_kind(event_type: &str) -> Option<EventKind> {
    match event_type {
        "created" => Some(EventKind::Created),
        "modified" => Some(EventKind::Modified),
        "deleted" => Some(EventKind::Deleted),
        "dir_created" => Some(EventKind::DirCreated),
        "dir_deleted" => Some(EventKind::DirDeleted),
        _ => None,
    }
}

fn reject_reason(reason: SubmitRejectReason) -> &'static str {
    match reason {
        SubmitRejectReason::QueueFull => "queue_full",
    }
}

/// Stable string name for a run outcome, shared by the status payload and the
/// Python callback's return-value parsing.
fn outcome_name(outcome: RunOutcome) -> &'static str {
    match outcome {
        RunOutcome::Done => "done",
        RunOutcome::DatabaseBusy => "database_busy",
        RunOutcome::Failed => "failed",
        RunOutcome::Cancelled => "cancelled",
    }
}

// ── PyO3 surface ────────────────────────────────────────────────────

/// Python-facing worker-thread wrapper around [`ConsumerRuntime`].
///
/// `submit_event(kind, path)` is thread-safe and needs no event loop. The
/// worker thread added by `start()` polls the core and runs batches through the
/// Python `runner` callback.
#[pyclass]
pub struct RustRealtimeConsumer {
    inner: Arc<ConsumerRuntime>,
    worker: Mutex<Option<JoinHandle<()>>>,
    poll_interval_seconds: f64,
}

#[pymethods]
impl RustRealtimeConsumer {
    /// Build the consumer.
    ///
    /// * `runner` — a Python callable `runner(batch: dict) -> str` returning
    ///   `"done"`, `"database_busy"` or `"failed"`. It owns the database
    ///   handover around one pipeline run.
    /// * `folder_discovery` — a Python callable `folder_discovery(dir: str) ->
    ///   list[str]` returning the files under `dir` that need indexing (Python's
    ///   existing folder discovery). May be `None`.
    /// * `max_files` / `max_wait_seconds` — flush triggers.
    #[new]
    #[pyo3(signature = (runner, folder_discovery=None, max_files=None, max_wait_seconds=None, poll_interval_seconds=0.1))]
    fn new(
        runner: Py<PyAny>,
        folder_discovery: Option<Py<PyAny>>,
        max_files: Option<usize>,
        max_wait_seconds: Option<f64>,
        poll_interval_seconds: f64,
    ) -> PyResult<Self> {
        let mut config = RealtimeConsumerConfig::default();
        if let Some(max_files) = max_files {
            config.max_files = max_files.max(1);
        }
        if let Some(max_wait) = max_wait_seconds {
            config.max_wait_seconds = max_wait;
        }
        let runner: Arc<dyn BatchRunner> = Arc::new(PyBatchRunner { callback: runner });
        let folder: Box<dyn FolderExpander> = match folder_discovery {
            Some(cb) => Box::new(PyFolderExpander { callback: cb }),
            None => Box::new(NoopFolderExpander),
        };
        let runtime = Arc::new(ConsumerRuntime::new(
            config,
            runner,
            folder,
            Arc::new(SystemClock),
        ));
        Ok(RustRealtimeConsumer {
            inner: runtime,
            worker: Mutex::new(None),
            poll_interval_seconds: poll_interval_seconds.max(0.001),
        })
    }

    /// Submit one event. Returns `(accepted, reason)`.
    fn submit_event(&self, event_type: &str, path: &str) -> PyResult<(bool, Option<String>)> {
        let Some(kind) = parse_event_kind(event_type) else {
            // Unknown/ignored event types are accepted no-ops so the producer
            // status counters keep their meaning.
            return Ok((true, None));
        };
        let outcome = self.inner.submit_event(kind, PathBuf::from(path));
        Ok((
            outcome.accepted,
            outcome.reason.map(|r| reject_reason(r).to_string()),
        ))
    }

    /// Start the worker thread. Idempotent.
    fn start(&self) -> PyResult<()> {
        let mut guard = self.worker.lock().unwrap();
        if guard.is_some() {
            return Ok(());
        }
        self.inner.mark_started();
        let inner = Arc::clone(&self.inner);
        let interval = Duration::from_secs_f64(self.poll_interval_seconds);
        let handle = thread::Builder::new()
            .name("rust-realtime-consumer".to_string())
            .spawn(move || loop {
                if inner.is_stopping() {
                    break;
                }
                inner.step();
                thread::sleep(interval);
            })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        *guard = Some(handle);
        Ok(())
    }

    /// Stop the worker thread and join it.
    ///
    /// Releases the GIL around the join so the worker can run its Python batch
    /// callback and observe the cancelled in-flight pipeline run; holding the
    /// GIL here would deadlock against a worker that needs it.
    fn stop(&self, py: Python<'_>) {
        self.inner.stop();
        let handle = self.worker.lock().unwrap().take();
        if let Some(handle) = handle {
            py.allow_threads(|| {
                let _ = handle.join();
            });
        }
    }

    /// Run one poll/run cycle synchronously on the caller's thread. Used by
    /// tests and by callers that drive the loop themselves.
    fn run_pending(&self) -> PyResult<bool> {
        Ok(self.inner.step())
    }

    /// Compact status snapshot as a dict.
    fn status(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let status = self.inner.status();
        let dict = PyDict::new_bound(py);
        dict.set_item("state", status.state)?;
        dict.set_item("pending", status.pending)?;
        dict.set_item("in_flight", status.in_flight)?;
        dict.set_item("retries", status.retries)?;
        dict.set_item("failed", status.failed)?;
        dict.set_item("failed_paths", status.failed_paths)?;
        dict.set_item("suppressed_duplicates", status.suppressed_duplicates)?;
        dict.set_item("last_batch_size", status.last_batch_size)?;
        dict.set_item("last_batch_age_seconds", status.last_batch_age_seconds)?;
        dict.set_item("last_batch_outcome", status.last_batch_outcome)?;
        dict.set_item("event_buffer_len", status.event_buffer_len)?;
        dict.set_item("accepted_events", status.accepted_events)?;
        dict.set_item("dropped_events", status.dropped_events)?;
        dict.set_item("overflow_bursts", status.overflow_bursts)?;
        dict.set_item("batches_run", status.batches_run)?;
        dict.set_item("started", status.started)?;
        dict.set_item("stopped", status.stopped)?;
        dict.set_item("last_error", status.last_error)?;
        Ok(dict.into())
    }
}

/// Adapter turning a Python callable into a [`BatchRunner`].
struct PyBatchRunner {
    callback: Py<PyAny>,
}

impl BatchRunner for PyBatchRunner {
    fn run(&self, batch: &Batch, cancel: &PipelineCancellationToken) -> RunOutcome {
        Python::with_gil(|py| {
            let cancel_obj = match Py::new(py, cancel.clone()) {
                Ok(obj) => obj,
                Err(err) => {
                    log::warn!("realtime consumer: cancellation token build failed: {err}");
                    return RunOutcome::Failed;
                }
            };
            let dict = match batch_to_dict(py, batch, &cancel_obj) {
                Ok(dict) => dict,
                Err(err) => {
                    log::warn!("realtime consumer: batch dict build failed: {err}");
                    return RunOutcome::Failed;
                }
            };
            match self.callback.bind(py).call1((dict,)) {
                Ok(result) => parse_outcome(&result),
                Err(err) => {
                    log::warn!("realtime consumer: batch runner raised: {err}");
                    RunOutcome::Failed
                }
            }
        })
    }
}

/// Adapter turning a Python folder-discovery callable into a [`FolderExpander`].
struct PyFolderExpander {
    callback: Py<PyAny>,
}

impl FolderExpander for PyFolderExpander {
    fn expand(&self, dir: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>), String> {
        Python::with_gil(|py| {
            let result = self
                .callback
                .bind(py)
                .call1((dir.to_string_lossy().to_string(),))
                .map_err(|err| err.to_string())?;
            // The discovery callback reconciles the folder: `files` are the
            // on-disk files that need indexing (changes), `deletes` are the
            // database rows under the prefix that are no longer on disk. A
            // bare list is accepted as the changes-only form.
            let (files_obj, deletes_obj) = match result.downcast::<PyDict>() {
                Ok(dict) => (
                    dict.get_item("files").map_err(|err| err.to_string())?,
                    dict.get_item("deletes").map_err(|err| err.to_string())?,
                ),
                Err(_) => (Some(result), None),
            };
            let files = extract_paths(files_obj.as_ref()).map_err(|err| err.to_string())?;
            let deletes = extract_paths(deletes_obj.as_ref()).map_err(|err| err.to_string())?;
            Ok((files, deletes))
        })
    }
}

/// Extract a `Vec<PathBuf>` from an optional Python list of path strings.
fn extract_paths(value: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<PathBuf>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_none() {
        return Ok(Vec::new());
    }
    let list = value.downcast::<PyList>()?;
    let mut paths = Vec::with_capacity(list.len());
    for item in list.iter() {
        paths.push(PathBuf::from(item.extract::<String>()?));
    }
    Ok(paths)
}

fn batch_to_dict<'py>(
    py: Python<'py>,
    batch: &Batch,
    cancel: &Py<PipelineCancellationToken>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new_bound(py);
    dict.set_item("id", batch.id)?;
    dict.set_item(
        "files_to_change",
        paths_to_list(py, &batch.files_to_change)?,
    )?;
    dict.set_item(
        "files_to_delete",
        paths_to_list(py, &batch.files_to_delete)?,
    )?;
    dict.set_item("dirs_to_index", paths_to_list(py, &batch.dirs_to_index)?)?;
    dict.set_item("dirs_to_delete", paths_to_list(py, &batch.dirs_to_delete)?)?;
    // The batch's one pipeline run must observe a `stop()`: the token is handed
    // to the Python runner, which passes it to the shared pipeline run core.
    dict.set_item("cancellation_token", cancel)?;
    Ok(dict)
}

fn paths_to_list<'py>(py: Python<'py>, paths: &[PathBuf]) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<String> = paths
        .iter()
        .map(|p| p.to_string_lossy().to_string())
        .collect();
    Ok(PyList::new_bound(py, items))
}

fn parse_outcome(value: &Bound<'_, PyAny>) -> RunOutcome {
    let text: String = value.extract().unwrap_or_default();
    match text.as_str() {
        "database_busy" | "busy" => RunOutcome::DatabaseBusy,
        "failed" | "error" => RunOutcome::Failed,
        "cancelled" => RunOutcome::Cancelled,
        _ => RunOutcome::Done,
    }
}
