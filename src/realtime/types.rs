//! Shared types for the realtime consumer core.
//!
//! The timing and capacity constants are copied by hand from the Python
//! realtime service (`chunkhound/services/realtime/service.py` and
//! `pipeline.py`); the doc comment on each names its Python source so the two
//! sides can be checked against each other when either changes.

use std::path::PathBuf;

/// Bounded event buffer capacity. Matches the Python `_EVENT_QUEUE_MAXSIZE`
/// (service.py:82) so overflow behavior is unchanged.
pub const EVENT_BUFFER_CAPACITY: usize = 1000;
/// An identical event type for the same path inside this window is a duplicate.
/// Mirrors the Python `_EVENT_DEDUP_WINDOW_SECONDS` (service.py:80).
pub const EVENT_DEDUP_WINDOW_SECONDS: f64 = 2.0;
/// A changed file becomes ready only after this long without new events.
/// Matches the Python `_debounce_delay` (service.py:181).
pub const DEBOUNCE_SECONDS: f64 = 0.5;
/// Base delay for the database-busy retry backoff (Python
/// `_RETRY_BASE_DELAY_SECONDS`, service.py:110).
pub const RETRY_BASE_DELAY_SECONDS: f64 = 0.1;
/// Retry budget shared by database-busy retries (Python `_MAX_RETRY_BUDGET`,
/// service.py:109).
pub const MAX_RETRY_BUDGET: u32 = 5;
/// Default flush trigger: number of ready files.
pub const DEFAULT_MAX_FILES: usize = 100;
/// Default flush trigger: age of the oldest pending file, in seconds.
pub const DEFAULT_MAX_WAIT_SECONDS: f64 = 3.0;
/// Upper bound on the dedup history, mirroring the Python `len == 1000` cleanup
/// threshold and `_EVENT_HISTORY_RETENTION_SECONDS` = 10 s retention window
/// (pipeline.py:1249-1250).
pub const EVENT_HISTORY_CAPACITY: usize = 1000;
/// Retention window for the dedup history, mirroring the Python
/// `_EVENT_HISTORY_RETENTION_SECONDS` = 10 s (pipeline.py:1250). Entries older
/// than this are dropped from the history once it exceeds
/// `EVENT_HISTORY_CAPACITY`; a burst entirely inside the window frees nothing.
pub const EVENT_HISTORY_RETENTION_SECONDS: f64 = 10.0;

/// A filesystem event kind accepted by [`super::RealtimeConsumerCore::on_event`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    Created,
    Modified,
    Deleted,
    DirCreated,
    DirDeleted,
}

/// A queued unit of work, mirroring the Python `RealtimeMutation.operation`
/// values that survive into the Rust consumer. `scan` collapses to
/// [`Operation::Change`] and the Python `embed` operation disappears: embedding
/// happens inside the batch run from Milestone 2 on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Operation {
    /// Index a file's current content (Python `change` and `scan`).
    Change,
    /// Remove a file's rows (Python `delete`).
    Delete,
    /// Reconcile a directory (Python `dir_index`).
    DirIndex,
    /// Remove a directory subtree (Python `dir_delete`).
    DirDelete,
}

impl Operation {
    /// Priority used to order entries inside a batch. Deletes drain first, as
    /// in the Python priority queue (`_MUTATION_PRIORITIES`).
    pub fn priority(self) -> u8 {
        match self {
            Operation::Delete | Operation::DirDelete => 0,
            Operation::Change | Operation::DirIndex => 1,
        }
    }
}

/// Outcome of a batch run, reported through
/// [`super::RealtimeConsumerCore::on_run_finished`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunOutcome {
    /// The run completed.
    Done,
    /// The database was temporarily unavailable (compaction or a Rust run).
    DatabaseBusy,
    /// The run failed.
    Failed,
    /// The run was cancelled by a shutdown request before it finished. The
    /// batch is not requeued and its paths are not recorded as failed: the
    /// consumer is stopping, so there is nothing left to retry.
    Cancelled,
}

/// A batch of work handed to the pipeline runner.
///
/// `files_to_change` and `files_to_delete` list absolute paths; `dirs_to_index`
/// and `dirs_to_delete` list folder prefixes whose expansion belongs to
/// Milestone 2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    /// Monotonic batch identifier, echoed back in `on_run_finished`.
    pub id: u64,
    pub files_to_change: Vec<PathBuf>,
    pub files_to_delete: Vec<PathBuf>,
    pub dirs_to_index: Vec<PathBuf>,
    pub dirs_to_delete: Vec<PathBuf>,
}

impl Batch {
    /// Number of entries in the batch (files and directories).
    pub fn len(&self) -> usize {
        self.files_to_change.len()
            + self.files_to_delete.len()
            + self.dirs_to_index.len()
            + self.dirs_to_delete.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Result of handing an event to the consumer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmitOutcome {
    pub accepted: bool,
    /// Set when the event was refused.
    pub reason: Option<SubmitRejectReason>,
}

impl SubmitOutcome {
    pub fn accepted() -> Self {
        SubmitOutcome {
            accepted: true,
            reason: None,
        }
    }
}

/// Why an event was refused by the event buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitRejectReason {
    /// The bounded event buffer was full.
    QueueFull,
}

/// A request for a backend-neutral reconciliation scan. Overflow and
/// loss-of-sync requests are coalesced by the caller from Milestone 2 on; the
/// core only records them.
#[derive(Clone, Debug, PartialEq)]
pub struct ResyncRequest {
    pub reason: String,
    /// Number of events dropped by the burst that triggered this request.
    pub dropped_events: u64,
    /// Index of the overflow burst, counted from the first one.
    pub overflow_burst: u64,
    pub sample_event: Option<EventKind>,
    pub sample_path: Option<PathBuf>,
}

/// Overflow-burst bookkeeping exposed for status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverflowState {
    Idle,
    Reconciling,
    Failed,
}

/// Snapshot of the overflow burst state.
#[derive(Clone, Debug, PartialEq)]
pub struct OverflowSnapshot {
    pub state: OverflowState,
    pub burst_count: u64,
    pub current_burst_dropped: u64,
    pub last_burst_dropped: u64,
    pub last_started_at: Option<f64>,
    pub last_cleared_at: Option<f64>,
    pub sample_event: Option<EventKind>,
    pub sample_path: Option<PathBuf>,
}

/// A scheduled retry after a database-busy run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetryPlan {
    /// Attempt number, counting from 1.
    pub attempt: u32,
    /// Delay before the retry becomes ready, in seconds (base × 2^n × jitter).
    pub delay_seconds: f64,
}

/// Decision returned by `on_run_finished`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunFinished {
    /// Set when the batch was requeued for a retry.
    pub retry: Option<RetryPlan>,
    /// Set when the run failed outright or its retry budget was exhausted: the
    /// batch paths were recorded as failed.
    pub failed: bool,
}

impl RunFinished {
    /// A run outcome that produced neither a retry nor a failure.
    pub fn settled() -> Self {
        RunFinished {
            retry: None,
            failed: false,
        }
    }
}

/// Counters the status model reports. `last_batch_age_seconds` is `None` until
/// the first batch has started.
#[derive(Clone, Debug, PartialEq)]
pub struct Stats {
    pub pending: usize,
    /// Pending entries by operation, for the full status model (M4a): the
    /// `pending_mutations` counts of the old Python snapshot, minus the
    /// `embed` operation that no longer exists separate from a run.
    pub pending_changes: usize,
    pub pending_deletes: usize,
    pub pending_folders: usize,
    pub in_flight: usize,
    pub suppressed_duplicates: u64,
    pub retries: u64,
    /// Distinct paths recorded as failed since the consumer started. Never
    /// cleared on a later success; matches Python's `failed_files` count
    /// (service.py:566). Entries may be directory prefixes as well as file
    /// paths, because a failed folder batch records its prefix too — see
    /// `record_failed`.
    pub failed: usize,
    pub last_batch_size: usize,
    /// Composition of the most recently started batch (core counts; folder
    /// expansion additions are runtime-side and not included).
    pub last_batch_files_to_change: usize,
    pub last_batch_files_to_delete: usize,
    pub last_batch_dirs: usize,
    pub last_batch_age_seconds: Option<f64>,
    pub last_batch_started_at: Option<f64>,
    /// Duration of the most recently finished batch attempt. Updated whenever
    /// a run reports an outcome; `None` until the first batch finishes.
    pub last_batch_duration_seconds: Option<f64>,
    pub last_batch_outcome: Option<RunOutcome>,
    /// Age of the oldest pending entry; the age flush trigger is measured
    /// from it.
    pub oldest_pending_age_seconds: Option<f64>,
    /// Earliest epoch at which the age trigger could next fire. `None` when
    /// nothing is pending.
    pub next_flush_at: Option<f64>,
    pub event_buffer_len: usize,
    /// Effective bounded-buffer capacity the consumer was built with; the
    /// single source for the status `event_queue.maxsize` field.
    pub event_buffer_capacity: usize,
    pub accepted_events: u64,
    pub dropped_events: u64,
    pub overflow_bursts: u64,
    pub overflow_state: OverflowState,
}

/// One chunk of a folder expansion's change list.
///
/// The runner releases the database between chunks, so a large folder does not
/// hold the database for its whole run. `release_database_after` is `true` for
/// every chunk except the last.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangeChunk {
    pub files: Vec<PathBuf>,
    pub release_database_after: bool,
}
