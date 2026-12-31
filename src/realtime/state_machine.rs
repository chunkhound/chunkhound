//! The realtime consumer state machine.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};

use super::types::{
    Batch, ChangeChunk, EventKind, Operation, OverflowSnapshot, OverflowState, ResyncRequest,
    RetryPlan, RunFinished, RunOutcome, Stats, SubmitOutcome, SubmitRejectReason, DEBOUNCE_SECONDS,
    DEFAULT_MAX_FILES, DEFAULT_MAX_WAIT_SECONDS, EVENT_BUFFER_CAPACITY, EVENT_DEDUP_WINDOW_SECONDS,
    EVENT_HISTORY_CAPACITY, EVENT_HISTORY_RETENTION_SECONDS, MAX_RETRY_BUDGET,
    RETRY_BASE_DELAY_SECONDS,
};

/// Tunables for the consumer core. Defaults match the Python consumer and the
/// plan's default flush triggers.
#[derive(Clone, Debug)]
pub struct RealtimeConsumerConfig {
    /// Flush when this many files are ready.
    pub max_files: usize,
    /// Flush when the oldest pending file has waited this long, in seconds.
    pub max_wait_seconds: f64,
    /// Quiet period before a changed file becomes ready.
    pub debounce_seconds: f64,
    /// Window in which an identical event for the same path is a duplicate.
    pub dedup_window_seconds: f64,
    /// Capacity of the bounded event buffer.
    pub event_buffer_capacity: usize,
    /// Base delay for the database-busy retry backoff.
    pub retry_base_delay_seconds: f64,
    /// Retry budget shared by database-busy retries.
    pub max_retry_budget: u32,
    /// Seed for the retry jitter. Fixed by default so runs are reproducible.
    pub jitter_seed: u64,
}

impl Default for RealtimeConsumerConfig {
    fn default() -> Self {
        RealtimeConsumerConfig {
            max_files: DEFAULT_MAX_FILES,
            max_wait_seconds: DEFAULT_MAX_WAIT_SECONDS,
            debounce_seconds: DEBOUNCE_SECONDS,
            dedup_window_seconds: EVENT_DEDUP_WINDOW_SECONDS,
            event_buffer_capacity: EVENT_BUFFER_CAPACITY,
            retry_base_delay_seconds: RETRY_BASE_DELAY_SECONDS,
            max_retry_budget: MAX_RETRY_BUDGET,
            jitter_seed: 0x9E3779B97F4A7C15,
        }
    }
}

/// A bounded, thread-agnostic event buffer entry.
#[derive(Clone, Debug)]
struct BufferedEvent {
    kind: EventKind,
    path: PathBuf,
    at: f64,
}

/// A queued unit of work waiting to enter a batch.
#[derive(Clone, Debug)]
struct PendingEntry {
    operation: Operation,
    /// When the path first entered the queue; the age trigger is measured from
    /// here.
    first_queued_at: f64,
    /// Earliest time the entry may enter a batch: `last_write + debounce` for a
    /// changed file, the arrival time for a delete or a folder request, and
    /// `now + delay` for a retried batch.
    ready_at: f64,
    /// Whether later writes refresh `ready_at` with the debounce delay. True
    /// for a normal debounced write; false for a follow-up drained from a
    /// reservation, because Python never debounces a follow-up.
    debounce_pending: bool,
    retry_count: u32,
}

/// A recorded folder reconcile request. One per prefix; the latest wins.
#[derive(Clone, Debug)]
struct FolderRequest {
    prefix: PathBuf,
    operation: Operation,
    /// Earliest time the request may enter a batch. The arrival time for a
    /// fresh request, `now + delay` for one requeued after a busy database.
    ready_at: f64,
    /// Failed database-busy attempts for this request. A batch carrying only
    /// folder requests has no file entries, so the request carries its own
    /// retry state and the budget is measured from it too.
    retry_count: u32,
}

/// The batch currently being run, with the bookkeeping needed to requeue it.
#[derive(Clone, Debug)]
struct InFlightBatch {
    batch: Batch,
    entries: Vec<(PathBuf, PendingEntry)>,
    folders: Vec<FolderRequest>,
}

/// Deterministic jitter source for retry backoff (Python
/// `random.uniform(0.75, 1.25)`). A seeded xorshift keeps the core reproducible
/// in tests while still spreading retries in production.
#[derive(Clone, Debug)]
struct Jitter {
    state: u64,
}

impl Jitter {
    fn new(seed: u64) -> Self {
        // Avoid the zero fixed point of xorshift.
        Jitter { state: seed | 1 }
    }

    fn factor(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        let unit = (x >> 11) as f64 / (1u64 << 53) as f64;
        0.75 + unit * 0.5
    }
}

/// The realtime consumer core.
///
/// Owns the bounded event buffer, per-path debounce, the batch accumulator and
/// the retry bookkeeping. It performs no I/O: every decision is a function of
/// the events and timestamps it is given.
///
/// Which paths belong to the running batch is read straight from `in_flight`,
/// and paths that need a follow-up write are held in `reserved_follow_ups`
/// until the next poll moves them into `pending`. Neither outlives the work it
/// describes, so no per-path history accumulates.
pub struct RealtimeConsumerCore {
    config: RealtimeConsumerConfig,
    jitter: Jitter,

    event_buffer: VecDeque<BufferedEvent>,
    recent_events: HashMap<PathBuf, (EventKind, f64)>,

    pending: BTreeMap<PathBuf, PendingEntry>,
    folder_requests: Vec<FolderRequest>,
    in_flight: Option<InFlightBatch>,
    reserved_follow_ups: BTreeSet<PathBuf>,

    overflow_state: OverflowState,
    overflow_burst_count: u64,
    overflow_current_burst_dropped: u64,
    overflow_last_burst_dropped: u64,
    overflow_sample: Option<(EventKind, PathBuf)>,
    overflow_last_started_at: Option<f64>,
    overflow_last_cleared_at: Option<f64>,
    resync_requests: Vec<ResyncRequest>,

    accepted_events: u64,
    dropped_events: u64,
    suppressed_duplicates: u64,
    retries: u64,
    /// Paths whose batch failed. Cumulative for the life of the consumer: a
    /// later success does not clear an entry, matching Python's `failed_files`
    /// set (service.py:175), which is cleared only when the service starts
    /// (startup.py:559). `Stats.failed` counts these distinct paths.
    failed: BTreeSet<PathBuf>,
    next_batch_id: u64,
    last_batch_size: usize,
    last_batch_files_to_change: usize,
    last_batch_files_to_delete: usize,
    last_batch_dirs: usize,
    last_batch_started_at: Option<f64>,
    last_batch_duration_seconds: Option<f64>,
    last_batch_outcome: Option<RunOutcome>,
}

impl RealtimeConsumerCore {
    pub fn new(config: RealtimeConsumerConfig) -> Self {
        let jitter = Jitter::new(config.jitter_seed);
        RealtimeConsumerCore {
            config,
            jitter,
            event_buffer: VecDeque::new(),
            recent_events: HashMap::new(),
            pending: BTreeMap::new(),
            folder_requests: Vec::new(),
            in_flight: None,
            reserved_follow_ups: BTreeSet::new(),
            overflow_state: OverflowState::Idle,
            overflow_burst_count: 0,
            overflow_current_burst_dropped: 0,
            overflow_last_burst_dropped: 0,
            overflow_sample: None,
            overflow_last_started_at: None,
            overflow_last_cleared_at: None,
            resync_requests: Vec::new(),
            accepted_events: 0,
            dropped_events: 0,
            suppressed_duplicates: 0,
            retries: 0,
            failed: BTreeSet::new(),
            next_batch_id: 1,
            last_batch_size: 0,
            last_batch_files_to_change: 0,
            last_batch_files_to_delete: 0,
            last_batch_dirs: 0,
            last_batch_started_at: None,
            last_batch_duration_seconds: None,
            last_batch_outcome: None,
        }
    }

    /// The producer hands off one event.
    ///
    /// The event goes into the bounded buffer. A push into a full buffer is
    /// refused with [`SubmitRejectReason::QueueFull`]; the core then records an
    /// overflow burst and raises a resync request, exactly as the Python
    /// `event_queue` bookkeeping does.
    pub fn on_event(
        &mut self,
        kind: EventKind,
        path: impl Into<PathBuf>,
        now: f64,
    ) -> SubmitOutcome {
        let path = path.into();
        if self.event_buffer.len() >= self.config.event_buffer_capacity {
            self.dropped_events += 1;
            self.record_overflow(kind, &path, now);
            return SubmitOutcome {
                accepted: false,
                reason: Some(SubmitRejectReason::QueueFull),
            };
        }
        self.event_buffer.push_back(BufferedEvent {
            kind,
            path,
            at: now,
        });
        self.accepted_events += 1;
        SubmitOutcome::accepted()
    }

    /// Drain the event buffer and, when a flush trigger has fired and no batch
    /// is running, return the next batch.
    ///
    /// Each call rebuilds the ready view by cloning and sorting the eligible
    /// pending entries. That is fine for Milestone 1; revisit it before
    /// Milestone 2 runs this hot.
    pub fn poll(&mut self, now: f64) -> Option<Batch> {
        self.drain_events();
        self.drain_reserved_follow_ups(now);

        if self.in_flight.is_some() {
            return None;
        }

        let mut ready: Vec<(PathBuf, PendingEntry)> = self
            .pending
            .iter()
            .filter(|(_, entry)| now >= entry.ready_at)
            .map(|(path, entry)| (path.clone(), entry.clone()))
            .collect();

        // Take only the folder requests whose retry backoff has elapsed; the
        // rest stay queued and are picked up by a later poll.
        let folders: Vec<FolderRequest> = self
            .folder_requests
            .iter()
            .filter(|request| now >= request.ready_at)
            .cloned()
            .collect();

        // Nothing can enter a batch in this poll. Returning early here also
        // keeps the triggers below from queuing an empty batch: an entry still
        // in its quiet period or retry backoff is not eligible, whatever its
        // age.
        if ready.is_empty() && folders.is_empty() {
            return None;
        }

        ready.sort_by(|a, b| {
            a.1.operation
                .priority()
                .cmp(&b.1.operation.priority())
                .then(a.1.first_queued_at.total_cmp(&b.1.first_queued_at))
                .then(a.0.cmp(&b.0))
        });

        let count_trigger = ready.len() >= self.config.max_files;
        // The age trigger is measured only over entries that are ready now. A
        // requeued entry keeps its old `first_queued_at`, so an entry still in
        // retry backoff can be past `max_wait_seconds` without being eligible,
        // and counting it would flush an empty batch.
        let age_trigger = ready
            .iter()
            .any(|(_, entry)| now - entry.first_queued_at >= self.config.max_wait_seconds);
        let folder_trigger = !folders.is_empty();

        if !(count_trigger || age_trigger || folder_trigger) {
            return None;
        }

        let take = ready.len().min(self.config.max_files);
        let chosen: Vec<(PathBuf, PendingEntry)> = ready.into_iter().take(take).collect();
        // Never start an empty batch: it would consume an id and set
        // `in_flight` with nothing to run.
        if chosen.is_empty() && folders.is_empty() {
            return None;
        }

        let mut files_to_change = Vec::new();
        let mut files_to_delete = Vec::new();
        for (path, entry) in &chosen {
            self.pending.remove(path);
            match entry.operation {
                Operation::Change => files_to_change.push(path.clone()),
                Operation::Delete => files_to_delete.push(path.clone()),
                Operation::DirIndex | Operation::DirDelete => {}
            }
        }

        // The folder requests in the batch were selected above; the rest stay
        // queued and are picked up by a later poll.
        self.folder_requests
            .retain(|request| now < request.ready_at);
        let mut dirs_to_index = Vec::new();
        let mut dirs_to_delete = Vec::new();
        for folder in &folders {
            match folder.operation {
                Operation::DirIndex => dirs_to_index.push(folder.prefix.clone()),
                Operation::DirDelete => dirs_to_delete.push(folder.prefix.clone()),
                _ => {}
            }
        }

        let id = self.next_batch_id;
        self.next_batch_id += 1;
        let batch = Batch {
            id,
            files_to_change,
            files_to_delete,
            dirs_to_index,
            dirs_to_delete,
        };

        self.last_batch_files_to_change = batch.files_to_change.len();
        self.last_batch_files_to_delete = batch.files_to_delete.len();
        self.last_batch_dirs = batch.dirs_to_index.len() + batch.dirs_to_delete.len();
        self.last_batch_size = batch.len();
        self.last_batch_started_at = Some(now);
        self.last_batch_duration_seconds = None;
        self.in_flight = Some(InFlightBatch {
            batch: batch.clone(),
            entries: chosen,
            folders,
        });
        Some(batch)
    }

    /// Report the outcome of the batch with `batch_id`.
    ///
    /// * *done* — clears the batch; reserved follow-ups are queued on the next
    ///   poll.
    /// * *database busy* — requeues the batch behind an exponential-backoff
    ///   delay, or records the paths as failed once the budget is exhausted.
    /// * *failed* — records the paths as failed.
    pub fn on_run_finished(&mut self, batch_id: u64, outcome: RunOutcome, now: f64) -> RunFinished {
        let Some(in_flight) = self.in_flight.take() else {
            return RunFinished::settled();
        };
        if in_flight.batch.id != batch_id {
            // A stale report for a batch that is no longer running: put the
            // current one back and ignore the report.
            self.in_flight = Some(in_flight);
            return RunFinished::settled();
        }

        if let Some(started) = self.last_batch_started_at {
            self.last_batch_duration_seconds = Some((now - started).max(0.0));
        }
        // The batch is no longer in flight. Apply its outcome: a clean run
        // settles it, a failure or an exhausted retry budget records the batch
        // paths as failed, and a busy database requeues it behind a backoff.
        match outcome {
            RunOutcome::Done => {
                self.last_batch_outcome = Some(RunOutcome::Done);
                RunFinished::settled()
            }
            RunOutcome::Failed => {
                self.last_batch_outcome = Some(RunOutcome::Failed);
                self.record_failed(&in_flight);
                RunFinished {
                    retry: None,
                    failed: true,
                }
            }
            RunOutcome::Cancelled => {
                // A cancelled run is a clean shutdown, not a failure: do not
                // requeue and do not record the paths as failed. The consumer is
                // stopping, so there is no next poll to serve them from.
                self.last_batch_outcome = Some(RunOutcome::Cancelled);
                RunFinished::settled()
            }
            RunOutcome::DatabaseBusy => {
                // The batch retry budget is shared by its file entries and its
                // folder requests: a folder-only batch has no entries, so its
                // attempts are measured on the requests themselves.
                let retry_count = in_flight
                    .entries
                    .iter()
                    .map(|(_, entry)| entry.retry_count)
                    .chain(in_flight.folders.iter().map(|folder| folder.retry_count))
                    .max()
                    .unwrap_or(0);
                if retry_count >= self.config.max_retry_budget {
                    self.last_batch_outcome = Some(RunOutcome::Failed);
                    self.record_failed(&in_flight);
                    return RunFinished {
                        retry: None,
                        failed: true,
                    };
                }

                let delay = self.backoff_delay(retry_count);
                self.retries += 1;
                self.last_batch_outcome = Some(RunOutcome::DatabaseBusy);
                self.requeue(in_flight, now + delay, retry_count + 1);
                RunFinished {
                    retry: Some(RetryPlan {
                        attempt: retry_count + 1,
                        delay_seconds: delay,
                    }),
                    failed: false,
                }
            }
        }
    }

    /// Mark an overflow burst as reconciled (`success`) or failed.
    pub fn complete_overflow_burst(&mut self, success: bool, now: f64) {
        if self.overflow_state == OverflowState::Idle {
            return;
        }
        self.overflow_last_burst_dropped = self.overflow_current_burst_dropped.max(1);
        if success {
            self.overflow_state = OverflowState::Idle;
            self.overflow_current_burst_dropped = 0;
            self.overflow_last_cleared_at = Some(now);
        } else {
            self.overflow_state = OverflowState::Failed;
        }
    }

    /// Cut an expanded change list into chunks of at most `max_files`, with the
    /// consumer's normal pending files appended as later chunks.
    ///
    /// Each chunk is its own handover cycle, so the runner releases the database
    /// between chunks (see [`ChangeChunk::release_database_after`]).
    pub fn plan_chunks(
        expanded_change_list: &[PathBuf],
        pending_files: &[PathBuf],
        max_files: usize,
    ) -> Vec<ChangeChunk> {
        let max_files = max_files.max(1);
        let mut files: Vec<PathBuf> =
            Vec::with_capacity(expanded_change_list.len() + pending_files.len());
        files.extend(expanded_change_list.iter().cloned());
        files.extend(pending_files.iter().cloned());

        let total_chunks = files.len().div_ceil(max_files);
        files
            .chunks(max_files)
            .enumerate()
            .map(|(index, chunk)| ChangeChunk {
                files: chunk.to_vec(),
                release_database_after: index + 1 < total_chunks,
            })
            .collect()
    }

    /// Current counters for the status model.
    pub fn stats(&self, now: f64) -> Stats {
        let oldest_pending = self
            .pending
            .values()
            .map(|entry| entry.first_queued_at)
            .min_by(f64::total_cmp);
        Stats {
            pending: self.pending.len(),
            pending_changes: self
                .pending
                .values()
                .filter(|e| e.operation == Operation::Change)
                .count(),
            pending_deletes: self
                .pending
                .values()
                .filter(|e| e.operation == Operation::Delete)
                .count(),
            pending_folders: self.folder_requests.len(),
            in_flight: self.in_flight.as_ref().map(|b| b.batch.len()).unwrap_or(0),
            suppressed_duplicates: self.suppressed_duplicates,
            retries: self.retries,
            failed: self.failed.len(),
            last_batch_size: self.last_batch_size,
            last_batch_files_to_change: self.last_batch_files_to_change,
            last_batch_files_to_delete: self.last_batch_files_to_delete,
            last_batch_dirs: self.last_batch_dirs,
            last_batch_age_seconds: self.last_batch_started_at.map(|started| now - started),
            last_batch_started_at: self.last_batch_started_at,
            last_batch_duration_seconds: self.last_batch_duration_seconds,
            last_batch_outcome: self.last_batch_outcome,
            oldest_pending_age_seconds: oldest_pending.map(|t| (now - t).max(0.0)),
            // The age trigger can fire once an entry is both ready and past
            // max_wait; the earliest such instant over pending entries is the
            // next flush deadline. The count trigger may fire sooner.
            next_flush_at: self
                .pending
                .values()
                .map(|e| (e.first_queued_at + self.config.max_wait_seconds).max(e.ready_at))
                .min_by(f64::total_cmp),
            event_buffer_len: self.event_buffer.len(),
            event_buffer_capacity: self.config.event_buffer_capacity,
            accepted_events: self.accepted_events,
            dropped_events: self.dropped_events,
            overflow_bursts: self.overflow_burst_count,
            overflow_state: self.overflow_state,
        }
    }

    /// Paths currently queued, awaiting a batch. Test-only accessor.
    #[cfg(test)]
    pub fn pending_files(&self) -> Vec<PathBuf> {
        self.pending.keys().cloned().collect()
    }

    /// Paths recorded as failed, in sorted order.
    ///
    /// Entries may be directory prefixes (`dirs_to_index`/`dirs_to_delete` from
    /// a failed folder batch) as well as file paths; see `record_failed` for why
    /// the two are mixed, matching Python's `failed_files`.
    pub fn failed_paths(&self) -> Vec<PathBuf> {
        self.failed.iter().cloned().collect()
    }

    /// Folder prefixes recorded for reconciliation, in request order.
    /// Test-only accessor.
    #[cfg(test)]
    pub fn folder_requests(&self) -> Vec<PathBuf> {
        self.folder_requests
            .iter()
            .map(|request| request.prefix.clone())
            .collect()
    }

    /// Take the pending resync requests, leaving the queue empty.
    pub fn take_resync_requests(&mut self) -> Vec<ResyncRequest> {
        std::mem::take(&mut self.resync_requests)
    }

    /// Snapshot of the overflow-burst state.
    pub fn overflow_snapshot(&self) -> OverflowSnapshot {
        OverflowSnapshot {
            state: self.overflow_state,
            burst_count: self.overflow_burst_count,
            current_burst_dropped: self.overflow_current_burst_dropped,
            last_burst_dropped: self.overflow_last_burst_dropped,
            last_started_at: self.overflow_last_started_at,
            last_cleared_at: self.overflow_last_cleared_at,
            sample_event: self.overflow_sample.as_ref().map(|(kind, _)| *kind),
            sample_path: self.overflow_sample.as_ref().map(|(_, path)| path.clone()),
        }
    }

    /// Test-only view of the paths the core tracks outside the pending queue:
    /// `(change paths in the running batch, reserved follow-ups)`.
    #[cfg(test)]
    pub(crate) fn tracking_counts(&self) -> (usize, usize) {
        let in_flight_changes = self
            .in_flight
            .as_ref()
            .map_or(0, |in_flight| in_flight.batch.files_to_change.len());
        (in_flight_changes, self.reserved_follow_ups.len())
    }

    // -- internals ---------------------------------------------------------

    /// Retry delay for a database-busy run: base × 2^n × jitter, matching the
    /// Python `_RETRY_BASE_DELAY_SECONDS` / `random.uniform(0.75, 1.25)`
    /// formula. Kept in one place so Milestone 2 does not repeat it.
    fn backoff_delay(&mut self, retry_count: u32) -> f64 {
        self.config.retry_base_delay_seconds * 2f64.powi(retry_count as i32) * self.jitter.factor()
    }

    fn record_overflow(&mut self, kind: EventKind, path: &Path, now: f64) {
        match self.overflow_state {
            OverflowState::Idle => {
                self.overflow_state = OverflowState::Reconciling;
                self.overflow_burst_count += 1;
                self.overflow_current_burst_dropped = 1;
                self.overflow_sample = Some((kind, path.to_path_buf()));
                self.overflow_last_started_at = Some(now);
                self.resync_requests.push(ResyncRequest {
                    reason: "event_queue_overflow".to_string(),
                    dropped_events: self.overflow_current_burst_dropped,
                    overflow_burst: self.overflow_burst_count,
                    sample_event: Some(kind),
                    sample_path: Some(path.to_path_buf()),
                });
            }
            _ => self.overflow_current_burst_dropped += 1,
        }
    }

    fn drain_events(&mut self) {
        while let Some(event) = self.event_buffer.pop_front() {
            self.process_event(event);
        }
    }

    fn process_event(&mut self, event: BufferedEvent) {
        let path = event.path.clone();

        if let Some((last_kind, last_at)) = self.recent_events.get(&path).copied() {
            let being_processed = matches!(event.kind, EventKind::Created | EventKind::Modified)
                && self.change_is_in_flight(&path);
            let duplicate = last_kind == event.kind
                && (event.at - last_at) < self.config.dedup_window_seconds
                && !being_processed;
            if duplicate {
                self.suppressed_duplicates += 1;
                // A suppressed write still keeps a pending debounce horizon
                // fresh, so a burst of saves is indexed once, after the last.
                if matches!(event.kind, EventKind::Created | EventKind::Modified) {
                    if let Some(entry) = self.pending.get_mut(&path) {
                        if entry.operation == Operation::Change && entry.debounce_pending {
                            entry.ready_at = event.at + self.config.debounce_seconds;
                        }
                    }
                }
                return;
            }
        }

        self.recent_events
            .insert(path.clone(), (event.kind, event.at));
        if self.recent_events.len() > EVENT_HISTORY_CAPACITY {
            self.prune_recent_events(event.at);
        }

        match event.kind {
            EventKind::Created | EventKind::Modified => self.on_write(&path, event.at),
            EventKind::Deleted => self.on_delete(&path, event.at),
            EventKind::DirCreated => self.on_folder_request(&path, Operation::DirIndex, event.at),
            EventKind::DirDeleted => self.on_folder_request(&path, Operation::DirDelete, event.at),
        }
    }

    fn prune_recent_events(&mut self, now: f64) {
        // Mirrors Python's retention window: prune runs once the dedup history
        // exceeds EVENT_HISTORY_CAPACITY and drops entries older than the
        // EVENT_HISTORY_RETENTION_SECONDS dedup retention. There is no fallback
        // that clears the map: if every entry in a burst is under 10 s old
        // nothing is dropped, so the map can grow without bound.
        let cutoff = now - EVENT_HISTORY_RETENTION_SECONDS;
        self.recent_events.retain(|_, (_, at)| *at > cutoff);
    }

    fn on_write(&mut self, path: &Path, at: f64) {
        // A write while the path is inside a running batch reserves a follow-up
        // so the newer content is indexed in the next batch.
        if self.change_is_in_flight(path) && !self.pending.contains_key(path) {
            self.reserve_follow_up(path);
            return;
        }

        if let Some(entry) = self.pending.get_mut(path) {
            // Last operation wins: a create supersedes a queued delete and
            // restarts its quiet period. A write during a run updates the
            // promoted follow-up without debouncing it, as in Python.
            if entry.operation != Operation::Change {
                entry.debounce_pending = true;
            }
            entry.operation = Operation::Change;
            if entry.debounce_pending {
                entry.ready_at = at + self.config.debounce_seconds;
            }
            entry.retry_count = 0;
            return;
        }

        self.pending.insert(
            path.to_path_buf(),
            PendingEntry {
                operation: Operation::Change,
                first_queued_at: at,
                ready_at: at + self.config.debounce_seconds,
                debounce_pending: true,
                retry_count: 0,
            },
        );
    }

    fn on_delete(&mut self, path: &Path, at: f64) {
        if let Some(entry) = self.pending.get_mut(path) {
            // A delete cancels a queued change; an existing delete request is
            // kept as-is.
            if entry.operation == Operation::Change {
                entry.operation = Operation::Delete;
                entry.ready_at = at;
                entry.retry_count = 0;
            }
            return;
        }

        self.pending.insert(
            path.to_path_buf(),
            PendingEntry {
                operation: Operation::Delete,
                first_queued_at: at,
                ready_at: at,
                debounce_pending: false,
                retry_count: 0,
            },
        );
    }

    fn on_folder_request(&mut self, prefix: &Path, operation: Operation, at: f64) {
        if let Some(existing) = self.folder_requests.iter_mut().find(|r| r.prefix == prefix) {
            // The latest request per prefix wins, as a fresh unit of work: it
            // starts its own retry budget and is ready as soon as it arrives.
            existing.operation = operation;
            existing.ready_at = at;
            existing.retry_count = 0;
            return;
        }
        self.folder_requests.push(FolderRequest {
            prefix: prefix.to_path_buf(),
            operation,
            ready_at: at,
            retry_count: 0,
        });
    }

    /// Whether `path` is one of the change entries in the batch currently being
    /// run.
    fn change_is_in_flight(&self, path: &Path) -> bool {
        self.in_flight.as_ref().is_some_and(|in_flight| {
            in_flight
                .batch
                .files_to_change
                .iter()
                .any(|active| active.as_path() == path)
        })
    }

    fn reserve_follow_up(&mut self, path: &Path) {
        self.reserved_follow_ups.insert(path.to_path_buf());
    }

    /// Move reserved follow-ups into the pending queue, ready immediately.
    ///
    /// A reserved follow-up deliberately skips the quiet period. Python's
    /// `_drain_reserved_follow_up_change` (pipeline.py:650-680) queues it
    /// through `_queue_follow_up_change` -> `_enqueue_mutation`
    /// (pipeline.py:633-649), not through the debounced `add_file` path
    /// (pipeline.py:1112-1136), so a write during a run is picked up by the
    /// next batch as soon as that run ends. Running this before the `in_flight`
    /// check is safe: `poll` still returns no batch until `on_run_finished`
    /// clears it.
    fn drain_reserved_follow_ups(&mut self, now: f64) {
        if self.reserved_follow_ups.is_empty() {
            return;
        }
        let reserved = std::mem::take(&mut self.reserved_follow_ups);
        for path in reserved {
            // An entry already queued for the path stays as it is; the run's
            // follow-up only needs to land when nothing is queued yet.
            if self.pending.contains_key(&path) {
                continue;
            }
            self.pending.insert(
                path,
                PendingEntry {
                    operation: Operation::Change,
                    first_queued_at: now,
                    ready_at: now,
                    debounce_pending: false,
                    retry_count: 0,
                },
            );
        }
    }

    /// Put a busy batch back into the queue behind its retry delay.
    ///
    /// A unit of work that arrived for the same path (or folder prefix) while
    /// the batch was running is newer than the batch's own copy, so the newer
    /// one is kept and the stale one is dropped — last operation wins — but the
    /// newer one is not allowed to run before the retry delay has elapsed.
    /// Everything else is re-queued with its retry state advanced, so a batch
    /// that ends up empty of files still spends its attempts.
    fn requeue(&mut self, in_flight: InFlightBatch, ready_at: f64, retry_count: u32) {
        for (path, entry) in in_flight.entries {
            if let Some(pending) = self.pending.get_mut(&path) {
                // The newer entry supersedes the requeued one and keeps its own
                // (reset) retry budget, so a path written steadily through
                // repeated busy retries never exhausts the budget — intentional.
                pending.ready_at = pending.ready_at.max(ready_at);
                continue;
            }
            self.pending.insert(
                path,
                PendingEntry {
                    operation: entry.operation,
                    first_queued_at: entry.first_queued_at,
                    ready_at,
                    debounce_pending: entry.debounce_pending,
                    retry_count,
                },
            );
        }
        // Folder requests are re-recorded so the next batch retries them, with
        // their own retry state so a folder-only batch can exhaust the budget.
        for folder in in_flight.folders {
            if let Some(existing) = self
                .folder_requests
                .iter_mut()
                .find(|request| request.prefix == folder.prefix)
            {
                existing.ready_at = existing.ready_at.max(ready_at);
                continue;
            }
            self.folder_requests.push(FolderRequest {
                prefix: folder.prefix,
                operation: folder.operation,
                ready_at,
                retry_count,
            });
        }
    }

    /// Record every path in a failed batch in the cumulative `failed` set.
    ///
    /// The batch's change and delete lists hold file paths, while
    /// `dirs_to_index` and `dirs_to_delete` hold directory prefixes, and all
    /// four land in the same set. That matches Python, whose `failed_files` set
    /// also mixes files and directories: it records `str(mutation.path)` for a
    /// failed `dir_delete` (pipeline.py:1575) and for any exhausted
    /// compaction-busy mutation, directories included (pipeline.py:503, :551).
    /// Callers and status consumers must treat each entry as a path that may
    /// name a directory prefix, not only a file.
    fn record_failed(&mut self, in_flight: &InFlightBatch) {
        for path in in_flight.batch.files_to_change.iter() {
            self.failed.insert(path.clone());
        }
        for path in in_flight.batch.files_to_delete.iter() {
            self.failed.insert(path.clone());
        }
        for path in in_flight.batch.dirs_to_index.iter() {
            self.failed.insert(path.clone());
        }
        for path in in_flight.batch.dirs_to_delete.iter() {
            self.failed.insert(path.clone());
        }
    }
}
