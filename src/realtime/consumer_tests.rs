//! Milestone 2 scenario tests for the consumer runtime.
//!
//! These drive [`ConsumerRuntime`] with a fake clock and a recording runner, so
//! they exercise the real poll → run → report loop (including folder expansion
//! and chunking) with no Python interpreter.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use super::consumer::{
    BatchRunResult, BatchRunner, Clock, ConsumerRuntime, FolderExpander, NoopFolderExpander,
};
use super::state_machine::RealtimeConsumerConfig;
use super::types::{Batch, EventKind, OverflowState, RunOutcome};
use crate::cancellation::PipelineCancellationToken;

/// A clock tests advance by hand.
struct FakeClock {
    now: Mutex<f64>,
}

impl FakeClock {
    fn new(start: f64) -> Arc<Self> {
        Arc::new(FakeClock {
            now: Mutex::new(start),
        })
    }

    fn advance(&self, seconds: f64) {
        *self.now.lock().unwrap_or_else(|e| e.into_inner()) += seconds;
    }
}

impl Clock for FakeClock {
    fn now(&self) -> f64 {
        *self.now.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Records every batch it is asked to run and returns a fixed outcome.
struct RecordingRunner {
    batches: Mutex<Vec<Batch>>,
    outcome: Mutex<RunOutcome>,
    error: Mutex<Option<String>>,
    calls: AtomicU64,
}

impl RecordingRunner {
    fn new() -> Arc<Self> {
        Arc::new(RecordingRunner {
            batches: Mutex::new(Vec::new()),
            outcome: Mutex::new(RunOutcome::Done),
            error: Mutex::new(None),
            calls: AtomicU64::new(0),
        })
    }

    fn set_outcome(&self, outcome: RunOutcome) {
        *self.outcome.lock().unwrap_or_else(|e| e.into_inner()) = outcome;
    }

    fn set_error(&self, error: Option<&str>) {
        *self.error.lock().unwrap_or_else(|e| e.into_inner()) = error.map(str::to_string);
    }

    fn batches(&self) -> Vec<Batch> {
        self.batches
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

impl BatchRunner for RecordingRunner {
    fn run(&self, batch: &Batch, _cancel: &PipelineCancellationToken) -> BatchRunResult {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.batches
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(batch.clone());
        BatchRunResult {
            outcome: *self.outcome.lock().unwrap_or_else(|e| e.into_inner()),
            error: self.error.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        }
    }
}

/// A folder expander that returns a fixed change list.
struct FakeFolderExpander {
    changes: Vec<PathBuf>,
}

impl FolderExpander for FakeFolderExpander {
    fn expand(&self, _dir: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>), String> {
        Ok((self.changes.clone(), Vec::new()))
    }
}

/// A config with the given flush triggers, everything else default.
fn cfg(max_files: usize) -> RealtimeConsumerConfig {
    RealtimeConsumerConfig {
        max_files,
        max_wait_seconds: 1000.0,
        ..Default::default()
    }
}

fn make_runtime(
    clock: Arc<FakeClock>,
    runner: Arc<RecordingRunner>,
    config: RealtimeConsumerConfig,
) -> ConsumerRuntime {
    ConsumerRuntime::new(config, runner, Box::new(NoopFolderExpander), clock)
}

#[test]
fn submit_event_is_accepted_and_buffered() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    let runtime = make_runtime(clock, runner.clone(), cfg(100));

    let outcome = runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    assert!(outcome.accepted);
    assert_eq!(runtime.status().event_buffer_len, 1);
    assert_eq!(runner.calls(), 0);
}

#[test]
fn flush_by_count_runs_one_batch_through_the_runner() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    let runtime = make_runtime(clock.clone(), runner.clone(), cfg(2));

    runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    runtime.submit_event(EventKind::Modified, "/tmp/b.rs");
    clock.advance(1.0); // past the quiet period

    assert!(runtime.step());
    let batches = runner.batches();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].files_to_change.len(), 2);
    assert_eq!(runtime.status().batches_run, 1);
}

#[test]
fn quiet_period_delays_the_batch() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    let runtime = make_runtime(clock, runner.clone(), cfg(1));

    runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    // Still inside the 0.5 s quiet period.
    assert!(!runtime.step());
    assert_eq!(runner.calls(), 0);
}

#[test]
fn folder_expansion_is_chunked() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    let folder = FakeFolderExpander {
        changes: vec![
            PathBuf::from("/tmp/f/1.rs"),
            PathBuf::from("/tmp/f/2.rs"),
            PathBuf::from("/tmp/f/3.rs"),
        ],
    };
    let runtime = ConsumerRuntime::new(cfg(2), runner.clone(), Box::new(folder), clock.clone());

    runtime.submit_event(EventKind::DirCreated, "/tmp/f");
    clock.advance(1.0);
    assert!(runtime.step());

    let batches = runner.batches();
    // 3 changes at max_files=2 → 2 chunks.
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].files_to_change.len(), 2);
    assert_eq!(batches[1].files_to_change.len(), 1);
}

#[test]
fn database_busy_requeues_the_batch() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    runner.set_outcome(RunOutcome::DatabaseBusy);
    let runtime = make_runtime(clock.clone(), runner.clone(), cfg(1));

    runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    clock.advance(1.0);
    assert!(runtime.step());
    // First run was busy: retry counted, batch requeued.
    assert_eq!(runtime.status().retries, 1);
    assert_eq!(runner.calls(), 1);

    // After the backoff elapses the same path runs again.
    runner.set_outcome(RunOutcome::Done);
    clock.advance(1.0);
    assert!(runtime.step());
    assert_eq!(runner.calls(), 2);
}

#[test]
fn failed_run_records_the_path() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    runner.set_outcome(RunOutcome::Failed);
    let runtime = make_runtime(clock.clone(), runner.clone(), cfg(1));

    runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    clock.advance(1.0);
    assert!(runtime.step());
    assert_eq!(runtime.status().failed, 1);
}

#[test]
fn overflow_is_reported_by_the_status() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    let config = RealtimeConsumerConfig {
        event_buffer_capacity: 2,
        max_wait_seconds: 1000.0,
        ..Default::default()
    };
    let runtime = make_runtime(clock, runner, config);

    assert!(
        runtime
            .submit_event(EventKind::Modified, "/tmp/a.rs")
            .accepted
    );
    assert!(
        runtime
            .submit_event(EventKind::Modified, "/tmp/b.rs")
            .accepted
    );
    let refused = runtime.submit_event(EventKind::Modified, "/tmp/c.rs");
    assert!(!refused.accepted);
    let status = runtime.status();
    assert_eq!(status.dropped_events, 1);
    assert_eq!(status.overflow_bursts, 1);
}

#[test]
fn stop_flips_the_status_flag() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    let runtime = make_runtime(clock, runner, cfg(100));
    assert!(!runtime.status().stopped);
    runtime.stop();
    assert!(runtime.status().stopped);
}

#[test]
fn status_state_reflects_activity() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    let runtime = make_runtime(clock, runner, cfg(100));
    // Nothing queued and nothing running.
    assert_eq!(runtime.status().state, "idle");

    runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    // Queued but not yet flushed: collecting.
    assert_eq!(runtime.status().state, "collecting");

    runtime.stop();
    // A stopped consumer reports it plainly.
    assert_eq!(runtime.status().state, "stopped");
}

/// A runner that blocks until its cancellation token is cancelled, so a
/// `stop()` can be observed aborting a run that is already in progress.
struct BlockingRunner {
    started: AtomicBool,
    cancelled: AtomicBool,
}

impl BlockingRunner {
    fn new() -> Arc<Self> {
        Arc::new(BlockingRunner {
            started: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
        })
    }
}

impl BatchRunner for BlockingRunner {
    fn run(&self, _batch: &Batch, cancel: &PipelineCancellationToken) -> BatchRunResult {
        self.started.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cancel.stop.is_cancelled() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        let was_cancelled = cancel.stop.is_cancelled();
        self.cancelled.store(was_cancelled, Ordering::SeqCst);
        BatchRunResult::new(if was_cancelled {
            RunOutcome::Cancelled
        } else {
            RunOutcome::Done
        })
    }
}

#[test]
fn stop_cancels_an_in_flight_run() {
    let clock = FakeClock::new(0.0);
    let runner = BlockingRunner::new();
    let runtime = Arc::new(ConsumerRuntime::new(
        cfg(1),
        runner.clone(),
        Box::new(NoopFolderExpander),
        clock.clone(),
    ));

    runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    clock.advance(1.0); // past the quiet period

    // Drive one poll/run cycle on a worker so the batch is genuinely in flight.
    let driver = Arc::clone(&runtime);
    let handle = thread::spawn(move || driver.step());

    let wait_until = Instant::now() + Duration::from_secs(5);
    while !runner.started.load(Ordering::SeqCst) && Instant::now() < wait_until {
        thread::sleep(Duration::from_millis(1));
    }
    assert!(runner.started.load(Ordering::SeqCst), "run never started");
    // The consumer reports the run as running while it is in flight.
    assert_eq!(runtime.status().state, "running");

    runtime.stop();
    let ran = handle.join().unwrap();
    assert!(ran, "the in-flight batch should have completed");
    assert!(
        runner.cancelled.load(Ordering::SeqCst),
        "the in-flight run observed cancellation"
    );
    // A cancelled run is not a failure and is not retried.
    assert_eq!(runtime.status().failed, 0);
    assert_eq!(runtime.status().retries, 0);
    assert_eq!(runtime.status().last_error, None);
}

#[test]
fn failed_run_retains_the_underlying_error() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    runner.set_outcome(RunOutcome::Failed);
    runner.set_error(Some("embed provider rejected the batch"));
    let runtime = make_runtime(clock.clone(), runner.clone(), cfg(1));

    runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    clock.advance(1.0);
    assert!(runtime.step());
    let status = runtime.status();
    assert_eq!(status.last_batch_outcome.as_deref(), Some("failed"));
    assert_eq!(
        status.last_error.as_deref(),
        Some("embed provider rejected the batch")
    );
}

#[test]
fn overflow_exposes_resync_request_and_completes_the_burst() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    let config = RealtimeConsumerConfig {
        event_buffer_capacity: 2,
        max_wait_seconds: 1000.0,
        ..Default::default()
    };
    let runtime = make_runtime(clock, runner, config);

    assert!(
        runtime
            .submit_event(EventKind::Modified, "/tmp/a.rs")
            .accepted
    );
    assert!(
        runtime
            .submit_event(EventKind::Modified, "/tmp/b.rs")
            .accepted
    );
    // Two more pushes overflow the same burst; only the first records a request.
    let refused = runtime.submit_event(EventKind::Modified, "/tmp/c.rs");
    assert!(!refused.accepted);
    let refused = runtime.submit_event(EventKind::Modified, "/tmp/d.rs");
    assert!(!refused.accepted);

    let requests = runtime.take_resync_requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].reason, "event_queue_overflow");
    assert_eq!(requests[0].overflow_burst, 1);
    assert_eq!(requests[0].sample_event, Some(EventKind::Modified));
    assert_eq!(
        requests[0].sample_path.as_deref(),
        Some(Path::new("/tmp/c.rs"))
    );
    // Draining is not destructive: the pending request list is now empty.
    assert!(runtime.take_resync_requests().is_empty());

    let status = runtime.status();
    assert_eq!(status.overflow.state, OverflowState::Reconciling);
    assert_eq!(status.overflow.burst_count, 1);
    assert_eq!(status.overflow.current_burst_dropped, 2);
    assert_eq!(status.dropped_events, 2);

    runtime.complete_overflow_burst(true);
    let status = runtime.status();
    assert_eq!(status.overflow.state, OverflowState::Idle);
    assert_eq!(status.overflow.last_burst_dropped, 2);
    assert_eq!(status.overflow.current_burst_dropped, 0);
    assert!(status.overflow.last_cleared_at.is_some());
}

#[test]
fn last_error_clears_after_a_successful_batch() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    runner.set_outcome(RunOutcome::Failed);
    runner.set_error(Some("transient embed failure"));
    let runtime = make_runtime(clock.clone(), runner.clone(), cfg(1));

    runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    clock.advance(1.0);
    assert!(runtime.step());
    assert_eq!(
        runtime.status().last_error.as_deref(),
        Some("transient embed failure")
    );

    // Recovery: the next batch succeeds, so the sticky failure must clear
    // instead of leaving the daemon permanently degraded.
    runner.set_outcome(RunOutcome::Done);
    runner.set_error(None);
    runtime.submit_event(EventKind::Modified, "/tmp/b.rs");
    clock.advance(1.0);
    assert!(runtime.step());
    let status = runtime.status();
    assert_eq!(status.last_error, None);
    assert_eq!(status.last_batch_outcome.as_deref(), Some("done"));
}

#[test]
fn cancelled_outcome_without_stop_is_reported_as_failure() {
    let clock = FakeClock::new(0.0);
    let runner = RecordingRunner::new();
    runner.set_outcome(RunOutcome::Cancelled);
    let runtime = make_runtime(clock.clone(), runner.clone(), cfg(1));

    runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    clock.advance(1.0);
    assert!(runtime.step());
    let status = runtime.status();
    assert_eq!(status.failed, 1, "the dropped path is surfaced as failed");
    assert_eq!(status.last_batch_outcome.as_deref(), Some("failed"));
    assert!(
        status
            .last_error
            .as_deref()
            .is_some_and(|error| error.contains("cancelled")),
        "unexpected last_error: {:?}",
        status.last_error
    );
}

struct PanickingRunner;

impl BatchRunner for PanickingRunner {
    fn run(&self, _batch: &Batch, _cancel: &PipelineCancellationToken) -> BatchRunResult {
        panic!("runner exploded");
    }
}

#[test]
fn panicking_runner_settles_the_batch_as_failed() {
    let clock = FakeClock::new(0.0);
    let runtime = ConsumerRuntime::new(
        cfg(1),
        Arc::new(PanickingRunner),
        Box::new(NoopFolderExpander),
        clock.clone(),
    );

    runtime.submit_event(EventKind::Modified, "/tmp/a.rs");
    clock.advance(1.0);
    assert!(runtime.step());
    let status = runtime.status();
    assert_eq!(
        status.in_flight, 0,
        "a panic must not leave the batch in flight"
    );
    assert_eq!(status.failed, 1);
    assert_eq!(status.last_batch_outcome.as_deref(), Some("failed"));
    assert!(
        status
            .last_error
            .as_deref()
            .is_some_and(|error| error.contains("panicked")),
        "unexpected last_error: {:?}",
        status.last_error
    );
}
