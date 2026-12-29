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

use super::consumer::{BatchRunner, Clock, ConsumerRuntime, FolderExpander, NoopFolderExpander};
use super::state_machine::RealtimeConsumerConfig;
use super::types::{Batch, EventKind, RunOutcome};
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
        *self.now.lock().unwrap() += seconds;
    }
}

impl Clock for FakeClock {
    fn now(&self) -> f64 {
        *self.now.lock().unwrap()
    }
}

/// Records every batch it is asked to run and returns a fixed outcome.
struct RecordingRunner {
    batches: Mutex<Vec<Batch>>,
    outcome: Mutex<RunOutcome>,
    calls: AtomicU64,
}

impl RecordingRunner {
    fn new() -> Arc<Self> {
        Arc::new(RecordingRunner {
            batches: Mutex::new(Vec::new()),
            outcome: Mutex::new(RunOutcome::Done),
            calls: AtomicU64::new(0),
        })
    }

    fn set_outcome(&self, outcome: RunOutcome) {
        *self.outcome.lock().unwrap() = outcome;
    }

    fn batches(&self) -> Vec<Batch> {
        self.batches.lock().unwrap().clone()
    }

    fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

impl BatchRunner for RecordingRunner {
    fn run(&self, batch: &Batch, _cancel: &PipelineCancellationToken) -> RunOutcome {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.batches.lock().unwrap().push(batch.clone());
        *self.outcome.lock().unwrap()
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
    fn run(&self, _batch: &Batch, cancel: &PipelineCancellationToken) -> RunOutcome {
        self.started.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cancel.stop.is_cancelled() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        let was_cancelled = cancel.stop.is_cancelled();
        self.cancelled.store(was_cancelled, Ordering::SeqCst);
        if was_cancelled {
            RunOutcome::Cancelled
        } else {
            RunOutcome::Done
        }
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
}
