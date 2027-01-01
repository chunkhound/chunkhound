//! Scenario tests for the realtime consumer core.
//!
//! These replay event bursts with a fake clock, modeled on the Python
//! `tests/test_debounce.py` and the realtime functional tests. No sleeping, no
//! filesystem, no database.

use std::path::PathBuf;

use super::state_machine::{RealtimeConsumerConfig, RealtimeConsumerCore};
use super::types::*;

fn path(name: &str) -> PathBuf {
    PathBuf::from("/repo").join(name)
}

/// A core with a single-file flush trigger so a batch starts as soon as one
/// file is ready, plus a large age trigger unless a test overrides it.
fn core_with(max_files: usize) -> RealtimeConsumerCore {
    RealtimeConsumerCore::new(RealtimeConsumerConfig {
        max_files,
        max_wait_seconds: 10.0,
        ..RealtimeConsumerConfig::default()
    })
}

fn core_with_config(config: RealtimeConsumerConfig) -> RealtimeConsumerCore {
    RealtimeConsumerCore::new(config)
}

// -- event buffer and overflow --------------------------------------------

#[test]
fn event_buffer_accepts_until_capacity_then_refuses() {
    let mut core = core_with_config(RealtimeConsumerConfig {
        event_buffer_capacity: 2,
        ..RealtimeConsumerConfig::default()
    });

    assert!(
        core.on_event(EventKind::Modified, path("a.py"), 0.0)
            .accepted
    );
    assert!(
        core.on_event(EventKind::Modified, path("b.py"), 0.0)
            .accepted
    );

    let refused = core.on_event(EventKind::Modified, path("c.py"), 0.0);
    assert!(!refused.accepted);
    assert_eq!(refused.reason, Some(SubmitRejectReason::QueueFull));
}

#[test]
fn overflow_records_a_burst_and_requests_a_resync() {
    let mut core = core_with_config(RealtimeConsumerConfig {
        event_buffer_capacity: 1,
        ..RealtimeConsumerConfig::default()
    });

    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::Modified, path("b.py"), 1.0);
    core.on_event(EventKind::Created, path("c.py"), 2.0);

    let snapshot = core.overflow_snapshot();
    assert_eq!(snapshot.state, OverflowState::Reconciling);
    assert_eq!(snapshot.burst_count, 1);
    assert_eq!(snapshot.current_burst_dropped, 2);
    assert_eq!(snapshot.sample_event, Some(EventKind::Modified));
    assert_eq!(snapshot.sample_path, Some(path("b.py")));
    assert_eq!(snapshot.last_started_at, Some(1.0));

    let requests = core.take_resync_requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].reason, "event_queue_overflow");
    assert_eq!(requests[0].overflow_burst, 1);
    assert_eq!(requests[0].dropped_events, 1);
}

#[test]
fn overflow_burst_completes_and_clears() {
    let mut core = core_with_config(RealtimeConsumerConfig {
        event_buffer_capacity: 1,
        ..RealtimeConsumerConfig::default()
    });

    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::Modified, path("b.py"), 1.0);
    core.on_event(EventKind::Modified, path("c.py"), 2.0);

    core.complete_overflow_burst(true, 3.0);
    let snapshot = core.overflow_snapshot();
    assert_eq!(snapshot.state, OverflowState::Idle);
    assert_eq!(snapshot.last_burst_dropped, 2);
    assert_eq!(snapshot.current_burst_dropped, 0);
    assert_eq!(snapshot.last_cleared_at, Some(3.0));
}

#[test]
fn overflow_burst_failure_records_the_failed_state_and_keeps_queued_work() {
    let mut core = core_with_config(RealtimeConsumerConfig {
        max_files: 1,
        event_buffer_capacity: 1,
        ..RealtimeConsumerConfig::default()
    });

    // Start a batch so the overflow happens while a run is in flight.
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    let batch = core.poll(0.5).expect("first batch");
    assert_eq!(batch.id, 1);
    assert_eq!(batch.files_to_change, vec![path("a.py")]);

    // One event fills the buffer; the next two are dropped into an overflow
    // burst.
    core.on_event(EventKind::Modified, path("b.py"), 0.6);
    core.on_event(EventKind::Modified, path("c.py"), 0.7);
    core.on_event(EventKind::Modified, path("d.py"), 0.8);
    assert_eq!(core.overflow_snapshot().state, OverflowState::Reconciling);
    let requests = core.take_resync_requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].reason, "event_queue_overflow");

    // Reconciling the burst fails: the state becomes Failed, the drop count is
    // published and kept for the burst, and nothing is marked cleared.
    core.complete_overflow_burst(false, 0.9);
    let snapshot = core.overflow_snapshot();
    assert_eq!(snapshot.state, OverflowState::Failed);
    assert_eq!(snapshot.burst_count, 1);
    assert_eq!(snapshot.current_burst_dropped, 2);
    assert_eq!(snapshot.last_burst_dropped, 2);
    assert_eq!(snapshot.last_started_at, Some(0.7));
    assert_eq!(snapshot.last_cleared_at, None);
    assert_eq!(snapshot.sample_event, Some(EventKind::Modified));
    assert_eq!(snapshot.sample_path, Some(path("c.py")));

    // The overflow failure is tracked in the overflow state, not as failed
    // paths, and the running batch and its id stay intact.
    assert_eq!(core.failed_paths(), Vec::<PathBuf>::new());
    assert_eq!(core.tracking_counts(), (1, 0));
    assert_eq!(core.pending_files(), Vec::<PathBuf>::new());
    let stats = core.stats(0.9);
    assert_eq!(stats.failed, 0);
    assert_eq!(stats.in_flight, 1);
    assert_eq!(stats.pending, 0);
    assert_eq!(stats.accepted_events, 2);
    assert_eq!(stats.dropped_events, 2);
    assert_eq!(stats.overflow_bursts, 1);
    assert_eq!(stats.overflow_state, OverflowState::Failed);

    // A further drop while Failed stays in the same burst: the current burst
    // count grows, but no second burst or resync request is started.
    core.on_event(EventKind::Modified, path("e.py"), 1.0);
    let snapshot = core.overflow_snapshot();
    assert_eq!(snapshot.state, OverflowState::Failed);
    assert_eq!(snapshot.burst_count, 1);
    assert_eq!(snapshot.current_burst_dropped, 3);
    assert_eq!(snapshot.last_burst_dropped, 2);
    assert_eq!(snapshot.last_cleared_at, None);
    assert!(core.take_resync_requests().is_empty());
    assert_eq!(core.stats(1.0).dropped_events, 3);
    assert_eq!(core.tracking_counts(), (1, 0));

    // The running batch still finishes normally and the queued event runs
    // under the next id: the overflow failure leaked neither the in-flight
    // batch nor a batch id.
    let finished = core.on_run_finished(batch.id, RunOutcome::Done, 1.1);
    assert!(finished.retry.is_none());
    assert!(!finished.failed);

    let queued_batch = core.poll(1.1).expect("queued event batch");
    assert_eq!(queued_batch.id, 2);
    assert_eq!(queued_batch.files_to_change, vec![path("b.py")]);
    assert_eq!(core.failed_paths(), Vec::<PathBuf>::new());
    assert_eq!(core.pending_files(), Vec::<PathBuf>::new());
    assert_eq!(core.tracking_counts(), (1, 0));
    assert_eq!(
        core.stats(1.1).overflow_state,
        OverflowState::Failed,
        "the overflow burst stays failed until a later completion settles it"
    );
}

// -- dedup ----------------------------------------------------------------

#[test]
fn identical_event_within_window_is_dropped() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::Modified, path("a.py"), 1.0);

    // Drain the buffer without starting a batch (the file is still quiet).
    assert!(core.poll(0.4).is_none());
    assert_eq!(core.stats(0.4).suppressed_duplicates, 1);
    assert_eq!(core.pending_files(), vec![path("a.py")]);
}

#[test]
fn different_event_type_is_not_dropped() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::Created, path("a.py"), 0.5);

    assert!(core.poll(0.4).is_none());
    assert_eq!(core.stats(0.4).suppressed_duplicates, 0);
}

#[test]
fn duplicate_write_is_not_dropped_while_the_path_is_processing() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);

    let batch = core.poll(0.5).expect("first batch");
    assert_eq!(batch.files_to_change, vec![path("a.py")]);

    // A same-type write inside the dedup window, but while the path is inside a
    // running batch, must not be suppressed: the run may already have read the
    // file.
    core.on_event(EventKind::Modified, path("a.py"), 0.6);
    // Draining the buffer while the batch is in flight returns nothing, but the
    // event is still processed.
    assert!(core.poll(0.6).is_none());

    assert_eq!(core.stats(0.6).suppressed_duplicates, 0);
}

// -- debounce -------------------------------------------------------------

#[test]
fn rapid_saves_produce_one_batch_entry() {
    let mut core = core_with(1);
    for step in 0..10 {
        core.on_event(EventKind::Modified, path("a.py"), step as f64 * 0.01);
    }

    // The quiet period has not elapsed from the last write yet.
    assert!(core.poll(0.5).is_none());

    let batch = core.poll(0.6).expect("batch after the quiet period");
    assert_eq!(batch.files_to_change, vec![path("a.py")]);
    assert_eq!(core.stats(0.6).pending, 0);
}

#[test]
fn duplicate_write_refreshes_the_quiet_period() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::Modified, path("a.py"), 0.3);

    // 0.5s after the first write, but only 0.2s after the second.
    assert!(core.poll(0.5).is_none());
    assert!(core.poll(0.7).is_none());

    let batch = core.poll(0.81).expect("batch once quiet");
    assert_eq!(batch.files_to_change, vec![path("a.py")]);
}

// -- last operation wins --------------------------------------------------

#[test]
fn create_then_delete_queues_a_delete() {
    let mut core = core_with(1);
    core.on_event(EventKind::Created, path("a.py"), 0.0);
    core.on_event(EventKind::Deleted, path("a.py"), 0.1);

    let batch = core.poll(0.1).expect("delete batch");
    assert_eq!(batch.files_to_delete, vec![path("a.py")]);
    assert!(batch.files_to_change.is_empty());
}

#[test]
fn delete_then_create_supersedes_the_delete() {
    let mut core = core_with(1);
    core.on_event(EventKind::Deleted, path("a.py"), 0.0);
    core.on_event(EventKind::Created, path("a.py"), 0.1);

    // The later create restarts the quiet period.
    assert!(core.poll(0.1).is_none());

    let batch = core.poll(0.7).expect("change batch");
    assert_eq!(batch.files_to_change, vec![path("a.py")]);
    assert!(batch.files_to_delete.is_empty());
}

// -- in-flight changes and follow-ups --------------------------------------

#[test]
fn write_during_a_running_batch_lands_in_the_next_batch() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);

    let first = core.poll(0.5).expect("first batch");
    assert_eq!(first.files_to_change, vec![path("a.py")]);

    // The file changes while it is inside the running batch.
    core.on_event(EventKind::Modified, path("a.py"), 0.6);

    // Only one batch runs at a time.
    assert!(core.poll(0.6).is_none());

    core.on_run_finished(first.id, RunOutcome::Done, 0.7);

    let second = core.poll(0.7).expect("follow-up batch");
    assert_eq!(second.files_to_change, vec![path("a.py")]);
    assert_ne!(second.id, first.id);
}

#[test]
fn repeated_writes_during_a_running_batch_do_not_debounce_the_follow_up() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);

    let first = core.poll(0.5).expect("first batch");
    assert_eq!(first.files_to_change, vec![path("a.py")]);

    // The first write during the run reserves a follow-up and the poll moves
    // it into the pending queue ready immediately. A second write before the
    // run ends must not push it behind a fresh quiet period: Python never
    // debounces a follow-up.
    core.on_event(EventKind::Modified, path("a.py"), 0.6);
    assert!(core.poll(0.6).is_none());
    core.on_event(EventKind::Modified, path("a.py"), 0.7);
    assert!(core.poll(0.7).is_none());

    core.on_run_finished(first.id, RunOutcome::Done, 0.7);
    let second = core
        .poll(0.7)
        .expect("follow-up batch is ready without another quiet period");
    assert_eq!(second.files_to_change, vec![path("a.py")]);
    assert_ne!(second.id, first.id);
}

#[test]
fn many_distinct_paths_do_not_accumulate_per_path_bookkeeping() {
    let mut core = core_with(8);
    let mut now = 0.0;

    for round in 0..200 {
        for index in 0..8 {
            core.on_event(
                EventKind::Modified,
                path(&format!("bulk/r{round}/f{index}.py")),
                now,
            );
        }
        now += 0.6;

        let batch = core.poll(now).expect("batch for the round");
        assert_eq!(batch.files_to_change.len(), 8);
        // While a batch runs, the paths it tracks outside the queue are just
        // its own change entries.
        assert_eq!(core.tracking_counts(), (8, 0));

        core.on_run_finished(batch.id, RunOutcome::Done, now);
        // Nothing per path outlives the batch, so 1600 distinct paths leave no
        // growing bookkeeping behind.
        assert_eq!(core.tracking_counts(), (0, 0));
        assert!(core.pending_files().is_empty());
    }
}

#[test]
fn reserved_follow_ups_stay_bounded_while_a_batch_runs() {
    let mut core = core_with(2);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::Modified, path("b.py"), 0.0);

    let first = core.poll(0.6).expect("first batch");
    assert_eq!(first.files_to_change, vec![path("a.py"), path("b.py")]);

    // Repeated saves of both running files reserve at most one follow-up each,
    // however many writes arrive, and other changed paths go to the queue.
    for step in 0..50 {
        let at = 0.6 + step as f64 * 0.001;
        core.on_event(EventKind::Modified, path("a.py"), at);
        core.on_event(EventKind::Modified, path("b.py"), at);
        core.on_event(EventKind::Modified, path(&format!("other{step}.py")), at);
    }
    assert!(core.poll(0.65).is_none());

    // The poll moved the reserved follow-ups into pending: only the two
    // in-flight change paths are tracked, and no per-path history is kept.
    assert_eq!(core.tracking_counts(), (2, 0));
    assert_eq!(core.failed_paths(), Vec::<PathBuf>::new());

    core.on_run_finished(first.id, RunOutcome::Done, 0.65);
    let follow_up = core.poll(0.65).expect("follow-up batch");
    assert_eq!(follow_up.files_to_change, vec![path("a.py"), path("b.py")]);
}

// -- flush triggers -------------------------------------------------------

#[test]
fn flush_by_count() {
    let mut core = core_with(3);
    for name in ["a.py", "b.py", "c.py"] {
        core.on_event(EventKind::Modified, name, 0.0);
    }

    // Two ready files are not enough.
    core.on_event(EventKind::Modified, path("d.py"), 5.0);
    let batch = core.poll(0.6).expect("batch by count");
    assert_eq!(batch.files_to_change.len(), 3);
    assert_eq!(core.stats(0.6).in_flight, 3);
}

#[test]
fn only_one_batch_runs_at_a_time() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::Modified, path("b.py"), 0.0);

    assert!(core.poll(0.6).is_some());
    assert!(core.poll(0.6).is_none());
}

#[test]
fn flush_by_age() {
    let mut core = core_with(100);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);

    // Ready, but neither the count nor the age trigger has fired.
    assert!(core.poll(0.6).is_none());

    let batch = core.poll(10.0).expect("batch by age");
    assert_eq!(batch.files_to_change, vec![path("a.py")]);
}

#[test]
fn age_trigger_fires_for_a_ready_entry_past_max_wait() {
    let mut core = core_with(100);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    // A newer write is still inside its quiet period when the poll runs.
    core.on_event(EventKind::Modified, path("b.py"), 9.9);

    // a.py is ready and past max_wait_seconds; b.py is not ready yet.
    let batch = core.poll(10.0).expect("batch by age");
    assert_eq!(batch.files_to_change, vec![path("a.py")]);
    assert_eq!(core.pending_files(), vec![path("b.py")]);
}

#[test]
fn quiet_files_stay_behind_for_the_next_batch() {
    let mut core = core_with(2);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::Modified, path("b.py"), 0.0);
    core.on_event(EventKind::Modified, path("c.py"), 0.4);

    // a and b are ready; c is still inside its quiet period.
    let batch = core.poll(0.6).expect("batch");
    assert_eq!(batch.files_to_change, vec![path("a.py"), path("b.py")]);
    assert_eq!(core.pending_files(), vec![path("c.py")]);
}

// -- retry ----------------------------------------------------------------

#[test]
fn database_busy_requeues_then_succeeds() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);

    let first = core.poll(0.6).expect("first batch");
    let finished = core.on_run_finished(first.id, RunOutcome::DatabaseBusy, 0.6);
    let plan = finished.retry.expect("retry scheduled");
    assert_eq!(plan.attempt, 1);
    assert!((0.075..=0.125).contains(&plan.delay_seconds));

    // Not ready until the backoff has elapsed.
    assert!(core.poll(0.6).is_none());

    let retry = core.poll(0.6 + plan.delay_seconds).expect("retry batch");
    assert_eq!(retry.files_to_change, vec![path("a.py")]);
    core.on_run_finished(retry.id, RunOutcome::Done, 0.7);

    let stats = core.stats(0.7);
    assert_eq!(stats.retries, 1);
    assert_eq!(stats.failed, 0);
    assert_eq!(stats.last_batch_outcome, Some(RunOutcome::Done));
}

#[test]
fn retry_budget_exhaustion_records_the_path_as_failed() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);

    let mut now = 0.6;
    let mut batch = core.poll(now).expect("first batch");
    let mut attempts = 0;
    loop {
        let finished = core.on_run_finished(batch.id, RunOutcome::DatabaseBusy, now);
        if finished.failed {
            break;
        }
        let plan = finished.retry.expect("retry scheduled");
        attempts += 1;
        now += plan.delay_seconds;
        batch = core.poll(now).expect("retry batch");
    }

    // The retry budget is 5, so five retries precede the exhausted attempt.
    assert_eq!(attempts, 5);
    assert_eq!(core.failed_paths(), vec![path("a.py")]);
    assert_eq!(core.stats(now).retries, 5);
    assert!(core.poll(now + 1.0).is_none());
}

// -- retry keeps newer work for the same path ------------------------------

#[test]
fn busy_requeue_keeps_a_newer_delete_for_the_same_path() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);

    let first = core.poll(0.5).expect("change batch");
    assert_eq!(first.files_to_change, vec![path("a.py")]);

    // The file is deleted while the change batch is running, and the event is
    // drained into the queue before the run reports back.
    core.on_event(EventKind::Deleted, path("a.py"), 0.6);
    assert!(core.poll(0.6).is_none());

    let finished = core.on_run_finished(first.id, RunOutcome::DatabaseBusy, 0.6);
    let plan = finished.retry.expect("retry scheduled");

    // The retry must wait for the backoff, and must carry the delete — the
    // stale change must not come back.
    assert!(core.poll(0.6).is_none());
    let retry = core.poll(0.6 + plan.delay_seconds).expect("retry batch");
    assert_eq!(retry.files_to_delete, vec![path("a.py")]);
    assert!(retry.files_to_change.is_empty());

    core.on_run_finished(retry.id, RunOutcome::Done, 1.0);
    assert!(core.poll(1.0).is_none());
    assert_eq!(core.failed_paths(), Vec::<PathBuf>::new());
}

#[test]
fn busy_requeue_keeps_a_newer_write_for_the_same_path() {
    let mut core = core_with(1);
    core.on_event(EventKind::Deleted, path("a.py"), 0.0);

    let first = core.poll(0.0).expect("delete batch");
    assert_eq!(first.files_to_delete, vec![path("a.py")]);

    // The path is written again while the delete batch is running.
    core.on_event(EventKind::Modified, path("a.py"), 0.1);
    assert!(core.poll(0.1).is_none());

    let finished = core.on_run_finished(first.id, RunOutcome::DatabaseBusy, 0.1);
    assert!(finished.retry.is_some());

    // The retry must carry the newer write, not the stale delete, and must not
    // run it before its quiet period (0.1s + the debounce) has elapsed.
    let retry = core.poll(0.6).expect("retry batch");
    assert_eq!(retry.files_to_change, vec![path("a.py")]);
    assert!(retry.files_to_delete.is_empty());
}

#[test]
fn a_failed_run_records_the_paths_as_failed() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);

    let batch = core.poll(0.6).expect("batch");
    let finished = core.on_run_finished(batch.id, RunOutcome::Failed, 0.6);

    assert!(finished.failed);
    assert!(finished.retry.is_none());
    assert_eq!(core.failed_paths(), vec![path("a.py")]);
}

#[test]
fn failed_count_stays_cumulative_after_a_later_success() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    let batch = core.poll(0.6).expect("batch");
    core.on_run_finished(batch.id, RunOutcome::Failed, 0.6);
    assert_eq!(core.stats(0.6).failed, 1);

    // A later successful run for the same path does not clear the entry;
    // Python's failed_files set only clears when the service starts.
    core.on_event(EventKind::Created, path("a.py"), 1.0);
    let later = core.poll(1.5).expect("later batch");
    core.on_run_finished(later.id, RunOutcome::Done, 1.6);

    assert_eq!(core.failed_paths(), vec![path("a.py")]);
    assert_eq!(core.stats(1.6).failed, 1);
}

// -- folder events --------------------------------------------------------

#[test]
fn folder_events_are_recorded_as_reconcile_requests() {
    let mut core = core_with(100);
    core.on_event(EventKind::DirCreated, path("src"), 0.0);

    let batch = core.poll(0.0).expect("folder batch");
    assert_eq!(batch.dirs_to_index, vec![path("src")]);
    assert!(batch.dirs_to_delete.is_empty());
}

#[test]
fn latest_folder_request_per_prefix_wins() {
    let mut core = core_with(100);
    core.on_event(EventKind::DirCreated, path("src"), 0.0);
    core.on_event(EventKind::DirDeleted, path("src"), 0.1);

    let batch = core.poll(0.1).expect("folder batch");
    assert_eq!(batch.dirs_to_delete, vec![path("src")]);
    assert!(batch.dirs_to_index.is_empty());
}

#[test]
fn a_rename_reconciles_both_prefixes() {
    let mut core = core_with(100);
    core.on_event(EventKind::DirDeleted, path("old"), 0.0);
    core.on_event(EventKind::DirCreated, path("new"), 0.0);

    let batch = core.poll(0.0).expect("rename batch");
    assert_eq!(batch.dirs_to_delete, vec![path("old")]);
    assert_eq!(batch.dirs_to_index, vec![path("new")]);
}

#[test]
fn busy_requeue_keeps_the_latest_request_for_a_prefix() {
    let mut core = core_with(100);
    core.on_event(EventKind::DirCreated, path("src"), 0.0);

    let first = core.poll(0.0).expect("folder batch");
    assert_eq!(first.dirs_to_index, vec![path("src")]);

    // The folder is deleted while its reconcile batch is running.
    core.on_event(EventKind::DirDeleted, path("src"), 0.1);
    assert!(core.poll(0.1).is_none());

    let finished = core.on_run_finished(first.id, RunOutcome::DatabaseBusy, 0.1);
    let plan = finished.retry.expect("retry scheduled");

    // The retry reconciles the prefix again, with the newest operation.
    let retry = core.poll(0.1 + plan.delay_seconds).expect("retry batch");
    assert_eq!(retry.dirs_to_delete, vec![path("src")]);
    assert!(retry.dirs_to_index.is_empty());
}

#[test]
fn folder_only_retry_budget_exhausts_and_records_the_prefix() {
    let mut core = core_with(100);
    core.on_event(EventKind::DirCreated, path("src"), 0.0);

    let mut now = 0.0;
    let mut batch = core.poll(now).expect("folder batch");
    let mut attempts = 0;
    let mut exhausted = false;
    for _ in 0..10 {
        let finished = core.on_run_finished(batch.id, RunOutcome::DatabaseBusy, now);
        if finished.failed {
            exhausted = true;
            break;
        }
        let plan = finished.retry.expect("retry scheduled");
        attempts += 1;
        // The retry waits for the backoff, even though the batch carries no
        // file entries.
        assert!(core.poll(now).is_none());
        now += plan.delay_seconds;
        match core.poll(now) {
            Some(next) => {
                assert_eq!(next.dirs_to_index, vec![path("src")]);
                batch = next;
            }
            None => break,
        }
    }

    assert!(
        exhausted,
        "a folder-only batch must exhaust the 5-attempt retry budget"
    );
    assert_eq!(attempts, 5);
    assert_eq!(core.failed_paths(), vec![path("src")]);
    assert_eq!(core.stats(now).retries, 5);
    assert!(core.poll(now + 10.0).is_none());
}

// -- empty batch regression ------------------------------------------------
#[test]
fn poll_returns_none_when_only_backoff_work_is_past_max_wait() {
    let mut core = core_with(100);
    // A file queued at t=0 and a folder request arriving much later. The
    // folder request makes the batch fire immediately.
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::DirCreated, path("src"), 10.5);

    let first = core.poll(10.5).expect("batch with the file and folder");
    assert_eq!(first.id, 1);
    assert_eq!(first.files_to_change, vec![path("a.py")]);
    assert_eq!(first.dirs_to_index, vec![path("src")]);

    // The database is busy, so both the file entry and the folder request
    // are requeued behind a retry backoff. The requeued file keeps its old
    // first_queued_at (0.0), so it is already past max_wait_seconds (10.0)
    // even though it cannot run until the backoff elapses.
    let finished = core.on_run_finished(first.id, RunOutcome::DatabaseBusy, 10.5);
    let plan = finished.retry.expect("retry scheduled");
    assert!(plan.delay_seconds > 0.0);

    // Nothing is eligible: the file and the folder request are both in
    // backoff. Their age must not emit an empty batch or consume a batch id.
    assert!(core.poll(10.5).is_none());
    let stats = core.stats(10.5);
    assert_eq!(stats.in_flight, 0);
    assert_eq!(stats.pending, 1);
    assert_eq!(core.folder_requests(), vec![path("src")]);
    assert_eq!(core.tracking_counts(), (0, 0));

    // The retry after the backoff runs both under the next id, proving the
    // refused poll did not consume one.
    let retry = core.poll(10.5 + plan.delay_seconds).expect("retry batch");
    assert_eq!(retry.id, 2);
    assert_eq!(retry.files_to_change, vec![path("a.py")]);
    assert_eq!(retry.dirs_to_index, vec![path("src")]);
}

// -- chunk planning -------------------------------------------------------

#[test]
fn chunk_plan_cuts_the_change_list_and_appends_pending_files() {
    let expanded: Vec<PathBuf> = (0..5).map(|i| path(&format!("e{i}.py"))).collect();
    let pending: Vec<PathBuf> = (0..2).map(|i| path(&format!("p{i}.py"))).collect();

    let chunks = RealtimeConsumerCore::plan_chunks(&expanded, &pending, 3);

    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].files.len(), 3);
    assert_eq!(chunks[1].files.len(), 3);
    assert_eq!(chunks[2].files.len(), 1);
    // Pending files land in the later chunks.
    assert_eq!(chunks[1].files[0], path("e3.py"));
    assert_eq!(chunks[2].files[0], path("p1.py"));
    // The database is released between chunks, not after the last one.
    assert!(chunks[0].release_database_after);
    assert!(chunks[1].release_database_after);
    assert!(!chunks[2].release_database_after);
}

// -- stats ----------------------------------------------------------------

#[test]
fn stats_track_pending_in_flight_and_last_batch() {
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::Modified, path("b.py"), 0.0);

    let batch = core.poll(0.6).expect("batch");
    let stats = core.stats(0.6);
    assert_eq!(stats.pending, 1);
    assert_eq!(stats.in_flight, 1);
    assert_eq!(stats.last_batch_size, 1);
    assert_eq!(stats.last_batch_age_seconds, Some(0.0));

    core.on_run_finished(batch.id, RunOutcome::Done, 1.0);
    let stats = core.stats(1.0);
    assert_eq!(stats.in_flight, 0);
    assert_eq!(stats.last_batch_age_seconds, Some(0.4));
    assert_eq!(stats.last_batch_outcome, Some(RunOutcome::Done));
}

#[test]
fn stats_report_batch_composition_duration_and_flush_deadline() {
    // Milestone 4a's full status model: last-batch composition and duration,
    // pending counts by operation, and the next-flush deadline.
    let mut core = core_with(1);
    core.on_event(EventKind::Modified, path("a.py"), 0.0);
    core.on_event(EventKind::Deleted, path("gone.py"), 0.0);
    core.on_event(EventKind::DirCreated, path("pkg"), 0.0);

    let batch = core.poll(0.6).expect("batch");
    // max_files is 1 here, so one entry runs; the rest stays pending.
    let stats = core.stats(0.6);
    assert_eq!(
        stats.last_batch_files_to_change + stats.last_batch_files_to_delete + stats.last_batch_dirs,
        stats.last_batch_size
    );
    assert_eq!(stats.last_batch_started_at, Some(0.6));
    assert_eq!(stats.last_batch_duration_seconds, None);
    // The delete drains first (priority) plus the folder request; a.py
    // remains as the one pending change.
    assert_eq!(stats.pending_changes, 1);
    assert_eq!(stats.pending_deletes, 0);
    assert_eq!(stats.pending_folders, 0);
    assert_eq!(stats.oldest_pending_age_seconds, Some(0.6));
    // Oldest pending entry was queued at 0.0 and becomes ready at 0.5; the
    // age trigger in this config is core_with's explicit 10.0s max_wait
    // (not DEFAULT_MAX_WAIT_SECONDS, which is 3.0s), so the deadline is
    // max(first_queued_at + max_wait, ready_at) = max(10.0, 0.5).
    let deadline = stats.next_flush_at.expect("deadline while pending");
    assert_eq!(deadline, 10.0);

    core.on_run_finished(batch.id, RunOutcome::Done, 2.6);
    let stats = core.stats(2.6);
    assert_eq!(stats.last_batch_duration_seconds, Some(2.0));
}
