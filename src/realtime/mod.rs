//! Realtime indexing consumer.
//!
//! This private module has two layers:
//!
//! - `state_machine` and `types` are pure Rust (no PyO3, no DuckDB). The
//!   deterministic state machine ports the decision-making of the Python
//!   realtime consumer (`chunkhound/services/realtime/`) so it can be built
//!   and tested in isolation.
//! - `consumer` is the runtime layer: the [`ConsumerRuntime`] engine, the
//!   [`BatchRunner`] and [`FolderExpander`] seams it drives, and the PyO3
//!   wrapper [`RustRealtimeConsumer`] registered in `lib.rs`.
//!
//! Entry points on [`RealtimeConsumerCore`]:
//!
//! - [`RealtimeConsumerCore::on_event`] — the producer hands off an event.
//!   Returns whether it was accepted, and `queue_full` when the bounded event
//!   buffer refused it.
//! - [`RealtimeConsumerCore::poll`] — drains buffered events and returns the
//!   next [`Batch`] when a flush trigger has fired.
//! - [`RealtimeConsumerCore::on_run_finished`] — reports the outcome of a batch
//!   run (*done*, *database busy* or *failed*) and returns the retry decision.
//!
//! The clock is injected: every entry point takes `now` in seconds, so tests
//! drive time directly instead of sleeping.

mod state_machine;
mod types;

// The consumer runtime and its PyO3 surface. `RustRealtimeConsumer` is
// registered in `lib.rs`; the runtime traits are the seam tests drive.
pub mod consumer;

#[allow(unused_imports)]
// Re-exported for sibling modules and tests through `crate::realtime::*`.
pub use consumer::{
    BatchRunResult, BatchRunner, Clock, ConsumerRuntime, ConsumerStatus, FolderExpander,
    RustRealtimeConsumer, SystemClock,
};
#[allow(unused_imports)]
// Re-exported for sibling modules and tests through `crate::realtime::*`.
pub use state_machine::{RealtimeConsumerConfig, RealtimeConsumerCore};
#[allow(unused_imports)]
// Re-exported for sibling modules and tests through `crate::realtime::*`.
pub use types::{
    Batch, ChangeChunk, EventKind, Operation, OverflowSnapshot, OverflowState, ResyncRequest,
    RetryPlan, RunFinished, RunOutcome, Stats, SubmitOutcome, SubmitRejectReason, DEBOUNCE_SECONDS,
    DEFAULT_MAX_FILES, DEFAULT_MAX_WAIT_SECONDS, EVENT_BUFFER_CAPACITY, EVENT_DEDUP_WINDOW_SECONDS,
    MAX_RETRY_BUDGET, RETRY_BASE_DELAY_SECONDS,
};

#[cfg(test)]
mod tests;

#[cfg(test)]
mod consumer_tests;
