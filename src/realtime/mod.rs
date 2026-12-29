//! Realtime indexing consumer core (Milestone 1).
//!
//! A deterministic state machine that ports the decision-making of the Python
//! realtime consumer (`chunkhound/services/realtime/`) into Rust, with no PyO3
//! and no DuckDB so it can be built and tested in isolation. Milestone 2 wires
//! it to Python and to the database handover.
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

// Milestone 2: the consumer runtime and its PyO3 surface. `RustRealtimeConsumer`
// is registered in `lib.rs`; the runtime traits are the seam tests drive.
pub mod consumer;

#[allow(unused_imports)]
pub use consumer::{
    BatchRunResult, BatchRunner, Clock, ConsumerRuntime, ConsumerStatus, FolderExpander,
    RustRealtimeConsumer, SystemClock,
};
#[allow(unused_imports)]
pub use state_machine::{RealtimeConsumerConfig, RealtimeConsumerCore};
#[allow(unused_imports)]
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
