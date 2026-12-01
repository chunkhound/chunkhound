use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pyo3::create_exception!(
    chunkhound_native,
    PipelineCancelledError,
    pyo3::exceptions::PyException
);

/// Cancellation flag shared between Python and native work. Cloning shares the flag.
#[pyclass(frozen)]
#[derive(Debug, Clone, Default)]
pub(crate) struct PipelineCancellationToken {
    stopped: Arc<AtomicBool>,
}

#[pymethods]
impl PipelineCancellationToken {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn cancel(&self) {
        self.stopped.store(true, Ordering::Release);
    }

    fn is_cancelled(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
}
