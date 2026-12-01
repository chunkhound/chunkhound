use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

// PyO3 0.22's create_exception! emits cfg(feature = "gil-refs"), a feature that
// belongs to PyO3, not this crate.
#[allow(unexpected_cfgs)]
mod exceptions {
    pyo3::create_exception!(
        chunkhound_native,
        PipelineCancelledError,
        pyo3::exceptions::PyException
    );
}
pub(crate) use exceptions::PipelineCancelledError;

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
