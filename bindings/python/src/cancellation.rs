use pyo3::prelude::*;
use rustedscithe_core::numerical::cancellation::CancellationToken;

/// Thread-safe cooperative cancellation signal for native solver calls.
#[pyclass(name = "CancellationToken", module = "rustedscithe")]
#[derive(Clone, Default)]
pub struct PyCancellationToken {
    pub(crate) inner: CancellationToken,
}

#[pymethods]
impl PyCancellationToken {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Request cancellation. Repeated requests are harmless.
    fn cancel(&self) {
        self.inner.cancel();
    }

    /// Whether a native solver has a cancellation request to observe.
    #[getter]
    fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}
