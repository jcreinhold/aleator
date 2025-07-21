//! Python bindings for compute backends

use aleator_core::backend::NativeBackend;
use pyo3::prelude::*;
use std::sync::Arc;

/// Python wrapper for NativeBackend
#[pyclass(name = "NativeBackend")]
#[derive(Clone)]
pub struct PyNativeBackend {
    pub inner: Arc<NativeBackend<f64>>,
}

#[pymethods]
impl PyNativeBackend {
    /// Create a new NativeBackend for f64 computations
    #[new]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(NativeBackend::<f64>::new()),
        }
    }

    fn __repr__(&self) -> String {
        let _ = self; // Silence unused warning
        "NativeBackend(dtype=float64)".to_string()
    }
}

impl Default for PyNativeBackend {
    fn default() -> Self {
        Self::new()
    }
}
