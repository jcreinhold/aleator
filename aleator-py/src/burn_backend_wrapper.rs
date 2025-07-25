//! Python wrapper for `BurnBackend` to expose it as a computation backend
//!
//! This module provides the `PyBurnBackend` class that wraps `BurnBackend<Autodiff<NdArray<f64>>>`
//! to enable automatic differentiation in Python.

use aleator_core::backend::burn::BurnBackend;
use burn::backend::{Autodiff, NdArray};
use pyo3::prelude::*;
use std::sync::Arc;

/// Python wrapper for the Burn autodiff backend
///
/// This backend enables automatic differentiation for probabilistic programs,
/// allowing gradient-based inference methods like HMC and NUTS.
///
/// Example:
///     >>> backend = aleator.BurnBackend()
///     >>> dist = aleator.normal(backend, 0.0, 1.0)
///     >>> # Use with context for gradient computation
///     >>> ctx = aleator.Context(backend)
#[pyclass(name = "BurnBackend", module = "aleator")]
#[derive(Clone)]
pub struct PyBurnBackend {
    pub(crate) inner: Arc<BurnBackend<Autodiff<NdArray<f64>>>>,
}

impl PyBurnBackend {
    pub(crate) fn inner_backend(&self) -> &Arc<BurnBackend<Autodiff<NdArray<f64>>>> {
        &self.inner
    }

    /// Create a new `PyBurnBackend` for internal use
    #[allow(dead_code)] // May be used in future when we allow direct backend instantiation
    pub(crate) fn new_internal() -> Self {
        let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
        Self {
            inner: Arc::new(backend),
        }
    }
}

#[pymethods]
impl PyBurnBackend {
    /// Create a new Burn backend with automatic differentiation support
    #[new]
    fn new() -> PyResult<Self> {
        let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
        Ok(Self {
            inner: Arc::new(backend),
        })
    }

    /// Check if this backend supports automatic differentiation
    #[getter]
    fn supports_autodiff(&self) -> bool {
        true
    }

    /// Get the backend type name
    #[getter]
    fn backend_type(&self) -> &'static str {
        "BurnBackend<Autodiff<NdArray<f64>>>"
    }

    fn __repr__(&self) -> String {
        "BurnBackend(autodiff=true)".to_string()
    }

    fn __str__(&self) -> String {
        "BurnBackend with automatic differentiation".to_string()
    }

    fn __eq__(&self, _other: &Self) -> bool {
        // Two burn backends are considered equal
        true
    }
}
