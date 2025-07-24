//! Python wrapper for `BurnBackend` to expose it as a computation backend
//!
//! This module provides the `PyBurnBackend` class that wraps `BurnBackend<Autodiff<NdArray<f64>>>`
//! to enable automatic differentiation in Python.

#[cfg(feature = "burn-backend")]
use aleator_core::backend::burn::BurnBackend;
#[cfg(feature = "burn-backend")]
use burn::backend::{Autodiff, NdArray};
#[cfg(not(feature = "burn-backend"))]
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
#[cfg(feature = "burn-backend")]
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
#[pyclass(name = "BurnBackend")]
#[derive(Clone)]
pub struct PyBurnBackend {
    #[cfg(feature = "burn-backend")]
    pub(crate) inner: Arc<BurnBackend<Autodiff<NdArray<f64>>>>,
    #[cfg(not(feature = "burn-backend"))]
    _phantom: std::marker::PhantomData<()>,
}

#[pymethods]
impl PyBurnBackend {
    /// Create a new Burn backend with automatic differentiation support
    #[new]
    fn new() -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
            Ok(Self {
                inner: Arc::new(backend),
            })
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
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

    fn __eq__(&self, other: &Self) -> bool {
        // Two burn backends are considered equal if they're both burn backends
        // In the future we might want to compare configurations
        #[cfg(feature = "burn-backend")]
        {
            // For now, all burn backends are considered equal
            let _ = other;
            true
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            let _ = other;
            false
        }
    }
}
