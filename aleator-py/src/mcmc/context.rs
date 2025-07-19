//! MCMC context wrapper for Python-Rust bridging

use crate::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::error::context_error_to_pyerr;
use aleator::context::Context as RustContext;
use aleator_core::backend::{ComputationBackend, SimpleBackend};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// MCMC context wrapper that borrows from the Rust context
/// This is used internally during MCMC sampling to bridge Python and Rust
///
/// We use Send+Sync here because the context is only used temporarily
/// within the GIL-protected scope and the raw pointer is valid for
/// the duration of the MCMC sampling
#[pyclass(name = "MCMCContext")]
pub struct PyMCMCContext {
    pub(crate) ctx_ptr: *mut RustContext<SimpleBackend>,
}

// Safety: The context pointer is only valid during MCMC sampling
// and we ensure all access happens within GIL-protected sections
unsafe impl Send for PyMCMCContext {}
unsafe impl Sync for PyMCMCContext {}

#[pymethods]
impl PyMCMCContext {
    /// Sample from a distribution
    pub fn sample(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        // Safety: The context pointer is valid for the duration of the MCMC sampling
        let ctx = unsafe { &mut *self.ctx_ptr };

        // Try each distribution type
        let result = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        Ok(<SimpleBackend as ComputationBackend>::to_f64(&result))
    }

    /// Observe a value from a distribution
    pub fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        // Safety: The context pointer is valid for the duration of the MCMC sampling
        let ctx = unsafe { &mut *self.ctx_ptr };

        // Try each distribution type
        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.observe(name, &dist.inner, value).map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.observe(name, &dist.inner, value).map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.observe(name, &dist.inner, value).map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.observe(name, &dist.inner, value).map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.observe(name, &dist.inner, value).map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.observe(name, &dist.inner, value).map_err(context_error_to_pyerr)
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        }
    }

    fn __repr__(&self) -> String {
        let _ = self; // Silence unused warning
        "MCMCContext()".to_string()
    }
}
