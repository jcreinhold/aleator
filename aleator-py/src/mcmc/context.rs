//! MCMC context wrapper for Python-Rust bridging

use crate::backend::PyNativeBackend;
use crate::distributions_old::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormalOld, PyUniform};
use crate::error::context_error_to_pyerr;
use aleator::context::MCMCContext as RustMCMCContext;
use aleator_core::backend::{NativeBackend, TensorOps};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use std::sync::Arc;

/// MCMC context wrapper that borrows from the Rust context
/// This is used internally during MCMC sampling to bridge Python and Rust
///
/// We use Send+Sync here because the context is only used temporarily
/// within the GIL-protected scope and the raw pointer is valid for
/// the duration of the MCMC sampling
#[pyclass(name = "MCMCContext")]
pub struct PyMCMCContext {
    pub(crate) ctx_ptr: *mut RustMCMCContext<NativeBackend<f64>>,
    pub(crate) backend: *const NativeBackend<f64>,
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
        let result = if let Ok(dist) = distribution.extract::<PyRef<PyNormalOld>>() {
            ctx.sample(name.to_string(), &(*dist).inner)
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.sample(name.to_string(), &(*dist).inner)
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.sample(name.to_string(), &(*dist).inner)
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.sample(name.to_string(), &(*dist).inner)
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.sample(name.to_string(), &(*dist).inner)
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.sample(name.to_string(), &(*dist).inner)
                .map_err(context_error_to_pyerr)?
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        Ok(result.as_scalar())
    }

    /// Observe a value from a distribution
    pub fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        // Safety: The context and backend pointers are valid for the duration of the MCMC sampling
        let ctx = unsafe { &mut *self.ctx_ptr };
        let backend = unsafe { &*self.backend };

        // Convert f64 to tensor
        let value_tensor = backend.scalar(value);

        // Try each distribution type
        if let Ok(dist) = distribution.extract::<PyRef<PyNormalOld>>() {
            ctx.observe(name.to_string(), &(*dist).inner, value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.observe(name.to_string(), &(*dist).inner, value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.observe(name.to_string(), &(*dist).inner, value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.observe(name.to_string(), &(*dist).inner, value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.observe(name.to_string(), &(*dist).inner, value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.observe(name.to_string(), &(*dist).inner, value_tensor)
                .map_err(context_error_to_pyerr)
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        }
    }

    /// Enter a hierarchical scope
    pub fn enter_scope(&mut self, name: &str) -> PyResult<()> {
        // Safety: The context pointer is valid for the duration of the MCMC sampling
        let ctx = unsafe { &mut *self.ctx_ptr };
        ctx.enter_scope(name.to_string());
        Ok(())
    }

    /// Exit the current scope
    pub fn exit_scope(&mut self) -> PyResult<()> {
        // Safety: The context pointer is valid for the duration of the MCMC sampling
        let ctx = unsafe { &mut *self.ctx_ptr };
        ctx.exit_scope();
        Ok(())
    }

    /// Get the backend
    pub fn backend(&self) -> PyNativeBackend {
        // Safety: The backend pointer is valid for the duration of the MCMC sampling
        let backend = unsafe { &*self.backend };
        PyNativeBackend {
            inner: Arc::new(backend.clone()),
        }
    }

    fn __repr__(&self) -> String {
        let _ = self; // Silence unused warning
        "MCMCContext()".to_string()
    }
}
