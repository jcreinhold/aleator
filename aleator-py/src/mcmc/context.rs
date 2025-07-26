//! MCMC context wrapper for Python-Rust bridging
//!
//! This module provides a simplified context that only supports the Native backend,
//! optimized for scalar operations with minimal overhead.

use crate::backend::PyNativeBackend;
use crate::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::error::context_error_to_pyerr;
use aleator::context::{Context as RustContext, MCMCContext as RustMCMCContext};
use aleator_core::backend::{NativeBackend, TensorOps};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use std::sync::Arc;

/// MCMC context that works with Native backend only
///
/// This implementation provides direct access to native MCMC operations
/// with minimal overhead. All values are returned as f64 for optimal performance.
#[pyclass(name = "MCMCContext")]
pub struct PyMCMCContext {
    /// Raw pointer to the actual context
    ctx_ptr: *mut std::ffi::c_void,
    /// Raw pointer to the backend
    backend_ptr: *const NativeBackend<f64>,
    /// Flag to track if this is an MCMCContext (true) or regular Context (false)
    is_mcmc_context: bool,
    /// Safety flag to prevent use-after-free
    is_valid: bool,
}

// Safety: The context pointer is only valid during MCMC sampling
// and we ensure all access happens within GIL-protected sections
unsafe impl Send for PyMCMCContext {}
unsafe impl Sync for PyMCMCContext {}

impl PyMCMCContext {
    /// Create a new `PyMCMCContext` from `MCMCContext`
    pub fn from_native_mcmc_context(
        ctx: *mut RustMCMCContext<NativeBackend<f64>>,
        backend: *const NativeBackend<f64>,
    ) -> Self {
        Self {
            ctx_ptr: ctx.cast::<std::ffi::c_void>(),
            backend_ptr: backend,
            is_mcmc_context: true,
            is_valid: true,
        }
    }

    /// Create a new `PyMCMCContext` from regular `Context`
    pub fn from_native_context(ctx: *mut RustContext<NativeBackend<f64>>, backend: *const NativeBackend<f64>) -> Self {
        Self {
            ctx_ptr: ctx.cast::<std::ffi::c_void>(),
            backend_ptr: backend,
            is_mcmc_context: false,
            is_valid: true,
        }
    }

    /// Invalidate the context to prevent use after the Rust lifetime ends
    pub fn invalidate(&mut self) {
        self.is_valid = false;
        self.ctx_ptr = std::ptr::null_mut();
        self.backend_ptr = std::ptr::null_mut();
    }

    /// Check if the context is still valid
    fn check_valid(&self) -> PyResult<()> {
        if self.is_valid {
            Ok(())
        } else {
            Err(PyRuntimeError::new_err(
                "Context is no longer valid. It can only be used within the model function.",
            ))
        }
    }
}

#[pymethods]
impl PyMCMCContext {
    /// Sample from a distribution
    ///
    /// Args:
    ///     name: Address/name for this sample site
    ///     distribution: Distribution to sample from
    ///
    /// Returns:
    ///     float: Sampled value
    pub fn sample(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.check_valid()?;

        if self.is_mcmc_context {
            self.sample_mcmc_context(name, distribution)
        } else {
            self.sample_regular_context(name, distribution)
        }
    }

    /// Observe a value from a distribution
    ///
    /// Args:
    ///     name: Address/name for this observation site
    ///     distribution: Distribution to observe from
    ///     value: Observed value
    pub fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        self.check_valid()?;

        if self.is_mcmc_context {
            self.observe_mcmc_context(name, distribution, value)
        } else {
            self.observe_regular_context(name, distribution, value)
        }
    }

    /// Enter a hierarchical scope
    pub fn enter_scope(&mut self, name: &str) -> PyResult<()> {
        self.check_valid()?;

        if self.is_mcmc_context {
            let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustMCMCContext<NativeBackend<f64>>>()) };
            ctx.enter_scope(name.to_string());
        } else {
            let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<NativeBackend<f64>>>()) };
            ctx.enter_scope(name.to_string());
        }
        Ok(())
    }

    /// Exit the current scope
    pub fn exit_scope(&mut self) -> PyResult<()> {
        self.check_valid()?;

        if self.is_mcmc_context {
            let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustMCMCContext<NativeBackend<f64>>>()) };
            ctx.exit_scope();
        } else {
            let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<NativeBackend<f64>>>()) };
            ctx.exit_scope();
        }
        Ok(())
    }

    /// Get the backend
    pub fn backend(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.check_valid()?;

        let backend = unsafe { &*self.backend_ptr };
        let py_backend = PyNativeBackend {
            inner: Arc::new(backend.clone()),
        };
        Ok(Py::new(py, py_backend)?.into_any())
    }

    fn __repr__(&self) -> String {
        let ctx_type = if self.is_mcmc_context { "MCMCContext" } else { "Context" };
        format!("{}(backend=Native, valid={})", ctx_type, self.is_valid)
    }
}

// Private helper methods for sampling
impl PyMCMCContext {
    fn sample_mcmc_context(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustMCMCContext<NativeBackend<f64>>>()) };

        // Try each distribution type
        let result = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        Ok(result.as_scalar())
    }

    fn sample_regular_context(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<NativeBackend<f64>>>()) };

        // Try each distribution type
        let result = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)?
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        Ok(result.as_scalar())
    }

    fn observe_mcmc_context(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustMCMCContext<NativeBackend<f64>>>()) };
        let backend = unsafe { &*self.backend_ptr };

        let value_tensor = backend.scalar(value);

        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else {
            Err(PyTypeError::new_err("Unsupported distribution type"))
        }
    }

    fn observe_regular_context(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<NativeBackend<f64>>>()) };
        let backend = unsafe { &*self.backend_ptr };

        let value_tensor = backend.scalar(value);

        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value_tensor)
                .map_err(context_error_to_pyerr)
        } else {
            Err(PyTypeError::new_err("Unsupported distribution type"))
        }
    }
}
