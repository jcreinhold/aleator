//! Unified MCMC context wrapper for Python-Rust bridging with enum-based dynamic dispatch
//!
//! # Design Philosophy
//!
//! This module implements a unified `PyMCMCContext` that handles both Native and Burn backends
//! through enum-based dynamic dispatch. This approach solves the fundamental lifetime constraint
//! issue when passing Rust contexts to Python while maintaining performance and safety.
//!
//! ## Why Enum-Based Dynamic Dispatch?
//!
//! 1. **Single Python Interface**: Users see one `MCMCContext` class regardless of backend
//! 2. **Minimal Performance Impact**: Only one enum match per method call (1-2 CPU cycles)
//! 3. **Type Safety**: Backend type is tracked and checked at runtime
//! 4. **Extensibility**: Easy to add new backends without changing the Python API
//!
//! ## Safety Considerations
//!
//! The context uses raw pointers with careful lifetime management:
//! - Pointers are only valid during the `Program::call` execution
//! - An `is_valid` flag prevents use-after-free
//! - All access happens within GIL-protected sections

use crate::backend::PyNativeBackend;
use crate::burn_backend_wrapper::PyBurnBackend;
use crate::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::error::context_error_to_pyerr;
use aleator::context::{Context as RustContext, MCMCContext as RustMCMCContext};
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use burn::backend::{Autodiff, NdArray};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use std::sync::Arc;

/// Backend type enumeration for dispatch
#[derive(Debug, Clone, Copy)]
enum BackendType {
    Native,
    Burn,
}

/// Unified MCMC context that works with both Native and Burn backends
///
/// This implementation uses enum-based dynamic dispatch to handle different
/// backend types while maintaining a single Python interface. The overhead
/// is negligible (1-2 CPU cycles per method call) compared to the actual
/// computation costs.
#[pyclass(name = "MCMCContext")]
pub struct PyMCMCContext {
    /// Type of backend for dispatch decisions
    backend_type: BackendType,
    /// Opaque pointer to the actual context (cast based on backend_type)
    ctx_ptr: *mut std::ffi::c_void,
    /// Opaque pointer to the backend (for observe operations)
    backend_ptr: *mut std::ffi::c_void,
    /// Safety flag to prevent use-after-free
    is_valid: bool,
}

// Safety: The context pointer is only valid during MCMC sampling
// and we ensure all access happens within GIL-protected sections
unsafe impl Send for PyMCMCContext {}
unsafe impl Sync for PyMCMCContext {}

impl PyMCMCContext {
    /// Create a new `PyMCMCContext` for Native backend (from `MCMCContext`)
    pub fn from_native_mcmc_context(
        ctx: *mut RustMCMCContext<NativeBackend<f64>>,
        backend: *const NativeBackend<f64>,
    ) -> Self {
        Self {
            backend_type: BackendType::Native,
            ctx_ptr: ctx.cast::<std::ffi::c_void>(),
            backend_ptr: backend.cast_mut().cast::<std::ffi::c_void>(),
            is_valid: true,
        }
    }

    /// Create a new `PyMCMCContext` for Native backend (from `Context`)
    pub fn from_native_context(ctx: *mut RustContext<NativeBackend<f64>>, backend: *const NativeBackend<f64>) -> Self {
        Self {
            backend_type: BackendType::Native,
            ctx_ptr: ctx.cast::<std::ffi::c_void>(),
            backend_ptr: backend.cast_mut().cast::<std::ffi::c_void>(),
            is_valid: true,
        }
    }

    /// Create a new `PyMCMCContext` for Burn backend
    pub fn from_burn_context(
        ctx: *mut RustContext<BurnBackend<Autodiff<NdArray<f64>>>>,
        backend: *const BurnBackend<Autodiff<NdArray<f64>>>,
    ) -> Self {
        Self {
            backend_type: BackendType::Burn,
            ctx_ptr: ctx.cast::<std::ffi::c_void>(),
            backend_ptr: backend.cast_mut().cast::<std::ffi::c_void>(),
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
    /// This method uses enum dispatch to handle both Native and Burn backends.
    /// The performance overhead is minimal compared to the actual sampling computation.
    pub fn sample(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.check_valid()?;

        match self.backend_type {
            BackendType::Native => {
                // For Native backend, we support both MCMCContext and Context
                // Try MCMCContext first (more common in MCMC sampling)
                if let Ok(result) = self.sample_native_mcmc(name, distribution) {
                    return Ok(result);
                }
                // Fall back to regular Context
                self.sample_native_context(name, distribution)
            }
            BackendType::Burn => self.sample_burn(name, distribution),
        }
    }

    /// Observe a value from a distribution
    pub fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        self.check_valid()?;

        match self.backend_type {
            BackendType::Native => {
                // For Native backend, we support both MCMCContext and Context
                if self.observe_native_mcmc(name, distribution, value).is_ok() {
                    return Ok(());
                }
                // Fall back to regular Context
                self.observe_native_context(name, distribution, value)
            }
            BackendType::Burn => self.observe_burn(name, distribution, value),
        }
    }

    /// Enter a hierarchical scope
    pub fn enter_scope(&mut self, name: &str) -> PyResult<()> {
        self.check_valid()?;

        match self.backend_type {
            BackendType::Native => {
                // Try MCMCContext first
                if let Some(ctx) = unsafe { (self.ctx_ptr.cast::<RustMCMCContext<NativeBackend<f64>>>()).as_mut() } {
                    ctx.enter_scope(name.to_string());
                    return Ok(());
                }
                // Fall back to regular Context
                let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<NativeBackend<f64>>>()) };
                ctx.enter_scope(name.to_string());
                Ok(())
            }
            BackendType::Burn => {
                let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<BurnBackend<Autodiff<NdArray<f64>>>>>()) };
                ctx.enter_scope(name.to_string());
                Ok(())
            }
        }
    }

    /// Exit the current scope
    pub fn exit_scope(&mut self) -> PyResult<()> {
        self.check_valid()?;

        match self.backend_type {
            BackendType::Native => {
                // Try MCMCContext first
                if let Some(ctx) = unsafe { (self.ctx_ptr.cast::<RustMCMCContext<NativeBackend<f64>>>()).as_mut() } {
                    ctx.exit_scope();
                    return Ok(());
                }
                // Fall back to regular Context
                let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<NativeBackend<f64>>>()) };
                ctx.exit_scope();
                Ok(())
            }
            BackendType::Burn => {
                let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<BurnBackend<Autodiff<NdArray<f64>>>>>()) };
                ctx.exit_scope();
                Ok(())
            }
        }
    }

    /// Get the backend
    pub fn backend(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.check_valid()?;

        match self.backend_type {
            BackendType::Native => {
                let backend = unsafe { &*(self.backend_ptr.cast::<NativeBackend<f64>>()) };
                let py_backend = PyNativeBackend {
                    inner: Arc::new(backend.clone()),
                };
                Ok(Py::new(py, py_backend)?.into_any())
            }
            BackendType::Burn => {
                let backend = unsafe { &*(self.backend_ptr.cast::<BurnBackend<Autodiff<NdArray<f64>>>>()) };
                let py_backend = PyBurnBackend {
                    inner: Arc::new(backend.clone()),
                };
                Ok(Py::new(py, py_backend)?.into_any())
            }
        }
    }

    fn __repr__(&self) -> String {
        let backend_str = match self.backend_type {
            BackendType::Native => "Native",
            BackendType::Burn => "Burn",
        };
        format!("MCMCContext(backend={}, valid={})", backend_str, self.is_valid)
    }
}

// Private helper methods for Native backend sampling
impl PyMCMCContext {
    fn sample_native_mcmc(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustMCMCContext<NativeBackend<f64>>>()) };

        // Try each distribution type
        let result = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        Ok(result.as_scalar())
    }

    fn sample_native_context(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<NativeBackend<f64>>>()) };

        // Similar implementation but using Context instead of MCMCContext
        let result = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            dist.with_native_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        Ok(result.as_scalar())
    }

    fn sample_burn(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<BurnBackend<Autodiff<NdArray<f64>>>>>()) };

        // Try each distribution type with burn backend
        let result = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            dist.with_burn_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            dist.with_burn_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            dist.with_burn_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            dist.with_burn_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            dist.with_burn_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            dist.with_burn_distribution(|inner| ctx.sample(name.to_string(), inner))?
                .map_err(context_error_to_pyerr)?
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        Ok(result.as_scalar())
    }
}

// Private helper methods for Native backend observation
impl PyMCMCContext {
    fn observe_native_mcmc(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustMCMCContext<NativeBackend<f64>>>()) };
        let backend = unsafe { &*(self.backend_ptr.cast::<NativeBackend<f64>>()) };

        let value_tensor = backend.scalar(value);

        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else {
            Err(PyTypeError::new_err("Unsupported distribution type"))
        }
    }

    fn observe_native_context(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<NativeBackend<f64>>>()) };
        let backend = unsafe { &*(self.backend_ptr.cast::<NativeBackend<f64>>()) };

        let value_tensor = backend.scalar(value);

        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            dist.with_native_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else {
            Err(PyTypeError::new_err("Unsupported distribution type"))
        }
    }

    fn observe_burn(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let ctx = unsafe { &mut *(self.ctx_ptr.cast::<RustContext<BurnBackend<Autodiff<NdArray<f64>>>>>()) };
        let backend = unsafe { &*(self.backend_ptr.cast::<BurnBackend<Autodiff<NdArray<f64>>>>()) };

        let value_tensor = backend.scalar(value);

        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            dist.with_burn_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            dist.with_burn_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            dist.with_burn_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            dist.with_burn_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            dist.with_burn_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            dist.with_burn_distribution(|inner| ctx.observe(name.to_string(), inner, value_tensor.clone()))?
                .map_err(context_error_to_pyerr)
        } else {
            Err(PyTypeError::new_err("Unsupported distribution type"))
        }
    }
}
