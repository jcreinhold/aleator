//! Generic context wrapper that works with either Native or Burn backends
//!
//! This module provides a Python-friendly context that can work with
//! either `NativeBackend` or `BurnBackend` for automatic differentiation support.

use crate::backend::PyNativeBackend;
#[cfg(feature = "burn-backend")]
use crate::burn_backend::PyAutodiffScalar;
#[cfg(feature = "burn-backend")]
use crate::burn_backend_wrapper::PyBurnBackend;
use crate::distributions_generic::{BackendType, PyNormalGeneric};
use crate::error::context_error_to_pyerr;
use aleator::context::Context as RustContext;
#[cfg(feature = "burn-backend")]
use aleator_core::backend::ComputeBackend;
#[cfg(feature = "burn-backend")]
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::{NativeBackend, TensorOps};
#[cfg(feature = "burn-backend")]
use burn::backend::{Autodiff, NdArray};
#[cfg(feature = "burn-backend")]
use pyo3::exceptions::PyValueError;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyFloat;
use std::sync::{Arc, Mutex};

/// Enum to hold either Native or Burn context
pub enum ContextType {
    Native(Arc<Mutex<RustContext<NativeBackend<f64>>>>),
    #[cfg(feature = "burn-backend")]
    Burn(Arc<Mutex<RustContext<BurnBackend<Autodiff<NdArray<f64>>>>>>),
}

/// Generic context that works with either backend
#[pyclass(name = "ContextGeneric")]
pub struct PyContextGeneric {
    context_type: ContextType,
    backend_type: BackendType,
}

#[pymethods]
impl PyContextGeneric {
    #[new]
    #[pyo3(signature = (backend, seed=None))]
    pub fn new(backend: &Bound<'_, PyAny>, seed: Option<u64>) -> PyResult<Self> {
        // Ignore seed for now - TODO: add seed support
        let _ = seed;

        // Check if it's a NativeBackend
        if let Ok(native_backend) = backend.downcast::<PyNativeBackend>() {
            let native_backend = native_backend.borrow();
            let backend_ref = (*native_backend.inner).clone();
            let ctx = RustContext::new(backend_ref);

            return Ok(Self {
                context_type: ContextType::Native(Arc::new(Mutex::new(ctx))),
                backend_type: BackendType::Native(Arc::clone(&native_backend.inner)),
            });
        }

        // Check if it's a BurnBackend
        #[cfg(feature = "burn-backend")]
        {
            if let Ok(burn_backend) = backend.downcast::<PyBurnBackend>() {
                let burn_backend = burn_backend.borrow();
                let backend_ref = (*burn_backend.inner).clone();
                let ctx = RustContext::new(backend_ref);

                return Ok(Self {
                    context_type: ContextType::Burn(Arc::new(Mutex::new(ctx))),
                    backend_type: BackendType::Burn(Arc::clone(&burn_backend.inner)),
                });
            }
        }

        Err(PyTypeError::new_err(
            "Backend must be either NativeBackend or BurnBackend",
        ))
    }

    /// Sample from a distribution at a given address
    /// Returns float for NativeBackend or AutodiffScalar for BurnBackend
    pub fn sample(&mut self, py: Python<'_>, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        // For now, only support PyNormalGeneric
        if let Ok(dist) = distribution.downcast::<PyNormalGeneric>() {
            let dist = dist.borrow();

            match (&self.context_type, &self.backend_type) {
                (ContextType::Native(ctx), BackendType::Native(backend)) => {
                    let value = {
                        let mut ctx = ctx
                            .lock()
                            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

                        // Create the Rust distribution
                        use aleator_core::distributions::normal;
                        let rust_dist = normal(&**backend, dist.mean(), dist.std());

                        // Sample from it
                        ctx.sample(name.to_string(), &rust_dist)
                            .map_err(context_error_to_pyerr)?
                    };

                    Ok(PyFloat::new(py, value.as_scalar()).into())
                }
                #[cfg(feature = "burn-backend")]
                (ContextType::Burn(ctx), BackendType::Burn(backend)) => {
                    let value = {
                        let mut ctx = ctx
                            .lock()
                            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

                        // Create the Rust distribution
                        use aleator_core::distributions::normal;
                        let rust_dist = normal(&**backend, dist.mean(), dist.std());

                        // Sample from it
                        ctx.sample(name.to_string(), &rust_dist)
                            .map_err(context_error_to_pyerr)?
                    };

                    // Return as AutodiffScalar
                    let scalar = PyAutodiffScalar { inner: Some(value) };
                    Py::new(py, scalar).map(Into::into)
                }
                _ => Err(PyRuntimeError::new_err("Context and distribution backend mismatch")),
            }
        } else {
            Err(PyTypeError::new_err(
                "Distribution must be created with the same backend as the context",
            ))
        }
    }

    /// Observe a value from a distribution at a given address
    pub fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        // For now, only support PyNormalGeneric
        if let Ok(dist) = distribution.downcast::<PyNormalGeneric>() {
            let dist = dist.borrow();

            match &self.context_type {
                ContextType::Native(ctx) => {
                    // Extract float value first
                    let val: f64 = value.extract()?;

                    // Create the Rust distribution
                    if let BackendType::Native(backend) = &self.backend_type {
                        use aleator_core::distributions::normal;
                        let rust_dist = normal(&**backend, dist.mean(), dist.std());
                        let tensor = backend.scalar(val);

                        // Observe it
                        ctx.lock()
                            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                            .observe(name.to_string(), &rust_dist, tensor)
                            .map_err(context_error_to_pyerr)?;
                        Ok(())
                    } else {
                        Err(PyRuntimeError::new_err("Backend mismatch"))
                    }
                }
                #[cfg(feature = "burn-backend")]
                ContextType::Burn(ctx) => {
                    // Extract value first - could be float or AutodiffScalar
                    if let BackendType::Burn(backend) = &self.backend_type {
                        use aleator_core::distributions::normal;
                        let rust_dist = normal(&**backend, dist.mean(), dist.std());

                        // Handle both float and AutodiffScalar inputs
                        let tensor = if let Ok(val) = value.extract::<f64>() {
                            backend.scalar(val)
                        } else if let Ok(autodiff_scalar) = value.downcast::<PyAutodiffScalar>() {
                            let autodiff_scalar = autodiff_scalar.borrow();
                            if let Some(ref t) = autodiff_scalar.inner {
                                t.clone()
                            } else {
                                return Err(PyValueError::new_err("AutodiffScalar not initialized"));
                            }
                        } else {
                            return Err(PyTypeError::new_err("Value must be float or AutodiffScalar"));
                        };

                        ctx.lock()
                            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                            .observe(name.to_string(), &rust_dist, tensor)
                            .map_err(context_error_to_pyerr)?;
                        Ok(())
                    } else {
                        Err(PyRuntimeError::new_err("Backend mismatch"))
                    }
                }
            }
        } else {
            Err(PyTypeError::new_err(
                "Distribution must be created with the same backend as the context",
            ))
        }
    }

    /// Get the total log probability of the trace
    pub fn total_log_prob(&self) -> PyResult<f64> {
        match &self.context_type {
            ContextType::Native(ctx) => {
                let trace = ctx
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                    .trace();
                let trace_lock = trace
                    .read()
                    .map_err(|_| PyRuntimeError::new_err("Failed to read trace"))?;
                Ok(trace_lock.total_log_prob().as_scalar())
            }
            #[cfg(feature = "burn-backend")]
            ContextType::Burn(ctx) => {
                let trace = ctx
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                    .trace();
                let trace_lock = trace
                    .read()
                    .map_err(|_| PyRuntimeError::new_err("Failed to read trace"))?;
                Ok(trace_lock.total_log_prob().as_scalar())
            }
        }
    }

    /// Clear the execution trace
    pub fn clear_trace(&mut self) -> PyResult<()> {
        match &self.context_type {
            ContextType::Native(ctx) => ctx
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                .clear_trace()
                .map_err(|e| PyRuntimeError::new_err(format!("Failed to clear trace: {e}"))),
            #[cfg(feature = "burn-backend")]
            ContextType::Burn(ctx) => ctx
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                .clear_trace()
                .map_err(|e| PyRuntimeError::new_err(format!("Failed to clear trace: {e}"))),
        }
    }

    /// Get the backend type as a string
    #[getter]
    const fn backend_type(&self) -> &str {
        match &self.backend_type {
            BackendType::Native(_) => "Native",
            #[cfg(feature = "burn-backend")]
            BackendType::Burn(_) => "Burn",
        }
    }

    fn __repr__(&self) -> String {
        format!("ContextGeneric(backend={})", self.backend_type())
    }
}
