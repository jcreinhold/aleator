//! Python wrapper for execution context

use crate::backend::PyNativeBackend;
use crate::burn_backend_wrapper::PyBurnBackend;
use crate::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::error::context_error_to_pyerr;
use crate::trace::PyExecutionTrace;
use aleator::context::Context as RustContext;
use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

use aleator_core::backend::burn::BurnBackend;

use burn::backend::{Autodiff, NdArray};

/// Enum to hold different backend types for the unified context
enum ContextBackend {
    Native {
        context: Arc<Mutex<RustContext<NativeBackend<f64>>>>,
        backend: Arc<NativeBackend<f64>>,
    },

    Burn {
        context: Arc<Mutex<RustContext<BurnBackend<Autodiff<NdArray<f64>>>>>>,
        #[allow(dead_code)] // Will be used when burn backend methods are implemented
        backend: Arc<BurnBackend<Autodiff<NdArray<f64>>>>,
    },
}

/// Python wrapper for execution context that supports multiple backends
///
/// This unified context can work with either NativeBackend or BurnBackend,
/// providing a consistent API regardless of the backend choice.
#[pyclass(name = "Context")]
pub struct PyContext {
    /// The backend-specific context and backend instance
    backend_context: ContextBackend,
}

#[pymethods]
impl PyContext {
    /// Create a new unified context that works with any supported backend
    ///
    /// Args:
    ///     backend: Either a NativeBackend or BurnBackend instance
    ///     seed: Optional random seed (currently ignored, TODO: implement)
    ///
    /// Example:
    ///     >>> native_backend = aleator.NativeBackend()
    ///     >>> ctx = aleator.Context(native_backend)
    ///     >>>
    ///     >>> # Or with burn backend:
    ///     >>> burn_backend = aleator.BurnBackend()
    ///     >>> ctx = aleator.Context(burn_backend)
    #[new]
    #[pyo3(signature = (backend, seed=None))]
    #[allow(unused_variables)] // burn_backend may be unused when feature is disabled
    pub fn new(backend: &Bound<'_, PyAny>, seed: Option<u64>) -> PyResult<Self> {
        // For now, ignore seed - TODO: Add seed support to aleator Context API
        let _ = seed;

        let backend_context = if let Ok(native_backend) = backend.extract::<PyRef<PyNativeBackend>>() {
            // Native backend case
            let backend_ref = (*native_backend.inner).clone();
            let ctx = RustContext::new(backend_ref);
            ContextBackend::Native {
                context: Arc::new(Mutex::new(ctx)),
                backend: Arc::clone(&native_backend.inner),
            }
        } else if let Ok(burn_backend) = backend.extract::<PyRef<PyBurnBackend>>() {
            // Burn backend case

            let backend_arc = burn_backend.inner_backend();
            let backend_ref = (**backend_arc).clone();
            let ctx = RustContext::new(backend_ref);
            ContextBackend::Burn {
                context: Arc::new(Mutex::new(ctx)),
                backend: Arc::clone(backend_arc),
            }
        } else {
            return Err(PyTypeError::new_err("Expected NativeBackend or BurnBackend"));
        };

        Ok(Self { backend_context })
    }

    /// Sample from a distribution at a given address
    ///
    /// Works with any backend type and returns f64 values for consistent Python interface.
    pub fn sample(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        match &self.backend_context {
            ContextBackend::Native { context, .. } => {
                let mut ctx = context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

                // Try each distribution type with native backend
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

            ContextBackend::Burn { context, .. } => {
                let mut ctx = context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

                // Try each distribution type using with_burn_distribution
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

                // Convert burn tensor to f64
                Ok(result.as_scalar())
            }
        }
    }

    /// Observe a value from a distribution
    ///
    /// Works with any backend type, converting f64 values to appropriate tensor types.
    pub fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        match &self.backend_context {
            ContextBackend::Native { context, backend } => {
                let mut ctx = context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

                // Convert f64 to tensor using native backend
                let value_tensor = backend.scalar(value);

                // Try each distribution type with native backend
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
                    return Err(PyTypeError::new_err("Unsupported distribution type"));
                }
            }

            ContextBackend::Burn { context, backend } => {
                let mut ctx = context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

                // Convert f64 to burn tensor
                let value_tensor = backend.scalar(value);

                // Try each distribution type using with_burn_distribution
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
                    return Err(PyTypeError::new_err("Unsupported distribution type"));
                }
            }
        }
    }

    /// Batch sample multiple values - more efficient than multiple sample calls
    pub fn sample_batch<'py>(
        &mut self,
        py: Python<'py>,
        names: Vec<String>,
        distribution: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        match &self.backend_context {
            ContextBackend::Native { context, .. } => {
                let mut ctx = context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

                let capacity = names.len();
                let mut samples = Vec::with_capacity(capacity);

                for name in names {
                    let sample = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
                        dist.with_native_distribution(|inner| ctx.sample(&name, inner))?
                            .map_err(context_error_to_pyerr)?
                            .as_scalar()
                    } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
                        dist.with_native_distribution(|inner| ctx.sample(&name, inner))?
                            .map_err(context_error_to_pyerr)?
                            .as_scalar()
                    } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
                        dist.with_native_distribution(|inner| ctx.sample(&name, inner))?
                            .map_err(context_error_to_pyerr)?
                            .as_scalar()
                    } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
                        dist.with_native_distribution(|inner| ctx.sample(&name, inner))?
                            .map_err(context_error_to_pyerr)?
                            .as_scalar()
                    } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
                        dist.with_native_distribution(|inner| ctx.sample(&name, inner))?
                            .map_err(context_error_to_pyerr)?
                            .as_scalar()
                    } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
                        dist.with_native_distribution(|inner| ctx.sample(&name, inner))?
                            .map_err(context_error_to_pyerr)?
                            .as_scalar()
                    } else {
                        return Err(PyTypeError::new_err("Unsupported distribution type"));
                    };
                    samples.push(sample);
                }

                Ok(samples.into_pyarray(py))
            }

            ContextBackend::Burn { .. } => Err(PyRuntimeError::new_err(
                "Burn backend batch sampling not yet implemented.",
            )),
        }
    }

    /// Batch observe multiple values - more efficient than multiple observe calls
    pub fn observe_batch<'py>(
        &mut self,
        _py: Python<'py>,
        names: Vec<String>,
        distribution: &Bound<'_, PyAny>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<()> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;
        if names.len() != values_slice.len() {
            return Err(PyValueError::new_err("Names and values must have the same length"));
        }

        match &self.backend_context {
            ContextBackend::Native { context, backend } => {
                let mut ctx = context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

                for (name, &value) in names.into_iter().zip(values_slice.iter()) {
                    let value_tensor = backend.scalar(value);

                    if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
                        dist.with_native_distribution(|inner| ctx.observe(&name, inner, value_tensor.clone()))?
                            .map_err(context_error_to_pyerr)?;
                    } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
                        dist.with_native_distribution(|inner| ctx.observe(&name, inner, value_tensor.clone()))?
                            .map_err(context_error_to_pyerr)?;
                    } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
                        dist.with_native_distribution(|inner| ctx.observe(&name, inner, value_tensor.clone()))?
                            .map_err(context_error_to_pyerr)?;
                    } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
                        dist.with_native_distribution(|inner| ctx.observe(&name, inner, value_tensor.clone()))?
                            .map_err(context_error_to_pyerr)?;
                    } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
                        dist.with_native_distribution(|inner| ctx.observe(&name, inner, value_tensor.clone()))?
                            .map_err(context_error_to_pyerr)?;
                    } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
                        dist.with_native_distribution(|inner| ctx.observe(&name, inner, value_tensor.clone()))?
                            .map_err(context_error_to_pyerr)?;
                    } else {
                        return Err(PyTypeError::new_err("Unsupported distribution type"));
                    }
                }

                Ok(())
            }

            ContextBackend::Burn { .. } => Err(PyRuntimeError::new_err(
                "Burn backend batch observation not yet implemented.",
            )),
        }
    }

    /// Enter a hierarchical scope
    pub fn enter_scope(&mut self, name: &str) -> PyResult<()> {
        match &self.backend_context {
            ContextBackend::Native { context, .. } => {
                context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                    .enter_scope(name.to_string());
                Ok(())
            }

            ContextBackend::Burn { context, .. } => {
                context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                    .enter_scope(name.to_string());
                Ok(())
            }
        }
    }

    /// Exit the current scope  
    pub fn exit_scope(&mut self) -> PyResult<()> {
        match &self.backend_context {
            ContextBackend::Native { context, .. } => {
                context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                    .exit_scope();
                Ok(())
            }

            ContextBackend::Burn { context, .. } => {
                context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                    .exit_scope();
                Ok(())
            }
        }
    }

    /// Get the current execution trace
    pub fn trace(&self) -> PyResult<PyExecutionTrace> {
        match &self.backend_context {
            ContextBackend::Native { context, .. } => {
                let ctx = context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

                let trace_lock = ctx.trace();
                drop(ctx); // Drop early to avoid holding the lock

                let trace = trace_lock
                    .read()
                    .map_err(|_| PyRuntimeError::new_err("Failed to read trace"))?;

                Ok(PyExecutionTrace::from_native_trace(&trace))
            }

            ContextBackend::Burn { context, .. } => {
                let ctx = context
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

                let trace_lock = ctx.trace();
                drop(ctx); // Drop early to avoid holding the lock

                let trace = trace_lock
                    .read()
                    .map_err(|_| PyRuntimeError::new_err("Failed to read trace"))?;

                Ok(PyExecutionTrace::from_burn_trace(&trace))
            }
        }
    }

    /// Clear the trace (for reusing context)
    pub fn clear_trace(&mut self) -> PyResult<()> {
        match &self.backend_context {
            ContextBackend::Native { context, .. } => context
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                .clear_trace()
                .map_err(context_error_to_pyerr),

            ContextBackend::Burn { context, .. } => context
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                .clear_trace()
                .map_err(context_error_to_pyerr),
        }
    }

    /// Get the backend associated with this context
    ///
    /// Note: Returns PyNativeBackend for backwards compatibility, even if using burn backend.
    /// In the future, this could return a union type or be replaced with backend-specific methods.
    #[getter]
    pub fn backend(&self, py: Python<'_>) -> PyResult<PyObject> {
        match &self.backend_context {
            ContextBackend::Native { backend, .. } => {
                let native_backend = PyNativeBackend {
                    inner: Arc::clone(backend),
                };
                Ok(native_backend.into_pyobject(py)?.into())
            }

            ContextBackend::Burn { backend, .. } => {
                let burn_backend = PyBurnBackend {
                    inner: Arc::clone(backend),
                };
                Ok(burn_backend.into_pyobject(py)?.into())
            }
        }
    }
}

/// Context manager for hierarchical scopes
#[pyfunction]
pub fn scope<'py>(py: Python<'py>, ctx: &mut PyContext, name: &str) -> PyResult<Bound<'py, ScopeManager>> {
    ctx.enter_scope(name)?;
    let scope = ScopeManager {
        // Store a reference to the context's backend_context for unified access
        backend_context: match &ctx.backend_context {
            ContextBackend::Native { context, .. } => ScopeBackendContext::Native(Arc::clone(context)),

            ContextBackend::Burn { context, .. } => ScopeBackendContext::Burn(Arc::clone(context)),
        },
    };
    Bound::new(py, scope)
}

/// Backend context for scope manager
enum ScopeBackendContext {
    Native(Arc<Mutex<RustContext<NativeBackend<f64>>>>),

    Burn(Arc<Mutex<RustContext<BurnBackend<Autodiff<NdArray<f64>>>>>>),
}

/// Scope manager for hierarchical addressing
#[pyclass(name = "_ScopeManager")]
pub struct ScopeManager {
    backend_context: ScopeBackendContext,
}

#[pymethods]
impl ScopeManager {
    #[allow(clippy::missing_const_for_fn)]
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        match &self.backend_context {
            ScopeBackendContext::Native(ctx) => {
                ctx.lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                    .exit_scope();
            }

            ScopeBackendContext::Burn(ctx) => {
                ctx.lock()
                    .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
                    .exit_scope();
            }
        }
        Ok(false) // Don't suppress exceptions
    }
}
