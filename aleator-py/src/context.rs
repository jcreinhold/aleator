//! Python wrapper for execution context

use crate::backend::PyNativeBackend;
use crate::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::error::context_error_to_pyerr;
use crate::trace::PyExecutionTrace;
use aleator::context::Context as RustContext;
use aleator_core::backend::{NativeBackend, TensorOps};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

/// Python wrapper for execution context
#[pyclass(name = "Context")]
pub struct PyContext {
    pub inner: Arc<Mutex<RustContext<NativeBackend<f64>>>>,
    backend: Arc<NativeBackend<f64>>,
}

#[pymethods]
impl PyContext {
    #[new]
    #[pyo3(signature = (backend, seed=None))]
    pub fn new(backend: &PyNativeBackend, seed: Option<u64>) -> Self {
        let backend_ref = (*backend.inner).clone();

        // For now, create a standard context and ignore seed
        // TODO: Add seed support to aleator Context API
        let _ = seed; // silence unused warning
        let ctx = RustContext::new(backend_ref);

        Self {
            inner: Arc::new(Mutex::new(ctx)),
            backend: Arc::clone(&backend.inner),
        }
    }

    /// Sample from a distribution at a given address
    pub fn sample(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        let mut ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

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
            drop(ctx);
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        drop(ctx);
        Ok(result.as_scalar())
    }

    /// Observe a value from a distribution
    pub fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let mut ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

        // Convert f64 to tensor
        let value_tensor = self.backend.scalar(value);

        // Try each distribution type
        let result = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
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
            drop(ctx);
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        drop(ctx);
        result
    }

    /// Batch sample multiple values - more efficient than multiple sample calls
    pub fn sample_batch<'py>(
        &mut self,
        py: Python<'py>,
        names: Vec<String>,
        distribution: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mut ctx = self
            .inner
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

        let mut ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

        for (name, &value) in names.into_iter().zip(values_slice.iter()) {
            let value_tensor = self.backend.scalar(value);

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
                drop(ctx);
                return Err(PyTypeError::new_err("Unsupported distribution type"));
            }
        }

        drop(ctx);
        Ok(())
    }

    /// Enter a hierarchical scope
    pub fn enter_scope(&mut self, name: &str) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
            .enter_scope(name.to_string());
        Ok(())
    }

    /// Exit the current scope
    pub fn exit_scope(&mut self) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
            .exit_scope();
        Ok(())
    }

    /// Get the current execution trace
    pub fn trace(&self) -> PyResult<PyExecutionTrace> {
        let ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

        let trace_lock = ctx.trace();
        drop(ctx); // Drop early to avoid holding the lock

        let trace = trace_lock
            .read()
            .map_err(|_| PyRuntimeError::new_err("Failed to read trace"))?;

        Ok(PyExecutionTrace { inner: trace.clone() })
    }

    /// Clear the trace (for reusing context)
    pub fn clear_trace(&mut self) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
            .clear_trace()
            .map_err(context_error_to_pyerr)
    }

    /// Get the backend associated with this context
    #[getter]
    pub fn backend(&self) -> PyNativeBackend {
        PyNativeBackend {
            inner: Arc::clone(&self.backend),
        }
    }
}

/// Context manager for hierarchical scopes
#[pyfunction]
pub fn scope<'py>(py: Python<'py>, ctx: &mut PyContext, name: &str) -> PyResult<Bound<'py, ScopeManager>> {
    ctx.enter_scope(name)?;
    let scope = ScopeManager {
        ctx: Arc::clone(&ctx.inner),
    };
    Bound::new(py, scope)
}

/// Scope manager for hierarchical addressing
#[pyclass(name = "_ScopeManager")]
pub struct ScopeManager {
    ctx: Arc<Mutex<RustContext<NativeBackend<f64>>>>,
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
        self.ctx
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
            .exit_scope();
        Ok(false) // Don't suppress exceptions
    }
}
