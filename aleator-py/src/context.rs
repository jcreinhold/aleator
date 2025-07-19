//! Python wrapper for execution context

use crate::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::error::context_error_to_pyerr;
use crate::trace::PyExecutionTrace;
use aleator::context::Context as RustContext;
use aleator_core::backend::{ComputationBackend, NativeBackend};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

/// Python wrapper for execution context
#[pyclass(name = "Context")]
pub struct PyContext {
    pub inner: Arc<Mutex<RustContext<NativeBackend>>>,
}

#[pymethods]
impl PyContext {
    #[new]
    #[pyo3(signature = (seed=None))]
    pub fn new(seed: Option<u64>) -> Self {
        let ctx = match seed {
            Some(s) => RustContext::with_seed(s),
            None => RustContext::new(),
        };
        Self {
            inner: Arc::new(Mutex::new(ctx)),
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
            drop(ctx);
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        drop(ctx);
        Ok(<NativeBackend as ComputationBackend>::to_f64(&result))
    }

    /// Observe a value from a distribution
    pub fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let mut ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;
        // Try each distribution type
        let result = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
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
                <NativeBackend as ComputationBackend>::to_f64(
                    &ctx.sample(&name, &dist.inner).map_err(context_error_to_pyerr)?,
                )
            } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
                <NativeBackend as ComputationBackend>::to_f64(
                    &ctx.sample(&name, &dist.inner).map_err(context_error_to_pyerr)?,
                )
            } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
                <NativeBackend as ComputationBackend>::to_f64(
                    &ctx.sample(&name, &dist.inner).map_err(context_error_to_pyerr)?,
                )
            } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
                <NativeBackend as ComputationBackend>::to_f64(
                    &ctx.sample(&name, &dist.inner).map_err(context_error_to_pyerr)?,
                )
            } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
                <NativeBackend as ComputationBackend>::to_f64(
                    &ctx.sample(&name, &dist.inner).map_err(context_error_to_pyerr)?,
                )
            } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
                <NativeBackend as ComputationBackend>::to_f64(
                    &ctx.sample(&name, &dist.inner).map_err(context_error_to_pyerr)?,
                )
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
            if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
                ctx.observe(&name, &dist.inner, value).map_err(context_error_to_pyerr)?;
            } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
                ctx.observe(&name, &dist.inner, value).map_err(context_error_to_pyerr)?;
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
            .enter_scope(name);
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
        Ok(PyExecutionTrace {
            inner: ctx.trace().map_err(context_error_to_pyerr)?,
        })
    }

    /// Get the total log probability
    pub fn log_prob(&self) -> PyResult<f64> {
        let ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;
        let log_prob = ctx.log_prob().map_err(context_error_to_pyerr)?;
        drop(ctx);
        Ok(<NativeBackend as ComputationBackend>::to_f64(&log_prob))
    }

    /// Clear the execution trace
    pub fn clear_trace(&mut self) -> PyResult<()> {
        let _ = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?
            .clear_trace();
        Ok(())
    }

    fn __repr__(&self) -> String {
        let _ = self; // PyO3 requires this signature
        "Context()".to_string()
    }
}

/// Python context manager for scopes
#[pyclass]
pub struct ScopeContext {
    context: PyObject,
    name: String,
}

#[pymethods]
impl ScopeContext {
    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        Python::with_gil(|py| {
            let ctx = slf.context.bind(py);
            ctx.call_method1("enter_scope", (&slf.name,))?;
            Ok(slf)
        })
    }

    fn __exit__(
        &self,
        _exc_type: Option<PyObject>,
        _exc_value: Option<PyObject>,
        _traceback: Option<PyObject>,
    ) -> PyResult<bool> {
        Python::with_gil(|py| {
            let ctx = self.context.bind(py);
            ctx.call_method0("exit_scope")?;
            Ok(false)
        })
    }
}

/// Create a scope context manager
#[pyfunction]
pub const fn scope(context: PyObject, name: String) -> PyResult<ScopeContext> {
    Ok(ScopeContext { context, name })
}
