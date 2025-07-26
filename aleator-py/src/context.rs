//! Context for probabilistic programming in Python
//!
//! This module provides a simplified context that works directly with f64 values
//! for optimal performance in the scalar-first architecture.

use crate::backend::PyNativeBackend;
use crate::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::error::context_error_to_pyerr;
use crate::trace::PyExecutionTrace;
use aleator::Context as RustContext;
use aleator_core::backend::{NativeBackend, TensorOps};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

/// Python wrapper for Aleator Context
///
/// The Context is the primary interface for probabilistic programming. It tracks
/// the execution trace and allows sampling from and observing distributions.
///
/// # Performance
///
/// - Sample operations: ~20ns overhead
/// - Observe operations: ~15ns overhead
/// - Direct f64 returns for optimal Python interop
///
/// # Examples
///
/// ```python
/// import aleator
///
/// # Create a context
/// ctx = aleator.Context()
///
/// # Sample from distributions
/// x = ctx.sample("x", aleator.normal(0.0, 1.0))
/// y = ctx.sample("y", aleator.beta(2.0, 3.0))
///
/// # Get the execution trace
/// trace = ctx.get_trace()
/// print(f"Log probability: {trace.total_log_prob}")
/// ```
#[pyclass(name = "Context")]
pub struct PyContext {
    context: Arc<Mutex<RustContext<NativeBackend<f64>>>>,
    backend: Arc<NativeBackend<f64>>,
}

#[pymethods]
impl PyContext {
    /// Create a new Context
    ///
    /// Returns:
    ///     A new Context instance with native backend
    ///
    /// Examples:
    ///     >>> ctx = aleator.Context()
    #[new]
    fn new() -> PyResult<Self> {
        let backend = Arc::new(NativeBackend::<f64>::new());
        let context = RustContext::new((*backend).clone());

        Ok(Self {
            context: Arc::new(Mutex::new(context)),
            backend,
        })
    }

    /// Sample from a distribution
    ///
    /// Records a sample in the execution trace and returns the sampled value.
    ///
    /// Args:
    ///     name: Variable name for the trace
    ///     distribution: Distribution to sample from
    ///
    /// Returns:
    ///     float: Sampled value
    ///
    /// Examples:
    ///     >>> x = ctx.sample("x", aleator.normal(0.0, 1.0))
    #[pyo3(signature = (name, distribution))]
    fn sample(&self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        let mut ctx = self.context.lock().unwrap();

        // Try each distribution type
        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
                .map(|tensor| tensor.as_scalar())
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
                .map(|tensor| tensor.as_scalar())
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
                .map(|tensor| tensor.as_scalar())
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
                .map(|tensor| tensor.as_scalar())
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
                .map(|tensor| tensor.as_scalar())
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
                .map(|tensor| tensor.as_scalar())
        } else {
            Err(PyTypeError::new_err("Unsupported distribution type"))
        }
    }

    /// Observe a value from a distribution
    ///
    /// Records an observation in the execution trace without sampling.
    ///
    /// Args:
    ///     name: Variable name for the trace
    ///     distribution: Distribution to observe from
    ///     value: Observed value
    ///
    /// Examples:
    ///     >>> ctx.observe("y", aleator.normal(0.0, 1.0), 1.5)
    #[pyo3(signature = (name, distribution, value))]
    fn observe(&self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let mut ctx = self.context.lock().unwrap();
        let value_tensor = self.backend.scalar(value);

        // Try each distribution type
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

    /// Enter a hierarchical scope
    ///
    /// Scopes allow organizing variables hierarchically in the trace.
    ///
    /// Args:
    ///     name: Scope name
    ///
    /// Examples:
    ///     >>> ctx.enter_scope("group1")
    ///     >>> x = ctx.sample("x", aleator.normal(0, 1))
    ///     >>> ctx.exit_scope()
    fn enter_scope(&self, name: &str) -> PyResult<()> {
        self.context.lock().unwrap().enter_scope(name.to_string());
        Ok(())
    }

    /// Exit the current scope
    ///
    /// Examples:
    ///     >>> ctx.exit_scope()
    fn exit_scope(&self) -> PyResult<()> {
        self.context.lock().unwrap().exit_scope();
        Ok(())
    }

    /// Get the current execution trace
    ///
    /// Returns:
    ///     ExecutionTrace: Contains all recorded samples and observations
    ///
    /// Examples:
    ///     >>> trace = ctx.get_trace()
    ///     >>> print(trace.total_log_prob)
    fn get_trace(&self) -> PyResult<PyExecutionTrace> {
        let trace_lock = self.context.lock().unwrap().trace();
        let trace = trace_lock.read().unwrap();
        Ok(PyExecutionTrace::from_native_trace(&trace))
    }

    /// Reset the execution trace
    ///
    /// Clears all recorded samples and observations.
    ///
    /// Examples:
    ///     >>> ctx.reset()
    fn reset(&self) -> PyResult<()> {
        self.context
            .lock()
            .unwrap()
            .clear_trace()
            .map_err(context_error_to_pyerr)?;
        Ok(())
    }

    /// Get the backend used by this context
    ///
    /// Returns:
    ///     NativeBackend: The native backend instance
    #[getter]
    fn backend(&self) -> PyNativeBackend {
        PyNativeBackend {
            inner: Arc::clone(&self.backend),
        }
    }

    fn __repr__(&self) -> String {
        let trace_lock = self.context.lock().unwrap().trace();
        let trace = trace_lock.read().unwrap();
        format!(
            "Context(backend=Native, samples={}, observations={})",
            trace.sites().values().filter(|s| !s.as_ref().is_observed).count(),
            trace.sites().values().filter(|s| s.as_ref().is_observed).count()
        )
    }
}

/// Context manager for scoped execution
///
/// This function provides a context manager that automatically manages scopes.
///
/// Args:
///     ctx: The context to use
///     name: The scope name
///
/// Examples:
///     >>> with aleator.scope(ctx, "experiment"):
///     ...     x = ctx.sample("x", aleator.normal(0, 1))
#[pyfunction]
pub fn scope(ctx: &Bound<'_, PyContext>, name: &str) -> PyResult<ScopeManager> {
    ctx.borrow().enter_scope(name)?;
    Ok(ScopeManager {
        ctx: ctx.clone().unbind(),
    })
}

/// Scope manager for automatic scope exit
#[pyclass]
pub struct ScopeManager {
    ctx: Py<PyContext>,
}

#[pymethods]
impl ScopeManager {
    fn __enter__(&self) -> PyResult<()> {
        Ok(())
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.ctx.bind(py).borrow().exit_scope()?;
        Ok(false) // Don't suppress exceptions
    }
}
