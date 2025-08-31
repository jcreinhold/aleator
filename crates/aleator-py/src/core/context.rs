//! Context for probabilistic programming in Python
//!
//! This module provides a simplified context that works directly with f64 values
//! for optimal performance in the scalar-first architecture.

use crate::core::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::core::error::context_error_to_pyerr;
// use crate::core::trace::PyExecutionTrace;  // Temporarily disabled - ExecutionTrace is now private
use aleator::metropolis_hastings::MCMCContext as RustContext;
// use aleator::metropolis_hastings::engine::trace::ExecutionTrace;  // Now private in deep modules refactoring
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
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
/// # MCMC-Optimized Trace Design
///
/// This context uses an MCMC-optimized trace that stores only parameters (sampled values),
/// not observations. This design choice provides significant performance benefits:
///
/// - **Memory efficiency**: Avoids storing thousands of observations that never change during MCMC
/// - **Cache locality**: Parameters are stored densely, improving CPU cache performance
/// - **Zero allocation**: MCMC iterations require no memory allocation for observations
///
/// Observations contribute to the total log probability but don't appear as sites in the trace.
/// This is intentional and optimal for MCMC workloads where only parameters change between iterations.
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
#[pyclass(name = "Context", module = "aleator")]
pub struct PyContext {
    context: Arc<Mutex<RustContext>>,
}

#[pymethods]
impl PyContext {
    /// Create a new Context
    ///
    /// Returns:
    ///     A new Context instance with native backend
    ///
    /// Examples:
    ///     >>> ctx = `aleator.Context()`
    #[new]
    fn new() -> PyResult<Self> {
        let context = RustContext::new();

        Ok(Self {
            context: Arc::new(Mutex::new(context)),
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
        let mut ctx = self
            .context
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Context lock poisoned"))?;

        // Try each distribution type
        if let Ok(dist) = distribution.extract::<PyRef<'_, PyNormal>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<'_, PyBeta>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<'_, PyUniform>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<'_, PyGamma>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<'_, PyBernoulli>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<'_, PyCategorical>>() {
            ctx.sample(name.to_string(), dist.native_dist())
                .map_err(context_error_to_pyerr)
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
        let mut ctx = self
            .context
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Context lock poisoned"))?;

        // Try each distribution type
        if let Ok(dist) = distribution.extract::<PyRef<'_, PyNormal>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<'_, PyBeta>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<'_, PyUniform>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<'_, PyGamma>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<'_, PyBernoulli>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value)
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<'_, PyCategorical>>() {
            ctx.observe(name.to_string(), dist.native_dist(), value)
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
    ///     >>> `ctx.enter_scope("group1`")
    ///     >>> x = ctx.sample("x", aleator.normal(0, 1))
    ///     >>> `ctx.exit_scope()`
    fn enter_scope(&self, name: &str) -> PyResult<()> {
        self.context
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Context lock poisoned"))?
            .enter_scope(name.to_string());
        Ok(())
    }

    /// Exit the current scope
    ///
    /// Examples:
    ///     >>> `ctx.exit_scope()`
    fn exit_scope(&self) -> PyResult<()> {
        self.context
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Context lock poisoned"))?
            .exit_scope();
        Ok(())
    }

    // Temporarily disabled - ExecutionTrace is now private in deep modules refactoring
    // /// Get the current execution trace
    // ///
    // /// Returns:
    // ///     `ExecutionTrace`: Contains all recorded samples and observations
    // ///
    // /// Examples:
    // ///     >>> trace = `ctx.get_trace()`
    // ///     >>> `print(trace.total_log_prob)`
    // fn get_trace(&self) -> PyResult<PyExecutionTrace> {
    //     let trace = self
    //         .context
    //         .lock()
    //         .map_err(|_| PyRuntimeError::new_err("Context lock poisoned"))?
    //         .trace()
    //         .clone();
    //     Ok(PyExecutionTrace::from_native_trace(&trace))
    // }

    /// Reset the execution trace
    ///
    /// Clears all recorded samples and observations.
    ///
    /// Examples:
    ///     >>> `ctx.reset()`
    fn reset(&self) -> PyResult<()> {
        self.context
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Context lock poisoned"))?
            .clear_trace();
        Ok(())
    }

    fn __repr__(&self) -> String {
        // Simplified repr since ExecutionTrace is now private
        "Context()".to_string()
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
