//! Callback function creation for SMC sampling
//!
//! This module provides the same elegant solution as MCMC: instead of passing context objects
//! to Python, we pass functions that close over the context.

#![allow(unsafe_code)] // Allow unsafe operations for callbacks (see docs/ARCHITECTURE_DECISIONS.md)

use crate::core::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use aleator::smc::SMCContext as RustContext;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// Wrapper for sample function that can be called from Python
#[pyclass(unsendable)]
pub struct PySMCSampleFunction {
    ctx: *mut RustContext,
}

#[pymethods]
impl PySMCSampleFunction {
    fn __call__(&self, name: &str, dist: &Bound<'_, PyAny>) -> PyResult<f64> {
        // SAFETY: We know ctx is valid for the callback duration
        let ctx = unsafe { &mut *self.ctx };
        sample_from_distribution(ctx, name, dist)
    }
}

/// Wrapper for observe function that can be called from Python
#[pyclass(unsendable)]
pub struct PySMCObserveFunction {
    ctx: *mut RustContext,
}

#[pymethods]
impl PySMCObserveFunction {
    fn __call__(&self, name: &str, dist: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        // SAFETY: We know ctx is valid for the callback duration
        let ctx = unsafe { &mut *self.ctx };
        observe_distribution(ctx, name, dist, value)
    }
}

/// Create a sample function that closes over the context
pub fn create_sample_function(py: Python<'_>, ctx: *mut RustContext) -> PyResult<Py<PySMCSampleFunction>> {
    Py::new(py, PySMCSampleFunction { ctx })
}

/// Create an observe function that closes over the context
pub fn create_observe_function(py: Python<'_>, ctx: *mut RustContext) -> PyResult<Py<PySMCObserveFunction>> {
    Py::new(py, PySMCObserveFunction { ctx })
}

/// Helper to sample from a distribution using the context
fn sample_from_distribution(ctx: &mut RustContext, name: &str, dist: &Bound<'_, PyAny>) -> PyResult<f64> {
    use aleator::Context;

    // Extract the native distribution
    let native_dist = extract_native_distribution(dist)?;

    // Sample using the context
    let result = match native_dist {
        NativeDistribution::Normal(d) => ctx.sample(name.to_string(), &d),
        NativeDistribution::Beta(d) => ctx.sample(name.to_string(), &d),
        NativeDistribution::Uniform(d) => ctx.sample(name.to_string(), &d),
        NativeDistribution::Gamma(d) => ctx.sample(name.to_string(), &d),
        NativeDistribution::Bernoulli(d) => ctx.sample(name.to_string(), &d),
        NativeDistribution::Categorical(d) => ctx.sample(name.to_string(), &d),
    };

    result.map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Sampling failed: {e}")))
}

/// Helper to observe a value using the context
fn observe_distribution(ctx: &mut RustContext, name: &str, dist: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
    use aleator::Context;

    // Extract the native distribution
    let native_dist = extract_native_distribution(dist)?;

    // Observe using the context
    let result = match native_dist {
        NativeDistribution::Normal(d) => ctx.observe(name.to_string(), &d, value),
        NativeDistribution::Beta(d) => ctx.observe(name.to_string(), &d, value),
        NativeDistribution::Uniform(d) => ctx.observe(name.to_string(), &d, value),
        NativeDistribution::Gamma(d) => ctx.observe(name.to_string(), &d, value),
        NativeDistribution::Bernoulli(d) => ctx.observe(name.to_string(), &d, value),
        NativeDistribution::Categorical(d) => ctx.observe(name.to_string(), &d, value),
    };

    result.map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Observation failed: {e}")))
}

/// Enum to hold different distribution types
enum NativeDistribution {
    Normal(aleator::Normal),
    Beta(aleator::Beta),
    Uniform(aleator::Uniform),
    Gamma(aleator::Gamma),
    Bernoulli(aleator::Bernoulli),
    Categorical(aleator::Categorical),
}

/// Extract native distribution from Python object
fn extract_native_distribution(distribution: &Bound<'_, PyAny>) -> PyResult<NativeDistribution> {
    // Try to extract each distribution type
    if let Ok(dist) = distribution.extract::<PyRef<'_, PyNormal>>() {
        return Ok(NativeDistribution::Normal(*dist.native_dist()));
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyUniform>>() {
        return Ok(NativeDistribution::Uniform(*dist.native_dist()));
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyBeta>>() {
        return Ok(NativeDistribution::Beta(*dist.native_dist()));
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyGamma>>() {
        return Ok(NativeDistribution::Gamma(*dist.native_dist()));
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyBernoulli>>() {
        return Ok(NativeDistribution::Bernoulli(*dist.native_dist()));
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyCategorical>>() {
        return Ok(NativeDistribution::Categorical(dist.native_dist().clone()));
    }

    // If none match, provide helpful error message
    let type_name = distribution
        .get_type()
        .qualname()
        .map_or_else(|_| "<unknown>".to_string(), |q| q.to_string());
    Err(PyTypeError::new_err(format!(
        "Expected a distribution object (Normal, Beta, Uniform, Gamma, Bernoulli, or Categorical), got {type_name}"
    )))
}
