//! Distribution factory functions for the public API
//!
//! # Design Rationale
//!
//! We expose only factory functions, not distribution classes, because:
//! 1. Users only need to create distributions for models
//! 2. The internal representation can change without breaking the API
//! 3. Factory functions provide a cleaner, more Pythonic interface

use pyo3::prelude::*;
use pyo3::types::PyAny;

use crate::core::distributions as dist_impl;
use crate::core::lazy_distributions as lazy_dist;
use crate::core::symbolic::PySymbolicValue;

/// Create a Normal distribution
///
/// Returns either a concrete distribution (for MCMC/SMC) or a lazy distribution
/// (for NUTS) depending on parameter types.
#[pyfunction]
#[pyo3(signature = (mean, std), text_signature = "(mean: float, std: float) -> Normal")]
pub fn normal(py: Python<'_>, mean: &Bound<'_, PyAny>, std: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    // Check if either parameter is a SymbolicValue (NUTS mode)
    let mean_is_symbolic = mean.extract::<PySymbolicValue>().is_ok();
    let std_is_symbolic = std.extract::<PySymbolicValue>().is_ok();

    if mean_is_symbolic || std_is_symbolic {
        // NUTS recording mode - return lazy distribution
        let lazy_dist = lazy_dist::PyLazyNormal::new(mean, std)?;
        Ok(Py::new(py, lazy_dist)?.into())
    } else {
        // MCMC/SMC mode - return concrete distribution
        let mean_val = mean.extract::<f64>()?;
        let std_val = std.extract::<f64>()?;
        let concrete_dist = dist_impl::PyNormal::new_instance(mean_val, std_val)?;
        Ok(Py::new(py, concrete_dist)?.into())
    }
}

/// Create a Beta distribution
#[pyfunction]
#[pyo3(signature = (alpha, beta), text_signature = "(alpha: float, beta: float) -> Beta")]
pub fn beta(py: Python<'_>, alpha: f64, beta: f64) -> PyResult<Py<dist_impl::PyBeta>> {
    Py::new(py, dist_impl::PyBeta::new_instance(alpha, beta)?)
}

/// Create a Uniform distribution
#[pyfunction]
#[pyo3(signature = (low, high), text_signature = "(low: float, high: float) -> Uniform")]
pub fn uniform(py: Python<'_>, low: f64, high: f64) -> PyResult<Py<dist_impl::PyUniform>> {
    Py::new(py, dist_impl::PyUniform::new_instance(low, high)?)
}

/// Create a Gamma distribution
#[pyfunction]
#[pyo3(signature = (shape, rate), text_signature = "(shape: float, rate: float) -> Gamma")]
pub fn gamma(py: Python<'_>, shape: f64, rate: f64) -> PyResult<Py<dist_impl::PyGamma>> {
    Py::new(py, dist_impl::PyGamma::new_instance(shape, rate)?)
}

/// Create a Bernoulli distribution
#[pyfunction]
#[pyo3(signature = (p,), text_signature = "(p: float) -> Bernoulli")]
pub fn bernoulli(py: Python<'_>, p: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    // Check if parameter is a SymbolicValue (NUTS mode)
    let p_is_symbolic = p.extract::<PySymbolicValue>().is_ok();

    if p_is_symbolic {
        // NUTS recording mode - return lazy distribution
        let lazy_dist = lazy_dist::PyLazyBernoulli::new(p)?;
        Ok(Py::new(py, lazy_dist)?.into())
    } else {
        // MCMC/SMC mode - return concrete distribution
        let p_val = p.extract::<f64>()?;
        let concrete_dist = dist_impl::PyBernoulli::new_instance(p_val)?;
        Ok(Py::new(py, concrete_dist)?.into())
    }
}

/// Create a Categorical distribution
#[pyfunction]
#[pyo3(signature = (probs,), text_signature = "(probs: list[float]) -> Categorical")]
pub fn categorical(py: Python<'_>, probs: Vec<f64>) -> PyResult<Py<dist_impl::PyCategorical>> {
    Py::new(py, dist_impl::PyCategorical::new_instance(probs)?)
}
