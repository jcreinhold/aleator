//! NUTS-specific callback functions for unified interface.
//!
//! These callbacks record operations during model execution,
//! completely parallel to MCMC callbacks with zero coupling.

#![allow(unsafe_code)] // Allow unsafe operations for callbacks (see docs/ARCHITECTURE_DECISIONS.md)

use super::recording::NUTSRecordingContext;
use crate::core::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::core::lazy_distributions::{
    PyLazyBernoulli, PyLazyBeta, PyLazyCategorical, PyLazyGamma, PyLazyNormal, PyLazyUniform,
};
use crate::core::symbolic::PySymbolicValue;
use crate::internal::lazy_program::{DistSpec, ValueSpec};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// NUTS sample function that records operations and returns symbolic values
#[pyclass(unsendable)]
pub struct PyNUTSSampleFunction {
    recording_ctx: *mut NUTSRecordingContext,
}

#[pymethods]
impl PyNUTSSampleFunction {
    fn __call__(&self, name: &str, dist: &Bound<'_, PyAny>) -> PyResult<Py<PySymbolicValue>> {
        // SAFETY: Context valid during callback execution (same as MCMC)
        let ctx = unsafe { &mut *self.recording_ctx };

        // Extract distribution specification for NUTS
        let dist_spec = extract_distribution_spec(dist)?;

        // Record sampling operation
        let symbolic_param = ctx.record_sample(name, dist_spec);

        // Return Python symbolic value
        Py::new(dist.py(), PySymbolicValue::from_parameter(&symbolic_param))
    }
}

/// Create NUTS sample function (parallel to MCMC version)
pub fn create_nuts_sample_function(
    py: Python<'_>,
    ctx: *mut NUTSRecordingContext,
) -> PyResult<Py<PyNUTSSampleFunction>> {
    Py::new(py, PyNUTSSampleFunction { recording_ctx: ctx })
}

/// NUTS observe function that records observations
#[pyclass(unsendable)]
pub struct PyNUTSObserveFunction {
    recording_ctx: *mut NUTSRecordingContext,
}

#[pymethods]
impl PyNUTSObserveFunction {
    fn __call__(&self, name: &str, dist: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        // SAFETY: Context valid during callback execution
        let ctx = unsafe { &mut *self.recording_ctx };

        // Extract distribution specification
        let dist_spec = extract_distribution_spec(dist)?;

        // Record observation
        ctx.record_observe(name, dist_spec, value);

        Ok(())
    }
}

/// Create NUTS observe function (parallel to MCMC version)
pub fn create_nuts_observe_function(
    py: Python<'_>,
    ctx: *mut NUTSRecordingContext,
) -> PyResult<Py<PyNUTSObserveFunction>> {
    Py::new(py, PyNUTSObserveFunction { recording_ctx: ctx })
}

/// Extract distribution specification for NUTS (parallel to MCMC extraction)
fn extract_distribution_spec(distribution: &Bound<'_, PyAny>) -> PyResult<DistSpec> {
    // Try lazy distributions first (NUTS recording mode)
    if let Ok(dist) = distribution.extract::<PyRef<'_, PyLazyNormal>>() {
        return Ok(dist.to_dist_spec());
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyLazyBernoulli>>() {
        return Ok(dist.to_dist_spec());
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyLazyBeta>>() {
        return Ok(dist.to_dist_spec());
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyLazyUniform>>() {
        return Ok(dist.to_dist_spec());
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyLazyGamma>>() {
        return Ok(dist.to_dist_spec());
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyLazyCategorical>>() {
        return Ok(dist.to_dist_spec());
    }

    // Try concrete distributions (MCMC/SMC mode)
    if let Ok(dist) = distribution.extract::<PyRef<'_, PyNormal>>() {
        return Ok(DistSpec::Normal {
            mu: ValueSpec::Constant { value: dist.mean },
            sigma: ValueSpec::Constant { value: dist.std },
        });
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyBeta>>() {
        return Ok(DistSpec::Beta {
            alpha: ValueSpec::Constant { value: dist.alpha },
            beta: ValueSpec::Constant { value: dist.beta },
        });
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyUniform>>() {
        return Ok(DistSpec::Uniform {
            low: ValueSpec::Constant { value: dist.low },
            high: ValueSpec::Constant { value: dist.high },
        });
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyGamma>>() {
        return Ok(DistSpec::Gamma {
            shape: ValueSpec::Constant { value: dist.shape },
            rate: ValueSpec::Constant { value: dist.rate },
        });
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyBernoulli>>() {
        return Ok(DistSpec::Bernoulli {
            p: ValueSpec::Constant { value: dist.p },
        });
    }

    if let Ok(dist) = distribution.extract::<PyRef<'_, PyCategorical>>() {
        return Ok(DistSpec::Categorical {
            // Convert Vec<f64> to Vec<ValueSpec>
            probs: dist
                .probs_vec
                .iter()
                .map(|&p| ValueSpec::Constant { value: p })
                .collect(),
        });
    }

    // Error if no match
    let type_name = distribution
        .get_type()
        .qualname()
        .map_or_else(|_| "<unknown>".to_string(), |q| q.to_string());
    Err(PyTypeError::new_err(format!(
        "Expected a distribution object, got {type_name}"
    )))
}
