//! Lazy distributions that can accept symbolic parameters during NUTS recording
//!
//! These distributions store `ValueSpec` instead of concrete f64 values,
//! allowing them to be constructed with `SymbolicValue` objects during recording.

use crate::core::symbolic::PySymbolicValue;
use crate::internal::lazy_program::{DistSpec, ValueSpec};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Lazy Normal distribution that can accept symbolic parameters
#[pyclass(name = "LazyNormal")]
#[derive(Clone)]
pub struct PyLazyNormal {
    pub mu_spec: ValueSpec,
    pub sigma_spec: ValueSpec,
}

impl PyLazyNormal {
    pub fn new(mu: &Bound<'_, PyAny>, sigma: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mu_spec = extract_value_spec(mu)?;
        let sigma_spec = extract_value_spec(sigma)?;

        Ok(Self { mu_spec, sigma_spec })
    }

    pub fn to_dist_spec(&self) -> DistSpec {
        DistSpec::Normal {
            mu: self.mu_spec.clone(),
            sigma: self.sigma_spec.clone(),
        }
    }
}

/// Lazy Bernoulli distribution that can accept symbolic parameters  
#[pyclass(name = "LazyBernoulli")]
#[derive(Clone)]
pub struct PyLazyBernoulli {
    pub p_spec: ValueSpec,
}

impl PyLazyBernoulli {
    pub fn new(p: &Bound<'_, PyAny>) -> PyResult<Self> {
        let p_spec = extract_value_spec(p)?;
        Ok(Self { p_spec })
    }

    pub fn to_dist_spec(&self) -> DistSpec {
        DistSpec::Bernoulli { p: self.p_spec.clone() }
    }
}

/// Lazy Beta distribution that can accept symbolic parameters
#[pyclass(name = "LazyBeta")]
#[derive(Clone)]
pub struct PyLazyBeta {
    pub alpha_spec: ValueSpec,
    pub beta_spec: ValueSpec,
}

impl PyLazyBeta {
    pub fn new(alpha: &Bound<'_, PyAny>, beta: &Bound<'_, PyAny>) -> PyResult<Self> {
        let alpha_spec = extract_value_spec(alpha)?;
        let beta_spec = extract_value_spec(beta)?;

        Ok(Self { alpha_spec, beta_spec })
    }

    pub fn to_dist_spec(&self) -> DistSpec {
        DistSpec::Beta {
            alpha: self.alpha_spec.clone(),
            beta: self.beta_spec.clone(),
        }
    }
}

/// Lazy Uniform distribution that can accept symbolic parameters
#[pyclass(name = "LazyUniform")]
#[derive(Clone)]
pub struct PyLazyUniform {
    pub low_spec: ValueSpec,
    pub high_spec: ValueSpec,
}

impl PyLazyUniform {
    pub fn new(low: &Bound<'_, PyAny>, high: &Bound<'_, PyAny>) -> PyResult<Self> {
        let low_spec = extract_value_spec(low)?;
        let high_spec = extract_value_spec(high)?;

        Ok(Self { low_spec, high_spec })
    }

    pub fn to_dist_spec(&self) -> DistSpec {
        DistSpec::Uniform {
            low: self.low_spec.clone(),
            high: self.high_spec.clone(),
        }
    }
}

/// Lazy Gamma distribution that can accept symbolic parameters
#[pyclass(name = "LazyGamma")]
#[derive(Clone)]
pub struct PyLazyGamma {
    pub shape_spec: ValueSpec,
    pub rate_spec: ValueSpec,
}

impl PyLazyGamma {
    pub fn new(shape: &Bound<'_, PyAny>, rate: &Bound<'_, PyAny>) -> PyResult<Self> {
        let shape_spec = extract_value_spec(shape)?;
        let rate_spec = extract_value_spec(rate)?;

        Ok(Self { shape_spec, rate_spec })
    }

    pub fn to_dist_spec(&self) -> DistSpec {
        DistSpec::Gamma {
            shape: self.shape_spec.clone(),
            rate: self.rate_spec.clone(),
        }
    }
}

/// Lazy Categorical distribution that can accept symbolic parameters
#[pyclass(name = "LazyCategorical")]
#[derive(Clone)]
pub struct PyLazyCategorical {
    pub probs_specs: Vec<ValueSpec>,
}

impl PyLazyCategorical {
    pub fn new(probs: &Bound<'_, PyAny>) -> PyResult<Self> {
        // Handle Vec<f64> case
        if let Ok(float_list) = probs.extract::<Vec<f64>>() {
            let probs_specs = float_list
                .into_iter()
                .map(|p| ValueSpec::Constant { value: p })
                .collect();
            return Ok(Self { probs_specs });
        }

        // For now, just handle simple f64 case
        // TODO: Handle mixed SymbolicValue cases when needed
        Err(PyValueError::new_err(
            "Categorical distribution with symbolic probabilities not yet supported",
        ))
    }

    pub fn to_dist_spec(&self) -> DistSpec {
        DistSpec::Categorical {
            probs: self.probs_specs.clone(),
        }
    }
}

/// Extract `ValueSpec` from either f64 or `SymbolicValue`
fn extract_value_spec(obj: &Bound<'_, PyAny>) -> PyResult<ValueSpec> {
    // Try SymbolicValue first
    if let Ok(sym) = obj.extract::<PySymbolicValue>() {
        Ok(sym.to_value_spec())
    } else if let Ok(val) = obj.extract::<f64>() {
        Ok(ValueSpec::Constant { value: val })
    } else {
        Err(PyValueError::new_err("Expected numeric value (f64) or SymbolicValue"))
    }
}
