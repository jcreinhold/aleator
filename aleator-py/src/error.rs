//! Error conversion utilities for Python bindings

use aleator::context::ContextError;
use aleator::inference::InferenceError;
use pyo3::PyErr;
use pyo3::exceptions::{PyFloatingPointError, PyKeyError, PyRuntimeError, PyValueError};

/// Convert Aleator errors to Python exceptions
pub(crate) fn context_error_to_pyerr(err: ContextError) -> PyErr {
    match err {
        ContextError::AddressNotFound(_) => PyKeyError::new_err(format!("{}", err)),
        ContextError::InvalidLogProb(_) => PyFloatingPointError::new_err(format!("{}", err)),
        ContextError::DuplicateAddress(_) => PyValueError::new_err(format!("{}", err)),
        ContextError::InvalidState(_) => PyRuntimeError::new_err(format!("{}", err)),
        ContextError::NumericalInstability(_) => PyFloatingPointError::new_err(format!("{}", err)),
        ContextError::Distribution(_) => PyValueError::new_err(format!("{}", err)),
        ContextError::Rng(_) => PyRuntimeError::new_err(format!("{}", err)),
    }
}

pub(crate) fn inference_error_to_pyerr(err: InferenceError) -> PyErr {
    match err {
        InferenceError::Context(e) => context_error_to_pyerr(e),
        InferenceError::InvalidStepSize(s) => PyValueError::new_err(format!("Invalid step size: {}", s)),
        InferenceError::NumericalInstability(msg) => {
            PyFloatingPointError::new_err(format!("Numerical instability: {}", msg))
        }
        InferenceError::Configuration(msg) => PyValueError::new_err(format!("Configuration error: {}", msg)),
        InferenceError::Algorithm(msg) => PyRuntimeError::new_err(format!("Algorithm error: {}", msg)),
        InferenceError::Diagnostics(msg) => PyRuntimeError::new_err(format!("Diagnostics error: {}", msg)),
        InferenceError::InvalidChains(n) => PyValueError::new_err(format!("Invalid number of chains: {}", n)),
        InferenceError::InvalidSampleCount => PyValueError::new_err("Invalid sample count"),
        InferenceError::InvalidThin(n) => PyValueError::new_err(format!("Invalid thinning interval: {}", n)),
    }
}
