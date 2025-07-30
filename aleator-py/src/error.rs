//! Error conversion utilities for Python bindings

use aleator::context::ContextError;
use aleator::inference::InferenceError;
use pyo3::PyErr;
use pyo3::exceptions::{PyFloatingPointError, PyKeyError, PyRuntimeError, PyValueError};

/// Convert Aleator errors to Python exceptions
#[allow(clippy::needless_pass_by_value)]
pub fn context_error_to_pyerr(err: ContextError) -> PyErr {
    let err_str = err.to_string();
    match err {
        ContextError::AddressNotFound(_) => PyKeyError::new_err(err_str),
        ContextError::InvalidLogProb(_) | ContextError::NumericalInstability(_) => {
            PyFloatingPointError::new_err(err_str)
        }
        ContextError::DuplicateAddress(_) | ContextError::Distribution(_) => PyValueError::new_err(err_str),
        ContextError::InvalidState(_)
        | ContextError::Rng(_)
        | ContextError::ConcurrencyError
        | ContextError::TraceUpdateFailed
        | ContextError::TraceRollbackFailed => PyRuntimeError::new_err(err_str),
    }
}

pub fn inference_error_to_pyerr(err: InferenceError) -> PyErr {
    match err {
        InferenceError::Context(e) => context_error_to_pyerr(e),
        InferenceError::InvalidStepSize(s) => PyValueError::new_err(format!("Invalid step size: {s}")),
        InferenceError::NumericalInstability(msg) => {
            PyFloatingPointError::new_err(format!("Numerical instability: {msg}"))
        }
        InferenceError::Configuration(msg) => PyValueError::new_err(format!("Configuration error: {msg}")),
        InferenceError::Algorithm(msg) => PyRuntimeError::new_err(format!("Algorithm error: {msg}")),
        InferenceError::Diagnostics(msg) => PyRuntimeError::new_err(format!("Diagnostics error: {msg}")),
        InferenceError::InvalidChains(n) => PyValueError::new_err(format!("Invalid number of chains: {n}")),
        InferenceError::InvalidSampleCount => PyValueError::new_err("Invalid sample count"),
        InferenceError::InvalidThin(n) => PyValueError::new_err(format!("Invalid thinning interval: {n}")),
        InferenceError::ThreadError => PyRuntimeError::new_err("Thread execution failed"),
        InferenceError::InvalidValue(e) => PyValueError::new_err(e.to_string()),
        InferenceError::ChainMismatch(e) => PyValueError::new_err(e.to_string()),
        InferenceError::ParameterNotFound(e) => PyKeyError::new_err(e.to_string()),
        InferenceError::InvalidChainSample(e) => PyValueError::new_err(e.to_string()),
        InferenceError::ProgramExecution(e) => PyRuntimeError::new_err(e.to_string()),
    }
}
