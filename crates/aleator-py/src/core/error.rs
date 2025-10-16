//! Error conversion utilities for Python bindings

use aleator::ContextError;
use aleator::metropolis_hastings::InferenceError;
use aleator::nuts::NutsError;
use pyo3::PyErr;
use pyo3::exceptions::{PyFloatingPointError, PyKeyError, PyRuntimeError, PyValueError};

/// Convert Aleator errors to Python exceptions
#[allow(clippy::needless_pass_by_value)]
pub fn context_error_to_pyerr(err: ContextError) -> PyErr {
    let err_str = err.to_string();
    match err {
        ContextError::AddressNotFound(_) | ContextError::AddressMissing(_) => PyKeyError::new_err(err_str),
        ContextError::Distribution(_) | ContextError::InvalidAddress(_) | ContextError::AddressReuse(_) => {
            PyValueError::new_err(err_str)
        }
        ContextError::InvalidState(_) | ContextError::TraceUpdateFailed(_) | ContextError::Custom(_) => {
            PyRuntimeError::new_err(err_str)
        }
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
        InferenceError::Linalg(e) => PyRuntimeError::new_err(format!("Linear algebra error: {e}")),
    }
}

/// Convert NUTS errors to Python exceptions
pub fn nuts_error_to_pyerr(err: NutsError) -> PyErr {
    match err {
        NutsError::AutodiffError(msg) => PyRuntimeError::new_err(format!("Autodiff error: {msg}")),
        NutsError::InferenceError(msg) => PyRuntimeError::new_err(format!("Inference error: {msg}")),
        NutsError::Divergent {
            initial_energy,
            final_energy,
            delta,
        } => PyRuntimeError::new_err(format!(
            "Divergent transition: initial energy {initial_energy:.6}, final energy {final_energy:.6}, delta {delta:.6}"
        )),
        NutsError::MaxTreeDepthExceeded { max_depth } => {
            PyRuntimeError::new_err(format!("Maximum tree depth {max_depth} exceeded"))
        }
        NutsError::NumericalInstability { message } => {
            PyFloatingPointError::new_err(format!("Numerical instability: {message}"))
        }
        NutsError::DimensionMismatch { expected, got } => {
            PyValueError::new_err(format!("Dimension mismatch: expected {expected}, got {got}"))
        }
        NutsError::SingularMassMatrix => PyRuntimeError::new_err("Singular mass matrix (not invertible)"),
        NutsError::InvalidStepSize { step_size } => PyValueError::new_err(format!("Invalid step size: {step_size}")),
        NutsError::InitializationError { message } => {
            PyRuntimeError::new_err(format!("Initialization failed: {message}"))
        }
        NutsError::AdaptationError { message } => PyRuntimeError::new_err(format!("Adaptation failed: {message}")),
        NutsError::InvalidConfiguration { message } => {
            PyValueError::new_err(format!("Invalid configuration: {message}"))
        }
        NutsError::ModelEvaluationError { message } => {
            PyRuntimeError::new_err(format!("Model evaluation failed: {message}"))
        }
        NutsError::TreeBuildingError { message } => PyRuntimeError::new_err(format!("Tree building failed: {message}")),
        NutsError::DivergenceRecoveryFailed => {
            PyRuntimeError::new_err("Divergence recovery failed after attempting smaller step sizes")
        }
        NutsError::NoValidInitialPosition => {
            PyRuntimeError::new_err("No valid initial position found during initialization")
        }
    }
}
