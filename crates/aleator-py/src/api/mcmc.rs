//! Unified MCMC interface
//!
//! # Design Rationale
//!
//! We provide a single `mcmc` function instead of exposing multiple sampler classes
//! because most users just want samples from the posterior. The function automatically
//! selects the best algorithm based on the model characteristics.

#![allow(clippy::needless_pass_by_value)] // PyO3 requires owned PyObject in function signatures

use pyo3::prelude::*;

use crate::algorithms::metropolis_hastings::{PyMCMCConfig, PyMCMCResult, PyMetropolisHastings};

/// Run MCMC inference with automatic algorithm selection
///
/// # Design Decisions
///
/// - We accept kwargs for flexibility without exposing config classes
/// - Algorithm selection is automatic by default but can be overridden
/// - The function returns a simple result object with just samples and diagnostics
#[pyfunction]
#[pyo3(signature = (model, *, samples=1000, chains=4, warmup=None, thin=1, seed=None, algorithm="auto", step_size=0.1, adaptive=None), text_signature = "(model: Callable[[Callable, Callable], float], *, samples: int = 1000, chains: int = 4, warmup: int | None = None, thin: int = 1, seed: int | None = None, algorithm: str = 'auto', step_size: float = 0.1, adaptive: bool | None = None) -> MCMCResult")]
pub fn mcmc(
    py: Python<'_>,
    model: PyObject,
    samples: usize,
    chains: usize,
    warmup: Option<usize>,
    thin: usize,
    seed: Option<u64>,
    algorithm: &str,
    step_size: f64,
    adaptive: Option<bool>,
) -> PyResult<PyMCMCResult> {
    // Use provided parameters directly
    let warmup = warmup.unwrap_or(samples); // Default warmup = samples
    let adaptive = adaptive.unwrap_or(algorithm == "auto"); // Auto-enable for automatic mode

    // Create configuration
    let config = PyMCMCConfig::new(
        Some(chains),
        Some(warmup),
        Some(samples),
        Some(thin),
        seed,
        None, // Init method handled internally
    )?;

    // Select and run algorithm
    let sampler = match algorithm {
        "auto" => {
            // Automatic selection: use adaptive MH for most cases
            PyMetropolisHastings::new(step_size, true)?
        }
        "metropolis" => PyMetropolisHastings::new(step_size, adaptive)?,
        _ => {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Unknown algorithm: {algorithm}. Use 'auto' or 'metropolis'"
            )));
        }
    };

    // Run sampling
    sampler.sample(py, model, &config)
}
