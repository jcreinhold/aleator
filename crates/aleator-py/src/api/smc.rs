//! Sequential Monte Carlo interface
//!
//! # Design Rationale
//!
//! SMC is exposed separately because it operates on sequential data with a different
//! computational model than MCMC. The interface accepts observations and processes
//! them sequentially through particle filtering.

#![allow(clippy::needless_pass_by_value)] // PyO3 requires owned PyObject in function signatures

use pyo3::prelude::*;

use crate::algorithms::smc::{PyResamplingMethod, PySMC, PySMCConfig, PySMCResult};

/// Run Sequential Monte Carlo inference
///
/// # Design Decisions
///
/// - Observations are required (SMC is for sequential/filtering problems)
/// - Resampling method is a string for simplicity (not an enum)
/// - Returns particles and weights for flexibility
#[pyfunction]
#[pyo3(signature = (program, observations, *, particles=1000, resampling="systematic", ess_threshold=0.5, seed=None), text_signature = "(program: Callable[[Callable, Callable, float, float | None, int], float], observations: list[float], *, particles: int = 1000, resampling: str = 'systematic', ess_threshold: float = 0.5, seed: int | None = None) -> SMCResult")]
pub fn smc(
    py: Python<'_>,
    program: PyObject,
    observations: Vec<f64>,
    particles: usize,
    resampling: &str,
    ess_threshold: f64,
    seed: Option<u64>,
) -> PyResult<PySMCResult> {
    // Map resampling string to enum
    let resampling_method = match resampling {
        "systematic" => PyResamplingMethod::Systematic,
        "multinomial" => PyResamplingMethod::Multinomial,
        "stratified" => PyResamplingMethod::Stratified,
        "residual" => PyResamplingMethod::Residual,
        _ => {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Unknown resampling method: {resampling}. Use 'systematic', 'multinomial', 'stratified', or 'residual'"
            )));
        }
    };

    // Create configuration
    let config = PySMCConfig::new(Some(particles), Some(resampling_method), Some(ess_threshold), seed)?;

    // Create and run sampler
    let sampler = PySMC::new();
    sampler.run(py, program, observations, &config)
}
