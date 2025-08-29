//! NUTS (No-U-Turn Sampler) unified callback interface
//!
//! # Design Rationale
//!
//! NUTS now uses the same callback interface as MCMC/SMC for consistency.
//! The two-phase approach (recording then JIT compilation) maintains performance
//! while providing a unified user experience.

#![allow(clippy::needless_pass_by_value)] // PyO3 requires owned PyObject in function signatures

use pyo3::prelude::*;

use crate::algorithms::nuts::callbacks::{create_nuts_observe_function, create_nuts_sample_function};
use crate::algorithms::nuts::recording::NUTSRecordingContext;
use crate::algorithms::nuts::{PyNUTS, PyNUTSConfig, PyNUTSResults};
use crate::internal::lazy_program::{LazyProgram, PyLazyProgram};

/// Run NUTS sampling with unified callback interface
///
/// # Design Decisions
///
/// - Single interface: accepts callback model def model(sample, observe)
/// - Configuration via kwargs keeps the interface simple  
/// - Returns NUTS-specific diagnostics (divergences, tree depth)
/// - Recording phase: captures model structure via callbacks
/// - Execution phase: JIT compiles and runs native gradients
#[pyfunction]
#[pyo3(signature = (model, *, samples=1000, chains=1, warmup=500, seed=None, initial=None, target_accept=0.8, max_depth=10, diagonal_mass=true), text_signature = "(model: Callable[[Callable, Callable], float], *, samples: int = 1000, chains: int = 1, warmup: int = 500, seed: int | None = None, initial: list[float] | None = None, target_accept: float = 0.8, max_depth: int = 10, diagonal_mass: bool = True) -> NUTSResults")]
pub fn nuts(
    py: Python<'_>,
    model: PyObject,
    samples: usize,
    chains: usize,
    warmup: usize,
    seed: Option<u64>,
    initial: Option<Vec<f64>>,
    target_accept: f64,
    max_depth: usize,
    diagonal_mass: bool,
) -> PyResult<PyNUTSResults> {
    // Single strategy: unified callback interface only
    let lazy_program = record_model_with_callbacks(py, &model)?;
    execute_nuts_with_program(
        py,
        lazy_program,
        samples,
        chains,
        warmup,
        seed,
        initial,
        target_accept,
        max_depth,
        diagonal_mass,
    )
}

/// Record model using unified callback interface
fn record_model_with_callbacks(py: Python<'_>, model: &PyObject) -> PyResult<LazyProgram> {
    // Create NUTS recording context
    let mut recording_ctx = NUTSRecordingContext::new();

    // Create NUTS-specific callback functions
    let sample_fn = create_nuts_sample_function(py, &raw mut recording_ctx)?;
    let observe_fn = create_nuts_observe_function(py, &raw mut recording_ctx)?;

    // Execute model with recording callbacks - this captures the model structure
    model.call1(py, (sample_fn, observe_fn))?;

    // Convert recorded operations to LazyProgram for JIT compilation
    Ok(recording_ctx.into_lazy_program())
}

/// Execute NUTS with `LazyProgram` and configuration
fn execute_nuts_with_program(
    py: Python<'_>,
    lazy_program: LazyProgram,
    samples: usize,
    chains: usize,
    warmup: usize,
    seed: Option<u64>,
    initial: Option<Vec<f64>>,
    target_accept: f64,
    max_depth: usize,
    diagonal_mass: bool,
) -> PyResult<PyNUTSResults> {
    // Create configuration
    let config = PyNUTSConfig {
        target_accept_prob: target_accept,
        max_tree_depth: max_depth,
        step_size: None, // Auto-tuned
        adapt_steps: warmup,
        diagonal_mass,
        seed,
    };

    // Create NUTS sampler with LazyProgram
    let py_lazy_program = PyLazyProgram::from(lazy_program);
    let sampler = PyNUTS::new_from_lazy_program(&py_lazy_program, config)?;

    // Run sampling (with chains if specified)
    sampler.sample_chains(py, warmup, samples, chains, initial)
}
