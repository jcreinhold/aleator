//! Python bindings for Aleator probabilistic programming library
//!
//! This module provides optimized Python bindings for scalar-first probabilistic programming.
//! All operations work directly with f64 values for optimal performance.

// Allow some clippy warnings that are common in PyO3 code
#![allow(clippy::unused_self)] // PyO3 methods require self even if unused
#![allow(clippy::missing_const_for_fn)] // PyO3 methods can't be const
#![allow(clippy::wildcard_imports)] // Common in tests
#![allow(clippy::float_cmp)] // Exact comparisons are fine in tests
#![allow(clippy::approx_constant)] // Fine in tests
#![allow(clippy::unnecessary_literal_bound)] // PyO3 lifetime requirements

mod context;
mod distributions;
mod error;
mod init_method;
mod mcmc;
mod nuts;
mod recorded_program;
mod recording;
mod smc;
mod trace;

use pyo3::prelude::*;
use pyo3::wrap_pyfunction;

/// Aleator Python module
#[pymodule]
fn _aleator(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Context types
    m.add_class::<context::PyContext>()?;
    m.add_function(wrap_pyfunction!(context::scope, m)?)?;

    // Trace types
    m.add_class::<trace::PyTraceSite>()?;
    m.add_class::<trace::PyExecutionTrace>()?;

    // Distribution types
    m.add_class::<distributions::PyNormal>()?;
    m.add_class::<distributions::PyBeta>()?;
    m.add_class::<distributions::PyUniform>()?;
    m.add_class::<distributions::PyGamma>()?;
    m.add_class::<distributions::PyBernoulli>()?;
    m.add_class::<distributions::PyCategorical>()?;

    // Distribution factory functions
    m.add_function(wrap_pyfunction!(distributions::normal, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::beta, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::uniform, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::gamma, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::bernoulli, m)?)?;
    m.add_function(wrap_pyfunction!(distributions::categorical, m)?)?;

    // MCMC types
    m.add_class::<mcmc::PyMetropolisHastings>()?;
    m.add_class::<mcmc::PyMCMCConfig>()?;
    m.add_class::<mcmc::PyMCMCResult>()?;
    m.add_class::<mcmc::PyChainDiagnostics>()?;
    m.add_class::<mcmc::context::PyMCMCContext>()?;

    // SMC types
    m.add_class::<smc::PySMC>()?;
    m.add_class::<smc::PySMCConfig>()?;
    m.add_class::<smc::PySMCResult>()?;
    m.add_class::<smc::PyResamplingMethod>()?;

    // Init method types and factory functions
    m.add_class::<init_method::PyInitMethod>()?;
    m.add_class::<init_method::PyFromPrior>()?;
    m.add_class::<init_method::PyFromValue>()?;
    m.add_class::<init_method::PyJittered>()?;
    m.add_function(wrap_pyfunction!(init_method::from_prior, m)?)?;
    m.add_function(wrap_pyfunction!(init_method::from_value, m)?)?;
    m.add_function(wrap_pyfunction!(init_method::jittered, m)?)?;

    // NUTS types
    m.add_class::<nuts::PyNUTS>()?;
    m.add_class::<nuts::PyNUTSResults>()?;

    // Recording types for NUTS JIT compilation
    m.add_class::<recording::PyRecordingContext>()?;
    m.add_class::<recording::TrackedValue>()?;

    Ok(())
}
