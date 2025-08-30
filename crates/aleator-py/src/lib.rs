//! Python bindings for Aleator probabilistic programming library
//!
//! This module provides a minimal, deep API for probabilistic programming.
//! Only essential functions are exposed to users - all implementation details are hidden.
//!
//! # Design Rationale
//!
//! We expose only 10 public functions: 3 samplers, 6 distributions, 1 scope function.
//! This keeps the API surface minimal while providing full power to users.

#![allow(clippy::unused_self)] // PyO3 methods require self even if unused
#![allow(clippy::missing_const_for_fn)] // PyO3 methods can't be const

// Module structure follows vertical slices
mod algorithms;
mod api;
mod core;
mod internal;

use pyo3::prelude::*;

/// Aleator Python module - exposes only the deep API
#[pymodule]
fn _aleator(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Initialize tracing if RUST_LOG is set
    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        if std::env::var("RUST_LOG").is_ok() {
            tracing_subscriber::fmt().init();
            tracing::info!("Aleator-py initialized");
        }
    });

    // ==========================================================
    // PUBLIC API - Only 10 functions exposed
    // ==========================================================

    // Distribution factories (6)
    m.add_function(wrap_pyfunction!(api::distributions::normal, m)?)?;
    m.add_function(wrap_pyfunction!(api::distributions::beta, m)?)?;
    m.add_function(wrap_pyfunction!(api::distributions::uniform, m)?)?;
    m.add_function(wrap_pyfunction!(api::distributions::gamma, m)?)?;
    m.add_function(wrap_pyfunction!(api::distributions::bernoulli, m)?)?;
    m.add_function(wrap_pyfunction!(api::distributions::categorical, m)?)?;

    // Sampling functions (3)
    m.add_function(wrap_pyfunction!(api::mcmc::mcmc, m)?)?;
    m.add_function(wrap_pyfunction!(api::nuts::nuts, m)?)?;
    m.add_function(wrap_pyfunction!(api::smc::smc, m)?)?;

    // Scope helper (1)
    m.add_function(wrap_pyfunction!(core::context::scope, m)?)?;

    // ==========================================================
    // INTERNAL CLASSES - Not directly exposed, but needed for functionality
    // ==========================================================

    // These are returned by the API functions but not directly constructible

    // Core types (used by returned objects)
    m.add_class::<core::context::PyContext>()?;
    // Temporarily disabled - ExecutionTrace is now private in deep modules refactoring
    // m.add_class::<core::trace::PyTraceSite>()?;
    // m.add_class::<core::trace::PyExecutionTrace>()?;

    // Distribution classes (returned by factories)
    m.add_class::<core::distributions::PyNormal>()?;
    m.add_class::<core::distributions::PyBeta>()?;
    m.add_class::<core::distributions::PyUniform>()?;
    m.add_class::<core::distributions::PyGamma>()?;
    m.add_class::<core::distributions::PyBernoulli>()?;
    m.add_class::<core::distributions::PyCategorical>()?;

    // Result types (returned by samplers)
    m.add_class::<algorithms::metropolis_hastings::PyMCMCResult>()?;
    m.add_class::<algorithms::metropolis_hastings::PyChainDiagnostics>()?;
    m.add_class::<algorithms::nuts::PyNUTSResults>()?;
    m.add_class::<algorithms::smc::PySMCResult>()?;

    // Configuration types (used internally)
    m.add_class::<algorithms::metropolis_hastings::PyMCMCConfig>()?;
    m.add_class::<algorithms::nuts::PyNUTSConfig>()?;
    m.add_class::<algorithms::smc::PySMCConfig>()?;
    m.add_class::<algorithms::smc::PyResamplingMethod>()?;

    // Sampler types (used internally)
    m.add_class::<algorithms::metropolis_hastings::PyMetropolisHastings>()?;
    m.add_class::<algorithms::nuts::PyNUTS>()?;
    m.add_class::<algorithms::smc::PySMC>()?;

    // Lazy program support (for NUTS)
    m.add_class::<internal::lazy_program::PyLazyProgram>()?;

    // Symbolic value support (for NUTS unified interface)
    m.add_class::<core::symbolic::PySymbolicValue>()?;

    // Lazy distribution classes (for NUTS recording)
    m.add_class::<core::lazy_distributions::PyLazyNormal>()?;
    m.add_class::<core::lazy_distributions::PyLazyBeta>()?;
    m.add_class::<core::lazy_distributions::PyLazyUniform>()?;
    m.add_class::<core::lazy_distributions::PyLazyGamma>()?;
    m.add_class::<core::lazy_distributions::PyLazyBernoulli>()?;
    m.add_class::<core::lazy_distributions::PyLazyCategorical>()?;

    // Init methods (used internally)
    m.add_class::<internal::init_method::PyInitMethod>()?;
    m.add_class::<internal::init_method::PyFromPrior>()?;
    m.add_class::<internal::init_method::PyFromValue>()?;
    m.add_class::<internal::init_method::PyJittered>()?;
    m.add_function(wrap_pyfunction!(internal::init_method::from_prior, m)?)?;
    m.add_function(wrap_pyfunction!(internal::init_method::from_value, m)?)?;
    m.add_function(wrap_pyfunction!(internal::init_method::jittered, m)?)?;

    Ok(())
}
