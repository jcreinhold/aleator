//! MCMC functionality for Python bindings
//!
//! This module provides Python bindings for Markov Chain Monte Carlo sampling,
//! including the Metropolis-Hastings algorithm with convergence diagnostics.

pub mod config;
pub mod diagnostics;
pub mod functions;
pub mod result;
pub mod sampler;

// Re-export key types for convenience
pub use config::PyMCMCConfig;
pub use diagnostics::PyChainDiagnostics;
pub use result::PyMCMCResult;
pub use sampler::PyMetropolisHastings;
