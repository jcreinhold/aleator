//! MCMC functionality for Python bindings
//!
//! This module provides Python bindings for Markov Chain Monte Carlo sampling,
//! including the Metropolis-Hastings algorithm with convergence diagnostics.

pub mod config;
pub mod context;
pub mod diagnostics;
pub mod result;
pub mod sampler;

// HMC modules (always available since we require burn-backend)
pub mod burn_program;
pub mod hmc_config;
pub mod hmc_sampler;

// Re-export key types for convenience
pub use config::PyMCMCConfig;
pub use diagnostics::PyChainDiagnostics;
pub use result::PyMCMCResult;
pub use sampler::PyMetropolisHastings;

// Re-export HMC types
pub use hmc_config::PyHMCConfig;
pub use hmc_sampler::PyHMC;
