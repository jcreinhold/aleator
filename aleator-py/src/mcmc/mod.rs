//! MCMC functionality for Python bindings
//!
//! This module provides Python bindings for Markov Chain Monte Carlo sampling,
//! including the Metropolis-Hastings algorithm with convergence diagnostics.

pub mod config;
pub mod context;
pub mod diagnostics;
pub mod result;
pub mod sampler;

// HMC modules (only available with burn-backend feature)
#[cfg(feature = "burn-backend")]
pub mod burn_program;
#[cfg(feature = "burn-backend")]
pub mod hmc_config;
#[cfg(feature = "burn-backend")]
pub mod hmc_sampler;

// Re-export key types for convenience
pub use config::PyMCMCConfig;
pub use diagnostics::PyChainDiagnostics;
pub use result::PyMCMCResult;
pub use sampler::PyMetropolisHastings;

// Re-export HMC types when available
#[cfg(feature = "burn-backend")]
pub use hmc_config::PyHMCConfig;
#[cfg(feature = "burn-backend")]
pub use hmc_sampler::PyHMC;
