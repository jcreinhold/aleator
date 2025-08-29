//! MCMC inference API.
//!
//! Provides Markov Chain Monte Carlo sampling with automatic tuning,
//! parallel chains, and convergence diagnostics.

pub(crate) mod config;
pub(crate) mod error;
pub(crate) mod result;
pub(crate) mod sampler;

// Public API - essential types for MCMC inference
pub use config::MCMCConfig;
pub use error::InferenceError;
pub use result::MCMCResult;
pub use sampler::MCMCSampler;
