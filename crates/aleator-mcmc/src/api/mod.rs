//! MCMC inference API.
//!
//! Provides Markov Chain Monte Carlo sampling with automatic tuning,
//! parallel chains, and convergence diagnostics.

pub(crate) mod config;
pub(crate) mod error;
pub mod inference;
pub(crate) mod result;
pub(crate) mod sampler;

// Public API - essential types for MCMC inference
pub use config::{InitMethod, MCMCConfig};
pub use error::MCMCError;
pub use inference::mcmc;
pub use result::MCMCResult;

// Context for model definition
pub use super::sampling::MCMCContext;
