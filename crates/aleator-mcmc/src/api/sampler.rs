//! Common traits and interfaces for MCMC algorithms.

use super::{config::MCMCConfig, result::MCMCResult};
use crate::{MCMCError, sampling::context::MCMCContext};
use aleator_model::ContextError;

/// Trait for MCMC sampling algorithms.
///
/// This trait provides a common interface for specific MCMC implementations
/// using scalar operations for maximum performance.
pub trait MCMCSampler {
    /// Sample from a probabilistic program using this MCMC algorithm.
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to sample from
    /// * `config` - Configuration parameters for the MCMC algorithm
    ///
    /// # Errors
    ///
    /// Returns an error if sampling fails or configuration is invalid.
    ///
    /// # Returns
    ///
    /// An `MCMCResult` containing samples from all chains and convergence diagnostics.
    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult, MCMCError>
    where
        F: Fn(&mut MCMCContext) -> Result<(), ContextError> + Send + Sync;
}
