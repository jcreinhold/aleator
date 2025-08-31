//! Common traits and interfaces for MCMC algorithms.

use super::{config::MCMCConfig, error::InferenceError, result::MCMCResult};
use crate::sampling::context::MCMCContext;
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
    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync;

    /// Run a single MCMC chain.
    ///
    /// This is primarily used internally but exposed for advanced use cases.
    ///
    /// # Errors
    ///
    /// Returns an error if chain sampling fails.
    fn sample_single_chain<F>(
        &self,
        program: F,
        config: MCMCConfig,
        chain_id: usize,
    ) -> Result<Vec<f64>, InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync;
}
