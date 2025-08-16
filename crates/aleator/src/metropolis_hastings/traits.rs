//! Common traits and interfaces for MCMC algorithms.

use super::context::MCMCContext;
use super::{InferenceError, MCMCConfig, MCMCResult};
use aleator_core::ContextError;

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

/// Scalar-based state for internal MCMC computations.
///
/// This represents the current state of a parameter during MCMC sampling,
/// working directly with f64 values for optimal performance.
#[derive(Debug, Clone)]
pub struct ScalarState {
    /// Parameter value
    pub value: f64,
    /// Log probability density
    pub log_prob: f64,
}

impl ScalarState {
    /// Creates a new scalar state.
    pub const fn new(value: f64, log_prob: f64) -> Self {
        Self { value, log_prob }
    }
}
