//! Common traits and interfaces for MCMC algorithms.

use super::super::{InferenceError, MCMCConfig, MCMCResult};
use crate::context::{ContextError, MCMCContext};
use aleator_core::backend::{ComputeBackend, NativeBackend};

/// Trait for MCMC sampling algorithms.
///
/// This trait provides a common interface for specific MCMC implementations.
pub trait MCMCSampler {
    /// The type of probabilistic program this sampler accepts.
    type Program<F>
    where
        F: Fn(&mut MCMCContext<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync;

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
        F: Fn(&mut MCMCContext<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync;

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
        F: Fn(&mut MCMCContext<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync;
}

/// Tensor-based state for internal MCMC computations.
///
/// This allows algorithms to work entirely with tensors internally,
/// only converting to f64 when returning results to the user.
#[derive(Debug, Clone)]
pub struct TensorState<B: ComputeBackend> {
    /// Parameter value as tensor
    pub value: B::Tensor,
    /// Log probability as tensor
    pub log_prob: B::Tensor,
}

impl<B: ComputeBackend> TensorState<B> {
    /// Creates a new tensor state.
    pub const fn new(value: B::Tensor, log_prob: B::Tensor) -> Self {
        Self { value, log_prob }
    }
}
