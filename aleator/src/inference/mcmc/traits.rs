//! Common traits and interfaces for MCMC algorithms.

use super::super::{InferenceError, MCMCConfig, MCMCResult};
use crate::context::{Context, ContextError};
use aleator_core::backend::ComputationBackend;

/// Trait for MCMC sampling algorithms.
///
/// This trait provides a common interface for all MCMC algorithms including
/// Metropolis-Hastings, HMC, NUTS, and other variants.
///
/// # Type Parameters
///
/// * `B` - The computation backend used for computations (e.g., `SimpleBackend`, `BurnBackend`)
pub trait MCMCSampler<B: ComputationBackend> {
    /// Sample from a probabilistic program using this MCMC algorithm.
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to sample from
    /// * `config` - Configuration parameters for the MCMC algorithm
    ///
    /// # Returns
    ///
    /// An `MCMCResult` containing samples from all chains and convergence diagnostics.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The configuration is invalid
    /// - Program execution fails
    /// - Numerical instabilities occur
    /// - Convergence diagnostics cannot be computed
    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        F: Fn(&mut Context<B>) -> Result<f64, ContextError> + Copy + Send + Sync;

    /// Returns the name of this MCMC algorithm for diagnostics and logging.
    fn algorithm_name(&self) -> &'static str;

    /// Returns whether this algorithm supports automatic differentiation.
    ///
    /// This is used to determine compatibility with different backend types:
    /// - `false`: Works with `SimpleBackend` (derivative-free algorithms like MH)
    /// - `true`: Requires `BurnBackend` or other autodiff backend (gradient-based algorithms like HMC/NUTS)
    fn requires_autodiff(&self) -> bool {
        false
    }

    /// Validates algorithm-specific parameters.
    ///
    /// This is called before sampling begins to ensure all algorithm parameters
    /// are valid and consistent.
    ///
    /// # Errors
    ///
    /// Returns an error if any algorithm-specific parameter is invalid.
    fn validate_parameters(&self) -> Result<(), InferenceError>;
}

/// Trait for MCMC kernels that define transition mechanics.
///
/// This trait abstracts the core transition step of MCMC algorithms,
/// allowing for modular composition of different proposal mechanisms,
/// acceptance criteria, and adaptation strategies.
pub trait MCMCKernel<B: ComputationBackend> {
    /// The state type that this kernel operates on.
    type State;

    /// Proposes a new state given the current state.
    ///
    /// # Arguments
    ///
    /// * `current_state` - The current MCMC state
    /// * `rng` - Random number generator for stochastic proposals
    ///
    /// # Returns
    ///
    /// A proposed new state.
    fn propose(&self, current_state: &Self::State, rng: &mut dyn rand::RngCore) -> Self::State;

    /// Computes the log probability of accepting a transition.
    ///
    /// This implements the acceptance criterion (e.g., Metropolis-Hastings ratio)
    /// for the proposed transition.
    ///
    /// # Arguments
    ///
    /// * `current_state` - The current MCMC state
    /// * `proposed_state` - The proposed new state
    ///
    /// # Returns
    ///
    /// The log probability of accepting the transition. Values ≥ 0 correspond
    /// to acceptance probability ≥ 1 (always accept).
    ///
    /// # Errors
    ///
    /// Returns an error if log probability computation fails.
    fn log_acceptance_probability(
        &self,
        current_state: &Self::State,
        proposed_state: &Self::State,
    ) -> Result<f64, InferenceError>;

    /// Updates kernel parameters based on acceptance history (adaptive MCMC).
    ///
    /// This is called periodically during warmup to adapt algorithm parameters
    /// (e.g., step size, mass matrix) to improve efficiency.
    ///
    /// # Arguments
    ///
    /// * `acceptance_rate` - Recent acceptance rate
    /// * `iteration` - Current iteration number
    fn adapt(&mut self, acceptance_rate: f64, iteration: usize);

    /// Returns the name of this kernel for diagnostics.
    fn kernel_name(&self) -> &'static str;
}

/// Trait for initialization strategies for MCMC chains.
///
/// Different initialization methods can significantly impact MCMC performance,
/// especially for multimodal distributions or models with complex geometry.
pub trait MCMCInitializer<B: ComputationBackend> {
    /// The state type this initializer produces.
    type State;

    /// Initializes a single MCMC chain.
    ///
    /// # Arguments
    ///
    /// * `chain_id` - Identifier for this chain (for reproducible initialization)
    /// * `rng` - Random number generator
    ///
    /// # Returns
    ///
    /// An initial state for the MCMC chain.
    ///
    /// # Errors
    ///
    /// Returns an error if initialization fails (e.g., unable to find valid starting point).
    fn initialize(&self, chain_id: usize, rng: &mut dyn rand::RngCore) -> Result<Self::State, InferenceError>;

    /// Returns the name of this initialization strategy.
    fn initializer_name(&self) -> &'static str;
}

/// Common MCMC state representation for single-parameter models.
///
/// This is a simplified state representation suitable for many common use cases.
/// More complex algorithms may define their own state types.
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleState {
    /// Parameter value(s) - for single parameter models, this contains one value
    pub parameters: Vec<f64>,
    /// Log probability of the current state (prior + likelihood)
    pub log_prob: f64,
    /// Additional algorithm-specific metadata
    pub metadata: std::collections::HashMap<String, f64>,
}

impl SimpleState {
    /// Creates a new simple state with a single parameter.
    pub fn new(parameter: f64, log_prob: f64) -> Self {
        Self {
            parameters: vec![parameter],
            log_prob,
            metadata: std::collections::HashMap::new(),
        }
    }

    /// Gets the first (primary) parameter value.
    ///
    /// # Panics
    ///
    /// Panics if there are no parameters in the state.
    #[allow(clippy::indexing_slicing)]
    pub fn parameter(&self) -> f64 {
        self.parameters[0]
    }

    /// Sets the first (primary) parameter value.
    ///
    /// # Panics
    ///
    /// Panics if there are no parameters in the state.
    #[allow(clippy::indexing_slicing)]
    pub fn set_parameter(&mut self, value: f64) {
        self.parameters[0] = value;
    }
}
