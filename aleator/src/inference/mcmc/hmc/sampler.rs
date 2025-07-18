//! Hamiltonian Monte Carlo sampler implementation.
//!
//! Provides the main HMC sampler that implements the MCMCSampler trait.
//! This implementation requires the burn-backend feature.

use super::super::traits::MCMCSampler;
use crate::inference::{InferenceError, MCMCConfig, MCMCResult, Program};
use aleator_core::backend::SimpleBackend;

/// Configuration for Hamiltonian Monte Carlo.
#[derive(Debug, Clone)]
pub struct HMCConfig {
    /// Step size for leapfrog integration (ε)
    pub step_size: f64,
    /// Number of leapfrog steps (L)
    pub num_steps: usize,
    /// Mass matrix (M)
    pub mass_matrix: Vec<f64>,
    /// Whether to use dual averaging for step size adaptation
    pub adapt_step_size: bool,
    /// Target acceptance rate for dual averaging
    pub target_acceptance: f64,
    /// Initial step size for dual averaging
    pub initial_step_size: f64,
    /// Maximum tree depth for NUTS
    pub max_tree_depth: usize,
}

impl Default for HMCConfig {
    fn default() -> Self {
        Self {
            step_size: 0.1,
            num_steps: 10,
            mass_matrix: vec![1.0], // Will be resized based on parameter count
            adapt_step_size: true,
            target_acceptance: 0.8,
            initial_step_size: 0.1,
            max_tree_depth: 10,
        }
    }
}

/// Hamiltonian Monte Carlo sampler.
pub struct HamiltonianMonteCarlo {
    config: HMCConfig,
}

impl HamiltonianMonteCarlo {
    /// Creates a new HMC sampler with the given configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the step size is not positive or if the number of steps is zero.
    pub fn new(config: HMCConfig) -> Result<Self, InferenceError> {
        if config.step_size <= 0.0 {
            return Err(InferenceError::Configuration("Step size must be positive".to_string()));
        }
        if config.num_steps == 0 {
            return Err(InferenceError::Configuration(
                "Number of steps must be positive".to_string(),
            ));
        }

        Ok(Self { config })
    }

    /// Creates a new HMC sampler with default configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the default configuration is invalid (should never happen).
    pub fn with_defaults() -> Result<Self, InferenceError> {
        Self::new(HMCConfig::default())
    }
}

#[cfg(feature = "burn-backend")]
impl MCMCSampler<SimpleBackend> for HamiltonianMonteCarlo {
    fn algorithm_name(&self) -> &'static str {
        "Hamiltonian Monte Carlo"
    }

    fn validate_parameters(&self) -> Result<(), InferenceError> {
        if self.config.step_size <= 0.0 {
            return Err(InferenceError::Configuration("Step size must be positive".to_string()));
        }
        if self.config.num_steps == 0 {
            return Err(InferenceError::Configuration(
                "Number of steps must be positive".to_string(),
            ));
        }
        Ok(())
    }

    fn sample<P>(&self, _program: P, _config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        P: Program<SimpleBackend> + Clone + Send + Sync,
    {
        // HMC implementation would go here with burn-backend
        // For now, return an error indicating it's not implemented
        Err(InferenceError::Algorithm(
            "HMC implementation with burn-backend is not yet complete".to_string(),
        ))
    }
}

#[cfg(not(feature = "burn-backend"))]
impl MCMCSampler<SimpleBackend> for HamiltonianMonteCarlo {
    fn algorithm_name(&self) -> &'static str {
        "Hamiltonian Monte Carlo"
    }

    fn validate_parameters(&self) -> Result<(), InferenceError> {
        if self.config.step_size <= 0.0 {
            return Err(InferenceError::Configuration("Step size must be positive".to_string()));
        }
        if self.config.num_steps == 0 {
            return Err(InferenceError::Configuration(
                "Number of steps must be positive".to_string(),
            ));
        }
        Ok(())
    }

    fn sample<P>(&self, _program: P, _config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        P: Program<SimpleBackend> + Clone + Send + Sync,
    {
        Err(InferenceError::Algorithm(
            "HMC requires burn-backend feature".to_string(),
        ))
    }
}
