//! MCMC kernel traits and error types for Markov Chain Monte Carlo algorithms.
//!
//! This module provides the core abstractions for implementing MCMC algorithms
//! that leverage the existing trace replay infrastructure.

use crate::program::ProgramError;
use crate::trace::{Trace, TraceError};
use rand::Rng;
use thiserror::Error;

/// Error type for MCMC operations.
#[derive(Debug, Error)]
pub enum MCMCError {
    /// Invalid step size parameter.
    #[error("Invalid step size: {0} (must be finite and positive)")]
    InvalidStepSize(f64),

    /// Invalid configuration parameter.
    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    /// Numerical instability in MCMC computation.
    #[error("Numerical instability: {0}")]
    NumericalInstability(String),

    /// Trace validation failed.
    #[error("Trace validation failed: {0}")]
    TraceValidation(#[from] TraceError),

    /// Program execution failed during MCMC.
    #[error("Program execution failed: {0}")]
    ProgramExecution(#[from] ProgramError),

    /// Log probability computation failed.
    #[error("Log probability is invalid: {0}")]
    InvalidLogProb(f64),
}

/// Trait for MCMC transition kernels.
///
/// MCMC kernels define how to propose new states and compute acceptance
/// probabilities. They work with the existing trace replay infrastructure
/// to efficiently explore the posterior distribution.
///
/// # Mathematical Properties
///
/// Implementations must satisfy:
/// - **Detailed Balance**: π(x)P(x→y) = π(y)P(y→x)
/// - **Ergodicity**: All states must be reachable from any starting state
/// - **Aperiodicity**: The chain should not get trapped in cycles
///
/// # Numerical Stability
///
/// All probability computations are performed in log-space to prevent
/// numerical underflow. Implementations should validate inputs and
/// return descriptive errors for invalid parameters.
pub trait MCMCKernel: Send + Sync {
    /// Proposes a new state given the current trace.
    ///
    /// The proposed trace should maintain the same structure (addresses and
    /// distribution types) as the current trace but with potentially different
    /// parameter values.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The current trace is invalid
    /// - Numerical instability is detected
    /// - The proposal mechanism fails
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// let kernel = MetropolisHastingsKernel::new(0.1)?;
    /// let proposed = kernel.propose(&current_trace, &mut rng)?;
    /// ```
    fn propose<R: Rng>(&self, current: &Trace, rng: &mut R) -> Result<Trace, MCMCError>;

    /// Computes the log acceptance probability for a proposed transition.
    ///
    /// Uses the Metropolis-Hastings acceptance ratio in log-space:
    /// log α = min(0, log π(y) - log π(x) + log q(x|y) - log q(y|x))
    ///
    /// Where:
    /// - π(x), π(y) are the target densities (trace log probabilities)
    /// - q(y|x), q(x|y) are the proposal probabilities
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Either trace has invalid log probability
    /// - Numerical instability is detected in the computation
    /// - The acceptance probability cannot be computed
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// let log_alpha = kernel.log_accept_prob(&current, &proposed)?;
    /// let accept = rng.gen::<f64>().ln() < log_alpha;
    /// ```
    fn log_accept_prob(&self, current: &Trace, proposed: &Trace) -> Result<f64, MCMCError>;

    /// Convenience method to compute acceptance probability (not log).
    ///
    /// This method exponentiates the log acceptance probability. Use with
    /// caution as it may cause numerical issues for very small probabilities.
    ///
    /// # Errors
    ///
    /// Returns an error if `log_accept_prob` fails.
    fn accept_prob(&self, current: &Trace, proposed: &Trace) -> Result<f64, MCMCError> {
        self.log_accept_prob(current, proposed).map(f64::exp)
    }

    /// Returns the name of this kernel for diagnostics and logging.
    fn name(&self) -> &'static str;
}

/// Configuration for MCMC sampling runs.
///
/// Provides control over the number of chains, warm-up period, and
/// initialization strategy for robust MCMC inference.
#[derive(Debug, Clone)]
pub struct MCMCConfig {
    /// Number of parallel chains to run.
    ///
    /// Multiple chains help diagnose convergence issues and provide
    /// more robust estimates. Default: 4 chains.
    pub chains: usize,

    /// Number of warm-up (burn-in) samples per chain.
    ///
    /// Warm-up samples are discarded to allow the chain to reach
    /// the stationary distribution. Default: 1000 samples.
    pub warmup: usize,

    /// Number of post-warm-up samples per chain.
    ///
    /// These are the samples used for inference. Default: 1000 samples.
    pub samples: usize,

    /// Thinning interval - only keep every `thin`-th sample.
    ///
    /// Reduces autocorrelation at the cost of effective sample size.
    /// Default: 1 (no thinning).
    pub thin: usize,

    /// Initialization method for chain starting values.
    pub init_method: InitMethod,

    /// Random seed for reproducibility.
    pub seed: Option<u64>,
}

impl Default for MCMCConfig {
    fn default() -> Self {
        Self {
            chains: 4,
            warmup: 1000,
            samples: 1000,
            thin: 1,
            init_method: InitMethod::FromPrior,
            seed: None,
        }
    }
}

impl MCMCConfig {
    /// Creates a new MCMC configuration with default values.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of chains.
    #[must_use]
    pub const fn chains(mut self, chains: usize) -> Self {
        self.chains = chains;
        self
    }

    /// Sets the number of warm-up samples.
    #[must_use]
    pub const fn warmup(mut self, warmup: usize) -> Self {
        self.warmup = warmup;
        self
    }

    /// Sets the number of post-warm-up samples.
    #[must_use]
    pub const fn samples(mut self, samples: usize) -> Self {
        self.samples = samples;
        self
    }

    /// Sets the thinning interval.
    #[must_use]
    pub const fn thin(mut self, thin: usize) -> Self {
        self.thin = thin;
        self
    }

    /// Sets the initialization method.
    #[must_use]
    pub fn init_method(mut self, method: InitMethod) -> Self {
        self.init_method = method;
        self
    }

    /// Sets the random seed.
    #[must_use]
    pub const fn seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    /// Validates the configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if any parameter is invalid:
    /// - chains = 0
    /// - warmup = 0 or samples = 0
    /// - thin = 0
    /// - Invalid initialization values
    pub fn validate(&self) -> Result<(), MCMCError> {
        if self.chains == 0 {
            return Err(MCMCError::InvalidConfig(format!(
                "chains must be > 0, got {}",
                self.chains
            )));
        }

        if self.warmup == 0 {
            return Err(MCMCError::InvalidConfig(format!(
                "warmup must be > 0, got {}",
                self.warmup
            )));
        }

        if self.samples == 0 {
            return Err(MCMCError::InvalidConfig(format!(
                "samples must be > 0, got {}",
                self.samples
            )));
        }

        if self.thin == 0 {
            return Err(MCMCError::InvalidConfig(format!("thin must be > 0, got {}", self.thin)));
        }

        // Validate initialization method
        self.init_method.validate()?;

        Ok(())
    }
}

/// Methods for initializing MCMC chains.
#[derive(Debug, Clone)]
pub enum InitMethod {
    /// Initialize by sampling from the prior distribution.
    ///
    /// Uses forward sampling to generate initial values. This is robust
    /// but may be slow for models with many observations.
    FromPrior,

    /// Initialize from user-specified values.
    ///
    /// The vector should contain one value per model parameter.
    /// Values are validated for finiteness.
    FromValue(Vec<f64>),

    /// Initialize with jittered values around a center point.
    ///
    /// Adds random noise to the center point. The jitter amount
    /// specifies the standard deviation of the added noise.
    Jittered {
        /// Center point for initialization.
        center: Vec<f64>,
        /// Standard deviation of jitter noise.
        jitter: f64,
    },
}

impl InitMethod {
    /// Validates the initialization method parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `FromValue` contains non-finite values
    /// - Jittered has non-finite center or invalid jitter amount
    pub fn validate(&self) -> Result<(), MCMCError> {
        match self {
            Self::FromPrior => Ok(()),
            Self::FromValue(values) => {
                for (i, &value) in values.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(MCMCError::InvalidConfig(format!(
                            "FromValue[{i}] is not finite: {value}"
                        )));
                    }
                }
                Ok(())
            }
            Self::Jittered { center, jitter } => {
                for (i, &value) in center.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(MCMCError::InvalidConfig(format!(
                            "Jittered center[{i}] is not finite: {value}"
                        )));
                    }
                }

                if !jitter.is_finite() || *jitter <= 0.0 {
                    return Err(MCMCError::InvalidConfig(format!(
                        "Jittered jitter must be finite and positive: {jitter}"
                    )));
                }

                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcmc_config_defaults() {
        let config = MCMCConfig::default();
        assert_eq!(config.chains, 4);
        assert_eq!(config.warmup, 1000);
        assert_eq!(config.samples, 1000);
        assert_eq!(config.thin, 1);
        assert!(matches!(config.init_method, InitMethod::FromPrior));
        assert!(config.seed.is_none());
    }

    #[test]
    fn test_mcmc_config_builder() {
        let config = MCMCConfig::new()
            .chains(8)
            .warmup(500)
            .samples(2000)
            .thin(2)
            .seed(Some(42));

        assert_eq!(config.chains, 8);
        assert_eq!(config.warmup, 500);
        assert_eq!(config.samples, 2000);
        assert_eq!(config.thin, 2);
        assert_eq!(config.seed, Some(42));
    }

    #[test]
    fn test_mcmc_config_validation_valid() {
        let config = MCMCConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_mcmc_config_validation_zero_chains() {
        let config = MCMCConfig::default().chains(0);
        let result = config.validate();
        assert!(matches!(result, Err(MCMCError::InvalidConfig(_))));
    }

    #[test]
    fn test_mcmc_config_validation_zero_warmup() {
        let config = MCMCConfig::default().warmup(0);
        let result = config.validate();
        assert!(matches!(result, Err(MCMCError::InvalidConfig(_))));
    }

    #[test]
    fn test_mcmc_config_validation_zero_samples() {
        let config = MCMCConfig::default().samples(0);
        let result = config.validate();
        assert!(matches!(result, Err(MCMCError::InvalidConfig(_))));
    }

    #[test]
    fn test_mcmc_config_validation_zero_thin() {
        let config = MCMCConfig::default().thin(0);
        let result = config.validate();
        assert!(matches!(result, Err(MCMCError::InvalidConfig(_))));
    }

    #[test]
    fn test_init_method_validation_from_prior() {
        let method = InitMethod::FromPrior;
        assert!(method.validate().is_ok());
    }

    #[test]
    fn test_init_method_validation_from_value_valid() {
        let method = InitMethod::FromValue(vec![1.0, 2.0, 3.0]);
        assert!(method.validate().is_ok());
    }

    #[test]
    fn test_init_method_validation_from_value_nan() {
        let method = InitMethod::FromValue(vec![1.0, f64::NAN, 3.0]);
        let result = method.validate();
        assert!(matches!(result, Err(MCMCError::InvalidConfig(_))));
    }

    #[test]
    fn test_init_method_validation_from_value_inf() {
        let method = InitMethod::FromValue(vec![1.0, f64::INFINITY, 3.0]);
        let result = method.validate();
        assert!(matches!(result, Err(MCMCError::InvalidConfig(_))));
    }

    #[test]
    fn test_init_method_validation_jittered_valid() {
        let method = InitMethod::Jittered {
            center: vec![0.0, 1.0],
            jitter: 0.1,
        };
        assert!(method.validate().is_ok());
    }

    #[test]
    fn test_init_method_validation_jittered_nan_center() {
        let method = InitMethod::Jittered {
            center: vec![f64::NAN, 1.0],
            jitter: 0.1,
        };
        let result = method.validate();
        assert!(matches!(result, Err(MCMCError::InvalidConfig(_))));
    }

    #[test]
    fn test_init_method_validation_jittered_invalid_jitter() {
        let method = InitMethod::Jittered {
            center: vec![0.0, 1.0],
            jitter: 0.0,
        };
        let result = method.validate();
        assert!(matches!(result, Err(MCMCError::InvalidConfig(_))));
    }

    #[test]
    fn test_init_method_validation_jittered_nan_jitter() {
        let method = InitMethod::Jittered {
            center: vec![0.0, 1.0],
            jitter: f64::NAN,
        };
        let result = method.validate();
        assert!(matches!(result, Err(MCMCError::InvalidConfig(_))));
    }
}
