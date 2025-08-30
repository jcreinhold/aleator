//! Configuration for MCMC sampling.

use super::error::InferenceError;
use crate::adaptation::config::{AdaptiveMode, RAMConfig};
use crate::adaptation::step_size::AutoTuningConfig;

/// Configuration for MCMC sampling.
///
/// Controls sampling behavior including chains, iterations, and adaptation.
/// Default settings work well for most problems.
///
/// # Example
/// ```ignore
/// // Simple usage with defaults
/// let config = MCMCConfig::default();
///
/// // Common customization
/// let config = MCMCConfig::new()
///     .with_chains(4)
///     .with_samples(10_000)
///     .with_adaptive();  // Enable adaptive MCMC
/// ```
#[derive(Debug, Clone)]
pub struct MCMCConfig {
    // Core settings
    pub(crate) chains: usize,
    pub(crate) warmup: usize,
    pub(crate) samples: usize,
    pub(crate) thin: usize,
    pub(crate) seed: Option<u64>,
    pub(crate) compute_diagnostics: bool,

    // Hidden complexity - initialization
    pub(crate) init_method: InitMethod,

    // Hidden complexity - adaptive modes
    pub(crate) adaptive_mode: Option<AdaptiveMode>,
    #[allow(dead_code)] // Reserved for future auto-tuning features
    pub(crate) auto_tuning: Option<AutoTuningConfig>,
}

impl Default for MCMCConfig {
    fn default() -> Self {
        Self {
            chains: 4,
            warmup: 1000,
            samples: 1000,
            thin: 1,
            seed: None,
            compute_diagnostics: true,
            init_method: InitMethod::FromPrior,
            adaptive_mode: None,
            auto_tuning: None,
        }
    }
}

impl MCMCConfig {
    /// Creates a new MCMC configuration with sensible defaults.
    pub fn new() -> Self {
        Self::default()
    }

    // Simple builder methods for common settings

    /// Sets the number of parallel chains.
    #[must_use]
    pub const fn with_chains(mut self, chains: usize) -> Self {
        self.chains = chains;
        self
    }

    /// Sets the number of warmup iterations.
    #[must_use]
    pub const fn with_warmup(mut self, warmup: usize) -> Self {
        self.warmup = warmup;
        self
    }

    /// Sets the number of samples to draw.
    #[must_use]
    pub const fn with_samples(mut self, samples: usize) -> Self {
        self.samples = samples;
        self
    }

    /// Sets the thinning factor (keep every nth sample).
    #[must_use]
    pub const fn with_thin(mut self, thin: usize) -> Self {
        self.thin = thin;
        self
    }

    /// Sets a random seed for reproducibility.
    #[must_use]
    pub const fn with_seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    /// Sets the initialization method.
    #[must_use]
    pub const fn init_method(mut self, method: InitMethod) -> Self {
        self.init_method = method;
        self
    }

    /// Sets whether to compute diagnostics.
    #[must_use]
    pub const fn compute_diagnostics(mut self, compute: bool) -> Self {
        self.compute_diagnostics = compute;
        self
    }

    // Convenience methods for common configurations

    /// Enables adaptive MCMC with sensible defaults.
    ///
    /// Uses Robust Adaptive Metropolis (RAM) which automatically
    /// learns the optimal proposal distribution during sampling.
    #[must_use]
    pub fn with_adaptive(mut self) -> Self {
        self.adaptive_mode = Some(AdaptiveMode::RAM(Some(RAMConfig::default())));
        self
    }

    /// Initializes chains from the prior distribution.
    #[must_use]
    pub fn init_from_prior(mut self) -> Self {
        self.init_method = InitMethod::FromPrior;
        self
    }

    /// Initializes all chains at the same fixed value.
    #[must_use]
    pub fn init_at_value(mut self, value: f64) -> Self {
        self.init_method = InitMethod::Fixed(value);
        self
    }

    /// Initializes chains dispersed around a center point.
    #[must_use]
    pub fn init_dispersed(mut self, center: f64, scale: f64) -> Self {
        self.init_method = InitMethod::Dispersed { center, scale };
        self
    }

    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the configuration is invalid.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.chains == 0 {
            return Err(InferenceError::Configuration("chains must be > 0".into()));
        }
        if self.samples == 0 {
            return Err(InferenceError::Configuration("samples must be > 0".into()));
        }
        if self.thin == 0 {
            return Err(InferenceError::Configuration("thin must be > 0".into()));
        }
        Ok(())
    }

    // Getter methods for field access

    /// Returns the number of chains.
    pub const fn get_chains(&self) -> usize {
        self.chains
    }

    /// Returns the number of warmup iterations.
    pub const fn get_warmup(&self) -> usize {
        self.warmup
    }

    /// Returns the number of samples per chain.
    pub const fn get_samples(&self) -> usize {
        self.samples
    }

    /// Returns the thinning interval.
    pub const fn get_thin(&self) -> usize {
        self.thin
    }

    /// Returns the seed if set.
    pub const fn get_seed(&self) -> Option<u64> {
        self.seed
    }
}

/// Initialization method for MCMC chains.
///
/// Internal type - users should use builder methods on `MCMCConfig` instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InitMethod {
    /// Sample initial values from the prior.
    FromPrior,
    /// Use a fixed value for all chains.
    Fixed(f64),
    /// Initialize with values dispersed around a center point.
    Dispersed {
        /// Center value.
        center: f64,
        /// Scale of dispersion.
        scale: f64,
    },
}
