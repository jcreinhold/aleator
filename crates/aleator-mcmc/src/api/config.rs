//! Configuration for MCMC sampling.

use super::error::MCMCError;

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
///     .with_step_size(0.5);  // Custom step size
/// ```
#[derive(Debug, Clone)]
pub struct MCMCConfig {
    /// Number of parallel chains to run.
    pub chains: usize,
    /// Number of warmup iterations per chain.
    pub warmup: usize,
    /// Number of samples to draw per chain (after warmup).
    pub samples: usize,
    /// Thinning factor (keep every nth sample).
    pub thin: usize,
    /// Random seed for reproducibility.
    pub seed: Option<u64>,
    /// Whether to compute convergence diagnostics.
    pub compute_diagnostics: bool,
    /// Method for initializing chain starting values.
    pub init_method: InitMethod,
    /// Base step size for Metropolis-Hastings proposals.
    pub step_size: Option<f64>,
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
            step_size: None, // Default to None, will use 1.0 if not specified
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

    /// Sets the base step size for proposals.
    #[must_use]
    pub fn with_step_size(mut self, step_size: f64) -> Self {
        self.step_size = Some(step_size);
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

    /// Get the step size if set.
    pub fn step_size(&self) -> Option<f64> {
        self.step_size
    }

    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the configuration is invalid.
    pub fn validate(&self) -> Result<(), MCMCError> {
        if self.chains == 0 {
            return Err(MCMCError::Configuration("chains must be > 0".into()));
        }
        if self.samples == 0 {
            return Err(MCMCError::Configuration("samples must be > 0".into()));
        }
        if self.thin == 0 {
            return Err(MCMCError::Configuration("thin must be > 0".into()));
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// Test default configuration
    #[test]
    fn test_default_config() {
        let config = MCMCConfig::default();
        assert_eq!(config.chains, 4);
        assert_eq!(config.warmup, 1000);
        assert_eq!(config.samples, 1000);
        assert_eq!(config.thin, 1);
        assert_eq!(config.seed, None);
        assert!(config.compute_diagnostics);
        assert_eq!(config.init_method, InitMethod::FromPrior);
        assert!(config.step_size.is_none());
    }

    /// Test builder methods
    #[test]
    fn test_config_builder() {
        let config = MCMCConfig::new()
            .with_chains(8)
            .with_warmup(500)
            .with_samples(2000)
            .with_thin(2)
            .with_seed(Some(42))
            .with_step_size(0.5);

        assert_eq!(config.chains, 8);
        assert_eq!(config.warmup, 500);
        assert_eq!(config.samples, 2000);
        assert_eq!(config.thin, 2);
        assert_eq!(config.seed, Some(42));
        assert_eq!(config.step_size(), Some(0.5));
    }

    /// Test initialization methods
    #[test]
    fn test_init_methods() {
        // Test init_from_prior
        let config = MCMCConfig::new().init_from_prior();
        assert_eq!(config.init_method, InitMethod::FromPrior);

        // Test init_at_value
        let config = MCMCConfig::new().init_at_value(0.5);
        assert_eq!(config.init_method, InitMethod::Fixed(0.5));

        // Test init_dispersed
        let config = MCMCConfig::new().init_dispersed(1.0, 0.1);
        assert_eq!(
            config.init_method,
            InitMethod::Dispersed {
                center: 1.0,
                scale: 0.1
            }
        );
    }

    /// Test configuration validation
    #[test]
    fn test_validation() {
        // Valid configuration
        let config = MCMCConfig::default();
        assert!(config.validate().is_ok());

        // Invalid chains
        let config = MCMCConfig {
            chains: 0,
            ..Default::default()
        };
        let result = config.validate();
        assert!(result.is_err());
        if let Err(MCMCError::Configuration(msg)) = result {
            assert!(msg.contains("chains"));
        } else {
            panic!("Expected Configuration error");
        }

        // Invalid samples
        let config = MCMCConfig {
            samples: 0,
            ..Default::default()
        };
        let result = config.validate();
        assert!(result.is_err());
        if let Err(MCMCError::Configuration(msg)) = result {
            assert!(msg.contains("samples"));
        } else {
            panic!("Expected Configuration error");
        }

        // Invalid thin
        let config = MCMCConfig {
            thin: 0,
            ..Default::default()
        };
        let result = config.validate();
        assert!(result.is_err());
        if let Err(MCMCError::Configuration(msg)) = result {
            assert!(msg.contains("thin"));
        } else {
            panic!("Expected Configuration error");
        }
    }

    /// Test `InitMethod` equality
    #[test]
    fn test_init_method_equality() {
        assert_eq!(InitMethod::FromPrior, InitMethod::FromPrior);
        assert_eq!(InitMethod::Fixed(0.5), InitMethod::Fixed(0.5));
        assert_ne!(InitMethod::Fixed(0.5), InitMethod::Fixed(0.6));
        assert_eq!(
            InitMethod::Dispersed {
                center: 1.0,
                scale: 0.1
            },
            InitMethod::Dispersed {
                center: 1.0,
                scale: 0.1
            }
        );
        assert_ne!(
            InitMethod::Dispersed {
                center: 1.0,
                scale: 0.1
            },
            InitMethod::Dispersed {
                center: 1.0,
                scale: 0.2
            }
        );
    }

    /// Test that `MCMCConfig` implements Clone
    #[test]
    fn test_config_clone() {
        let config1 = MCMCConfig::new().with_chains(2).with_samples(100);
        let config2 = config1.clone();
        assert_eq!(config1.chains, config2.chains);
        assert_eq!(config1.samples, config2.samples);
    }

    /// Test edge cases for numeric parameters
    #[test]
    fn test_edge_cases() {
        // Maximum values
        let config = MCMCConfig::new()
            .with_chains(usize::MAX)
            .with_warmup(usize::MAX)
            .with_samples(usize::MAX)
            .with_thin(usize::MAX);

        // Should still be valid (though impractical)
        assert!(config.validate().is_ok());
        assert_eq!(config.chains, usize::MAX);

        // Test step_size edge cases
        let config = MCMCConfig::new().with_step_size(f64::MIN_POSITIVE);
        assert_eq!(config.step_size(), Some(f64::MIN_POSITIVE));

        let config = MCMCConfig::new().with_step_size(f64::MAX);
        assert_eq!(config.step_size(), Some(f64::MAX));
    }

    /// Test const functions work in const context
    #[test]
    fn test_const_functions() {
        // Create a config using Default, then use const methods
        let base_config = MCMCConfig {
            chains: 1,
            warmup: 1,
            samples: 1,
            thin: 1,
            seed: None,
            compute_diagnostics: false,
            init_method: InitMethod::FromPrior,
            step_size: None,
        };

        // Now use const methods - these should work in const context
        const fn make_config(base: MCMCConfig) -> MCMCConfig {
            base.with_chains(2)
                .with_warmup(100)
                .with_samples(100)
                .with_thin(1)
                .with_seed(Some(42))
        }

        let config = make_config(base_config);
        assert_eq!(config.chains, 2);
        assert_eq!(config.warmup, 100);
        assert_eq!(config.samples, 100);
        assert_eq!(config.thin, 1);
        assert_eq!(config.seed, Some(42));
    }

    /// Test Debug implementation
    #[test]
    fn test_debug_impl() {
        let config = MCMCConfig::default();
        let debug_str = format!("{config:?}");
        assert!(debug_str.contains("MCMCConfig"));
        assert!(debug_str.contains("chains"));
        assert!(debug_str.contains("samples"));

        let init = InitMethod::Fixed(0.5);
        let debug_str = format!("{init:?}");
        assert!(debug_str.contains("Fixed"));
        assert!(debug_str.contains("0.5"));
    }
}
