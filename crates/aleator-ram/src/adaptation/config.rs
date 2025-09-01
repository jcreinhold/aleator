//! Configuration for the Robust Adaptive Metropolis algorithm.

use crate::api::RAMError;

/// Configuration for the Robust Adaptive Metropolis (RAM) algorithm.
///
/// RAM adapts both the scale and shape of the proposal distribution
/// based on the history of accepted/rejected proposals.
///
/// # Example
///
/// ```ignore
/// use aleator_ram::adaptation::config::RAMConfig;
///
/// // Use defaults for standard problems
/// let config = RAMConfig::default();
///
/// // Or customize for specific problem types
/// let config = RAMConfig::builder()
///     .target_acceptance(0.44)  // Higher for correlated problems
///     .gamma(0.6)               // More conservative adaptation
///     .build()
///     .unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct RAMConfig {
    /// Target acceptance rate.
    ///
    /// - 0.234: Optimal for uncorrelated Gaussian targets (default)
    /// - 0.44: Better for moderately correlated problems
    /// - 0.574: Optimal for 1D random walk (extremely correlated)
    pub target_acceptance: f64,

    /// Step size decay exponent for adaptation sequence `η_n` = n^(-γ).
    ///
    /// Must be in (0.5, 1.0] for theoretical convergence.
    /// - 2/3 (0.667): Standard choice, good balance (default)
    /// - 0.5-0.6: More aggressive early adaptation
    /// - 0.8-1.0: More conservative, slower adaptation
    pub gamma: f64,

    /// Maximum adaptation factor to prevent numerical instability.
    ///
    /// Bounds the rank-1 update magnitude. Typical values:
    /// - 0.3: Conservative, very stable (default)
    /// - 0.5-0.6: More aggressive for difficult problems
    pub max_adaptation: f64,

    /// Initial scale factor for the proposal covariance.
    ///
    /// The initial covariance is scale² * `I_d`.
    /// - 2.38/√d: Theoretically optimal for Gaussian targets (default)
    /// - 0.5-1.0/√d: Better for constrained problems
    pub initial_scale_factor: f64,

    /// Number of warmup iterations for adaptation.
    pub warmup: usize,

    /// Number of samples to draw after warmup.
    pub samples: usize,

    /// Random seed for reproducibility.
    pub seed: Option<u64>,
}

impl Default for RAMConfig {
    fn default() -> Self {
        Self {
            target_acceptance: 0.234,   // Roberts-Gelman-Gilks optimal
            gamma: 2.0 / 3.0,           // Standard RAM choice
            max_adaptation: 0.3,        // Conservative stability bound
            initial_scale_factor: 2.38, // Optimal for Gaussian (gets divided by √d)
            warmup: 1000,
            samples: 2000,
            seed: None,
        }
    }
}

impl RAMConfig {
    /// Create a new configuration with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new builder for RAM configuration.
    pub fn builder() -> RAMConfigBuilder {
        RAMConfigBuilder::default()
    }

    /// Set the number of warmup iterations.
    pub fn with_warmup(mut self, warmup: usize) -> Self {
        self.warmup = warmup;
        self
    }

    /// Set the number of samples to draw.
    pub fn with_samples(mut self, samples: usize) -> Self {
        self.samples = samples;
        self
    }

    /// Set the target acceptance rate.
    pub fn with_target_acceptance(mut self, rate: f64) -> Self {
        self.target_acceptance = rate;
        self
    }

    /// Set the random seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Validate the configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns `RAMError::Configuration` if:
    /// - Target acceptance rate is not in [0, 1]
    /// - Gamma is not in (0.5, 1]
    /// - Max adaptation is not in (0, 1]
    /// - Initial scale factor is not positive
    pub fn validate(&self) -> Result<(), RAMError> {
        if !(0.0..=1.0).contains(&self.target_acceptance) {
            return Err(RAMError::Configuration(
                "Target acceptance rate must be in [0, 1]".into(),
            ));
        }

        if !(0.5..=1.0).contains(&self.gamma) {
            return Err(RAMError::Configuration(
                "Gamma must be in (0.5, 1] for convergence".into(),
            ));
        }

        if !(0.0..=1.0).contains(&self.max_adaptation) {
            return Err(RAMError::Configuration("Max adaptation must be in (0, 1]".into()));
        }

        if self.initial_scale_factor <= 0.0 {
            return Err(RAMError::Configuration("Initial scale factor must be positive".into()));
        }

        if self.warmup == 0 {
            return Err(RAMError::Configuration("Warmup must be at least 1 iteration".into()));
        }

        if self.samples == 0 {
            return Err(RAMError::Configuration("Must request at least 1 sample".into()));
        }

        Ok(())
    }
}

/// Builder for RAM configuration.
#[derive(Debug, Default)]
pub struct RAMConfigBuilder {
    target_acceptance: Option<f64>,
    gamma: Option<f64>,
    max_adaptation: Option<f64>,
    initial_scale_factor: Option<f64>,
    warmup: Option<usize>,
    samples: Option<usize>,
    seed: Option<u64>,
}

impl RAMConfigBuilder {
    /// Set the target acceptance rate.
    pub fn target_acceptance(mut self, rate: f64) -> Self {
        self.target_acceptance = Some(rate);
        self
    }

    /// Set the adaptation decay exponent.
    pub fn gamma(mut self, gamma: f64) -> Self {
        self.gamma = Some(gamma);
        self
    }

    /// Set the maximum adaptation factor.
    pub fn max_adaptation(mut self, max: f64) -> Self {
        self.max_adaptation = Some(max);
        self
    }

    /// Set the initial scale factor.
    pub fn initial_scale_factor(mut self, scale: f64) -> Self {
        self.initial_scale_factor = Some(scale);
        self
    }

    /// Set the number of warmup iterations.
    pub fn warmup(mut self, warmup: usize) -> Self {
        self.warmup = Some(warmup);
        self
    }

    /// Set the number of samples to draw.
    pub fn samples(mut self, samples: usize) -> Self {
        self.samples = Some(samples);
        self
    }

    /// Set the random seed.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Build the configuration, using defaults for unspecified values.
    pub fn build(self) -> Result<RAMConfig, RAMError> {
        let config = RAMConfig {
            target_acceptance: self.target_acceptance.unwrap_or(0.234),
            gamma: self.gamma.unwrap_or(2.0 / 3.0),
            max_adaptation: self.max_adaptation.unwrap_or(0.3),
            initial_scale_factor: self.initial_scale_factor.unwrap_or(2.38),
            warmup: self.warmup.unwrap_or(1000),
            samples: self.samples.unwrap_or(2000),
            seed: self.seed,
        };
        config.validate()?;
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::float_cmp)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn test_ram_config_default() {
        let config = RAMConfig::default();
        assert_eq!(config.target_acceptance, 0.234);
        assert_eq!(config.gamma, 2.0 / 3.0);
        assert_eq!(config.max_adaptation, 0.3);
        assert_eq!(config.initial_scale_factor, 2.38);
        assert_eq!(config.warmup, 1000);
        assert_eq!(config.samples, 2000);
        assert_eq!(config.seed, None);
    }

    #[test]
    fn test_ram_config_new() {
        let config = RAMConfig::new();
        assert_eq!(config.target_acceptance, 0.234);
    }

    #[test]
    fn test_ram_config_with_methods() {
        let config = RAMConfig::new()
            .with_warmup(500)
            .with_samples(1000)
            .with_target_acceptance(0.44)
            .with_seed(42);

        assert_eq!(config.warmup, 500);
        assert_eq!(config.samples, 1000);
        assert_eq!(config.target_acceptance, 0.44);
        assert_eq!(config.seed, Some(42));
    }

    #[test]
    fn test_ram_config_validate_valid() {
        let config = RAMConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn test_ram_config_validate_invalid_target_acceptance() {
        let mut config = RAMConfig::default();

        // Too low
        config.target_acceptance = -0.1;
        assert!(config.validate().is_err());

        // Too high
        config.target_acceptance = 1.1;
        assert!(config.validate().is_err());

        // Boundary values should be ok
        config.target_acceptance = 0.0;
        assert!(config.validate().is_ok());

        config.target_acceptance = 1.0;
        assert!(config.validate().is_ok());
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn test_ram_config_validate_invalid_gamma() {
        let mut config = RAMConfig::default();

        // Too low
        config.gamma = 0.4;
        let err = config.validate().unwrap_err();
        if let RAMError::Configuration(msg) = err {
            assert!(msg.contains("Gamma"));
        } else {
            panic!("Expected Configuration error");
        }

        // Just at boundary
        config.gamma = 0.5;
        assert!(config.validate().is_ok());

        config.gamma = 1.0;
        assert!(config.validate().is_ok());

        // Too high
        config.gamma = 1.1;
        assert!(config.validate().is_err());
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn test_ram_config_validate_invalid_max_adaptation() {
        let mut config = RAMConfig::default();

        // Negative
        config.max_adaptation = -0.1;
        assert!(config.validate().is_err());

        // Zero should be ok (edge case)
        config.max_adaptation = 0.0;
        assert!(config.validate().is_ok());

        // Too high
        config.max_adaptation = 1.1;
        assert!(config.validate().is_err());
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn test_ram_config_validate_invalid_scale() {
        let mut config = RAMConfig::default();

        // Zero
        config.initial_scale_factor = 0.0;
        let err = config.validate().unwrap_err();
        if let RAMError::Configuration(msg) = err {
            assert!(msg.contains("scale"));
        } else {
            panic!("Expected Configuration error");
        }

        // Negative
        config.initial_scale_factor = -1.0;
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_ram_config_validate_invalid_warmup() {
        let config = RAMConfig {
            warmup: 0,
            ..Default::default()
        };
        let err = config.validate().unwrap_err();
        if let RAMError::Configuration(msg) = err {
            assert!(msg.contains("Warmup"));
        } else {
            panic!("Expected Configuration error");
        }
    }

    #[test]
    fn test_ram_config_validate_invalid_samples() {
        let config = RAMConfig {
            samples: 0,
            ..Default::default()
        };
        let err = config.validate().unwrap_err();
        if let RAMError::Configuration(msg) = err {
            assert!(msg.contains("sample"));
        } else {
            panic!("Expected Configuration error");
        }
    }

    #[test]
    fn test_ram_config_builder() {
        let config = RAMConfig::builder()
            .target_acceptance(0.44)
            .gamma(0.6)
            .max_adaptation(0.5)
            .initial_scale_factor(1.5)
            .warmup(2000)
            .samples(5000)
            .seed(123)
            .build()
            .unwrap();

        assert_eq!(config.target_acceptance, 0.44);
        assert_eq!(config.gamma, 0.6);
        assert_eq!(config.max_adaptation, 0.5);
        assert_eq!(config.initial_scale_factor, 1.5);
        assert_eq!(config.warmup, 2000);
        assert_eq!(config.samples, 5000);
        assert_eq!(config.seed, Some(123));
    }

    #[test]
    fn test_ram_config_builder_defaults() {
        let config = RAMConfig::builder().build().unwrap();
        assert_eq!(config.target_acceptance, 0.234);
        assert_eq!(config.gamma, 2.0 / 3.0);
        assert_eq!(config.max_adaptation, 0.3);
    }

    #[test]
    fn test_ram_config_builder_invalid() {
        // Invalid gamma
        let result = RAMConfig::builder()
            .gamma(0.3) // Too low
            .build();
        assert!(result.is_err());

        // Invalid target acceptance
        let result = RAMConfig::builder()
            .target_acceptance(1.5) // Too high
            .build();
        assert!(result.is_err());
    }

    #[test]
    fn test_ram_config_clone() {
        let config1 = RAMConfig::new().with_warmup(500).with_seed(42);
        let config2 = config1.clone();

        assert_eq!(config1.warmup, config2.warmup);
        assert_eq!(config1.seed, config2.seed);
    }
}
