//! Configuration for adaptive MCMC algorithms.
//!
//! This module provides configuration options for various adaptive MCMC methods,
//! allowing users to tune parameters for their specific problems.

use crate::api::error::InferenceError;

/// Configuration for the Robust Adaptive Metropolis (RAM) algorithm.
///
/// RAM adapts both the scale and shape of the proposal distribution
/// based on the history of accepted/rejected proposals.
///
/// # Example
///
/// ```
/// use aleator_mcmc::RAMConfig;
///
/// // Use defaults for standard problems
/// let config = RAMConfig::default();
///
/// // Or customize for specific problem types
/// let config = RAMConfig::builder()
///     .target_acceptance(0.44)  // Higher for correlated problems
///     .gamma(0.6)               // More conservative adaptation
///     .build();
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
}

impl Default for RAMConfig {
    fn default() -> Self {
        Self {
            target_acceptance: 0.234,   // Roberts-Gelman-Gilks optimal
            gamma: 2.0 / 3.0,           // Standard RAM choice
            max_adaptation: 0.3,        // Conservative stability bound
            initial_scale_factor: 2.38, // Optimal for Gaussian (gets divided by √d)
        }
    }
}

impl RAMConfig {
    /// Create a new builder for RAM configuration.
    pub fn builder() -> RAMConfigBuilder {
        RAMConfigBuilder::default()
    }

    /// Validate the configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns `InferenceError::Configuration` if:
    /// - Target acceptance rate is not in [0, 1]
    /// - Gamma is not in (0.5, 1]
    /// - Max adaptation is not in (0, 1]
    /// - Initial scale factor is not positive
    pub fn validate(&self) -> Result<(), InferenceError> {
        if !(0.0..=1.0).contains(&self.target_acceptance) {
            return Err(InferenceError::Configuration(
                "Target acceptance rate must be in [0, 1]".into(),
            ));
        }

        if !(0.5..=1.0).contains(&self.gamma) {
            return Err(InferenceError::Configuration(
                "Gamma must be in (0.5, 1] for convergence".into(),
            ));
        }

        if !(0.0..=1.0).contains(&self.max_adaptation) {
            return Err(InferenceError::Configuration("Max adaptation must be in (0, 1]".into()));
        }

        if self.initial_scale_factor <= 0.0 {
            return Err(InferenceError::Configuration(
                "Initial scale factor must be positive".into(),
            ));
        }

        Ok(())
    }
}

/// Builder for RAM configuration.
#[derive(Debug, Clone, Default)]
pub struct RAMConfigBuilder {
    config: RAMConfig,
}

impl RAMConfigBuilder {
    /// Set the target acceptance rate.
    #[must_use]
    pub const fn target_acceptance(mut self, rate: f64) -> Self {
        self.config.target_acceptance = rate;
        self
    }

    /// Set the step size decay exponent.
    #[must_use]
    pub const fn gamma(mut self, gamma: f64) -> Self {
        self.config.gamma = gamma;
        self
    }

    /// Set the maximum adaptation factor.
    #[must_use]
    pub const fn max_adaptation(mut self, max_adapt: f64) -> Self {
        self.config.max_adaptation = max_adapt;
        self
    }

    /// Set the initial scale factor.
    #[must_use]
    pub const fn initial_scale_factor(mut self, scale: f64) -> Self {
        self.config.initial_scale_factor = scale;
        self
    }

    /// Build the configuration, validating all parameters.
    ///
    /// # Errors
    ///
    /// Returns `InferenceError::Configuration` if any parameter validation fails.
    /// See [`RAMConfig::validate`] for specific validation rules.
    pub fn build(self) -> Result<RAMConfig, InferenceError> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Adaptive MCMC mode selection.
///
/// This enum allows users to choose between different adaptive strategies
/// or disable adaptation entirely.
#[derive(Debug, Clone)]
#[allow(clippy::upper_case_acronyms)] // RAM is a well-known algorithm name (Robust Adaptive Metropolis)
pub enum AdaptiveMode {
    /// No adaptation - fixed proposal distribution.
    None,

    /// Robust Adaptive Metropolis (RAM) with optional configuration.
    ///
    /// If None, uses default RAM parameters.
    RAM(Option<RAMConfig>),
    // Future variants could include:
    // StandardAM,      // Standard Adaptive Metropolis
    // DRAM,           // Delayed Rejection Adaptive Metropolis
    // ASWAM,          // Adaptive Scaling Within Adaptive Metropolis
}

impl Default for AdaptiveMode {
    fn default() -> Self {
        Self::None
    }
}

impl AdaptiveMode {
    /// Check if adaptation is enabled.
    pub const fn is_adaptive(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Get RAM configuration if using RAM mode.
    pub const fn ram_config(&self) -> Option<&RAMConfig> {
        match self {
            Self::RAM(config) => config.as_ref(),
            Self::None => None,
        }
    }
}
