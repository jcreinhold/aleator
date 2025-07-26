//! Configuration for Hamiltonian Monte Carlo.

use crate::inference::InferenceError;

/// Configuration for the HMC sampler.
#[derive(Clone, Debug)]
pub struct HMCConfig {
    /// Step size for leapfrog integration.
    pub step_size: f64,
    /// Number of leapfrog steps per proposal.
    pub num_leapfrog_steps: usize,
    /// Mass matrix specification.
    pub mass_matrix_type: MassMatrixType,
    /// Whether to adapt the mass matrix during warmup.
    pub adapt_mass_matrix: bool,
    /// Whether to adapt the step size during warmup.
    pub adapt_step_size: bool,
    /// Target acceptance rate for step size adaptation.
    pub target_accept_rate: f64,
    /// Maximum allowed energy divergence before declaring a divergent transition.
    /// Default is 1000.0, which catches extreme divergences while allowing
    /// normal fluctuations in energy due to discretization error.
    pub max_energy_divergence: f64,
}

/// Type of mass matrix to use.
#[derive(Clone, Debug)]
pub enum MassMatrixType {
    /// Identity mass matrix (default).
    Identity,
    /// Diagonal mass matrix with specified values.
    Diagonal(Vec<f64>),
    /// Dense mass matrix with specified covariance.
    Dense(Vec<Vec<f64>>),
}

impl Default for HMCConfig {
    fn default() -> Self {
        Self {
            step_size: 0.1,
            num_leapfrog_steps: 10,
            mass_matrix_type: MassMatrixType::Identity,
            adapt_mass_matrix: true,
            adapt_step_size: true,
            target_accept_rate: 0.65,
            max_energy_divergence: 1000.0,
        }
    }
}

impl HMCConfig {
    /// Create a new HMC configuration with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the step size.
    #[must_use]
    pub const fn step_size(mut self, step_size: f64) -> Self {
        self.step_size = step_size;
        self
    }

    /// Set the number of leapfrog steps.
    #[must_use]
    pub const fn num_leapfrog_steps(mut self, steps: usize) -> Self {
        self.num_leapfrog_steps = steps;
        self
    }

    /// Use an identity mass matrix.
    #[must_use]
    pub fn identity_mass_matrix(mut self) -> Self {
        self.mass_matrix_type = MassMatrixType::Identity;
        self
    }

    /// Use a diagonal mass matrix.
    #[must_use]
    pub fn diagonal_mass_matrix(mut self, values: Vec<f64>) -> Self {
        self.mass_matrix_type = MassMatrixType::Diagonal(values);
        self
    }

    /// Use a dense mass matrix.
    #[must_use]
    pub fn dense_mass_matrix(mut self, covariance: Vec<Vec<f64>>) -> Self {
        self.mass_matrix_type = MassMatrixType::Dense(covariance);
        self
    }

    /// Enable or disable mass matrix adaptation.
    #[must_use]
    pub const fn adapt_mass_matrix(mut self, adapt: bool) -> Self {
        self.adapt_mass_matrix = adapt;
        self
    }

    /// Enable or disable step size adaptation.
    #[must_use]
    pub const fn adapt_step_size(mut self, adapt: bool) -> Self {
        self.adapt_step_size = adapt;
        self
    }

    /// Set the target acceptance rate for adaptation.
    #[must_use]
    pub const fn target_accept_rate(mut self, rate: f64) -> Self {
        self.target_accept_rate = rate;
        self
    }

    /// Set the maximum allowed energy divergence.
    #[must_use]
    pub const fn max_energy_divergence(mut self, max_divergence: f64) -> Self {
        self.max_energy_divergence = max_divergence;
        self
    }

    /// Validate the configuration.
    ///
    /// # Errors
    ///
    /// Returns error if configuration parameters are invalid.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.step_size <= 0.0 {
            return Err(InferenceError::Configuration(format!(
                "Step size must be positive, got {}",
                self.step_size
            )));
        }

        if self.num_leapfrog_steps == 0 {
            return Err(InferenceError::Configuration(
                "Number of leapfrog steps must be at least 1".to_string(),
            ));
        }

        if self.target_accept_rate <= 0.0 || self.target_accept_rate >= 1.0 {
            return Err(InferenceError::Configuration(format!(
                "Target acceptance rate must be in (0, 1), got {}",
                self.target_accept_rate
            )));
        }

        if self.max_energy_divergence <= 0.0 || !self.max_energy_divergence.is_finite() {
            return Err(InferenceError::Configuration(format!(
                "Maximum energy divergence must be positive and finite, got {}",
                self.max_energy_divergence
            )));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = HMCConfig::default();
        assert!((config.step_size - 0.1).abs() < f64::EPSILON);
        assert_eq!(config.num_leapfrog_steps, 10);
        assert!(matches!(config.mass_matrix_type, MassMatrixType::Identity));
        assert!(config.adapt_mass_matrix);
        assert!(config.adapt_step_size);
        assert!((config.target_accept_rate - 0.65).abs() < f64::EPSILON);
        assert!((config.max_energy_divergence - 1000.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_config_builder() {
        let config = HMCConfig::new()
            .step_size(0.05)
            .num_leapfrog_steps(20)
            .diagonal_mass_matrix(vec![1.0, 2.0])
            .adapt_mass_matrix(false)
            .target_accept_rate(0.8);

        assert!((config.step_size - 0.05).abs() < f64::EPSILON);
        assert_eq!(config.num_leapfrog_steps, 20);
        assert!(matches!(config.mass_matrix_type, MassMatrixType::Diagonal(_)));
        assert!(!config.adapt_mass_matrix);
        assert!((config.target_accept_rate - 0.8).abs() < f64::EPSILON);
    }

    #[test]
    fn test_config_validation() {
        // Valid config
        let config = HMCConfig::default();
        assert!(config.validate().is_ok());

        // Invalid step size
        let config = HMCConfig::new().step_size(0.0);
        assert!(config.validate().is_err());

        let config = HMCConfig::new().step_size(-0.1);
        assert!(config.validate().is_err());

        // Invalid num steps
        let config = HMCConfig::new().num_leapfrog_steps(0);
        assert!(config.validate().is_err());

        // Invalid acceptance rate
        let config = HMCConfig::new().target_accept_rate(0.0);
        assert!(config.validate().is_err());

        let config = HMCConfig::new().target_accept_rate(1.0);
        assert!(config.validate().is_err());
    }
}
