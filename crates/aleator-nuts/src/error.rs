//! Error types for NUTS sampling.
//!
//! This module provides comprehensive error handling for NUTS sampling,
//! integrating with aleator's existing error handling patterns while
//! providing NUTS-specific error types for detailed diagnostics.

use aleator_autodiff::AutodiffError;
use aleator_linalg::LinalgError;
use aleator_mcmc::InferenceError;
use thiserror::Error;

/// Errors specific to NUTS sampling
#[derive(Error, Debug, Clone)]
pub enum NutsError {
    /// Error from autodiff system during gradient computation
    #[error("Autodiff error: {0}")]
    AutodiffError(String),

    /// Error from inference system during MCMC operations
    #[error("Inference error: {0}")]
    InferenceError(String),

    /// Divergent transition detected during sampling
    ///
    /// This occurs when the energy error exceeds the threshold, indicating
    /// numerical instability in the Hamiltonian dynamics simulation.
    #[error(
        "Divergent transition: initial energy {initial_energy:.6}, final energy {final_energy:.6}, delta {delta:.6}"
    )]
    Divergent {
        /// Energy at the start of the trajectory
        initial_energy: f64,
        /// Energy at the end of the trajectory
        final_energy: f64,
        /// Energy difference (should be small for good integration)
        delta: f64,
    },

    /// Maximum tree depth exceeded during trajectory building
    ///
    /// This can indicate that the step size is too small or the posterior
    /// geometry is challenging. Consider increasing `max_tree_depth` or
    /// reparameterizing the model.
    #[error("Maximum tree depth {max_depth} exceeded")]
    MaxTreeDepthExceeded {
        /// The maximum tree depth that was exceeded
        max_depth: usize,
    },

    /// Numerical instability detected during integration
    ///
    /// This covers various numerical issues like non-finite values,
    /// matrix singularities, or other mathematical problems.
    #[error("Numerical instability: {message}")]
    NumericalInstability {
        /// Description of the numerical issue
        message: String,
    },

    /// Dimension mismatch between expected and provided parameters
    #[error("Dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch {
        /// Expected parameter dimension
        expected: usize,
        /// Actual parameter dimension provided
        got: usize,
    },

    /// Mass matrix is singular (not invertible)
    ///
    /// This typically occurs when the covariance estimate during adaptation
    /// becomes singular. Consider increasing regularization or using a
    /// diagonal mass matrix.
    #[error("Singular mass matrix (not invertible)")]
    SingularMassMatrix,

    /// Invalid step size specified
    #[error("Invalid step size: {step_size} (must be positive and finite)")]
    InvalidStepSize {
        /// The invalid step size value
        step_size: f64,
    },

    /// Failed to initialize Hamiltonian state
    #[error("Failed to initialize Hamiltonian state: {message}")]
    InitializationError {
        /// Description of the initialization failure
        message: String,
    },

    /// Error during adaptation phase
    ///
    /// This covers failures in step size adaptation, mass matrix estimation,
    /// or other adaptation-related issues.
    #[error("Adaptation failed: {message}")]
    AdaptationError {
        /// Description of the adaptation failure
        message: String,
    },

    /// Invalid configuration parameters
    #[error("Invalid configuration: {message}")]
    InvalidConfiguration {
        /// Description of the configuration issue
        message: String,
    },

    /// Tree building failed due to invalid state
    #[error("Tree building failed: {message}")]
    TreeBuildingError {
        /// Description of the tree building failure
        message: String,
    },

    /// Sampling failed due to model evaluation error
    #[error("Model evaluation failed: {message}")]
    ModelEvaluationError {
        /// Description of the model evaluation failure
        message: String,
    },

    /// Divergence recovery failed after multiple attempts
    #[error("Divergence recovery failed after attempting smaller step sizes")]
    DivergenceRecoveryFailed,

    /// No valid initial position found during smart initialization
    #[error("No valid initial position found during initialization")]
    NoValidInitialPosition,
}

/// Result type for NUTS operations
pub type NutsResult<T> = Result<T, NutsError>;

impl From<InferenceError> for NutsError {
    fn from(error: InferenceError) -> Self {
        Self::InferenceError(error.to_string())
    }
}

impl NutsError {
    /// Check if this error indicates a divergent transition
    pub const fn is_divergent(&self) -> bool {
        matches!(self, Self::Divergent { .. })
    }

    /// Check if this error indicates a numerical issue
    pub const fn is_numerical_instability(&self) -> bool {
        matches!(
            self,
            Self::NumericalInstability { .. } | Self::SingularMassMatrix | Self::Divergent { .. }
        )
    }

    /// Check if this error indicates a configuration issue
    pub const fn is_configuration_error(&self) -> bool {
        matches!(
            self,
            Self::InvalidConfiguration { .. } | Self::InvalidStepSize { .. } | Self::DimensionMismatch { .. }
        )
    }

    /// Get a user-friendly suggestion for resolving this error
    pub const fn suggestion(&self) -> &'static str {
        match self {
            Self::Divergent { .. } => {
                "Try increasing target_accept_prob (e.g., 0.9), decreasing step size, or reparameterizing the model"
            }
            Self::MaxTreeDepthExceeded { .. } => {
                "Try increasing max_tree_depth, increasing step size, or reparameterizing the model"
            }
            Self::SingularMassMatrix => {
                "Try using diagonal mass matrix, increasing regularization, or providing better initial values"
            }
            Self::InvalidStepSize { .. } => "Provide a positive, finite step size value",
            Self::DimensionMismatch { .. } => "Ensure parameter vectors have consistent dimensions",
            Self::NumericalInstability { .. } => {
                "Check model implementation for numerical issues, consider reparameterization"
            }
            Self::InitializationError { .. } => "Check initial parameter values and model implementation",
            Self::AdaptationError { .. } => "Try increasing warmup iterations or adjusting adaptation parameters",
            Self::InvalidConfiguration { .. } => "Check configuration parameters for valid ranges",
            Self::TreeBuildingError { .. } => "Model may have challenging geometry, try different parameterization",
            Self::ModelEvaluationError { .. } => "Check model implementation for mathematical errors",
            Self::AutodiffError(_) => "Check model implementation for mathematical domain errors",
            Self::InferenceError(_) => "Check MCMC configuration and model implementation",
            Self::DivergenceRecoveryFailed => {
                "Model has severe numerical issues; try reparameterization or different priors"
            }
            Self::NoValidInitialPosition => {
                "All initial positions failed evaluation; check model implementation and initial values"
            }
        }
    }
}

impl From<AutodiffError> for NutsError {
    fn from(err: AutodiffError) -> Self {
        Self::AutodiffError(err.to_string())
    }
}

impl From<LinalgError> for NutsError {
    fn from(err: LinalgError) -> Self {
        Self::InferenceError(format!("Linear algebra error: {err}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_classification() {
        let divergent = NutsError::Divergent {
            initial_energy: 10.0,
            final_energy: 20.0,
            delta: 10.0,
        };
        assert!(divergent.is_divergent());
        assert!(divergent.is_numerical_instability());
        assert!(!divergent.is_configuration_error());

        let config_error = NutsError::InvalidStepSize { step_size: -1.0 };
        assert!(!config_error.is_divergent());
        assert!(!config_error.is_numerical_instability());
        assert!(config_error.is_configuration_error());
    }

    #[test]
    fn test_error_suggestions() {
        let divergent = NutsError::Divergent {
            initial_energy: 0.0,
            final_energy: 1000.0,
            delta: 1000.0,
        };
        let suggestion = divergent.suggestion();
        assert!(suggestion.contains("target_accept_prob"));
    }

    #[test]
    fn test_error_display() {
        let error = NutsError::MaxTreeDepthExceeded { max_depth: 10 };
        let error_str = format!("{error}");
        assert!(error_str.contains("Maximum tree depth 10 exceeded"));
    }
}
