//! NUTS integration adapter for invisible autodiff.
//!
//! This module provides a bridge between the invisible autodiff system
//! and the existing NUTS sampling infrastructure. It implements the
//! `LogProbabilityModel` trait that NUTS expects, while using the
//! high-performance invisible autodiff engine underneath.

use crate::autodiff::error::AutodiffError;
use crate::autodiff::invisible::GradientContext;
use crate::autodiff::nuts_adapter::InvisibleNutsAdapter;
use crate::metropolis_hastings::linalg::ParameterVector;
use crate::nuts::error::{NutsError, NutsResult};
use crate::nuts::hamiltonian::LogProbabilityModel;
use aleator_core::Program;

/// Adapter that implements `LogProbabilityModel` for NUTS using invisible autodiff.
///
/// This adapter provides seamless integration between the invisible autodiff
/// system and NUTS sampling, enabling high-performance gradient computation
/// without requiring users to work with Variable types.
///
/// # Transform Handling
///
/// When sampling from constrained distributions (e.g., Gamma, Beta), NUTS works
/// in unconstrained space while the model sees constrained values:
/// - NUTS provides unconstrained parameters
/// - The adapter automatically applies the appropriate transform
/// - The model receives constrained values
/// - Samples returned to the user are in the constrained space
pub struct InvisibleAutodiffAdapter<P> {
    /// The underlying NUTS adapter
    adapter: InvisibleNutsAdapter<P>,
}

impl<P> InvisibleAutodiffAdapter<P>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    /// Create a new invisible autodiff adapter for NUTS.
    ///
    /// # Arguments
    /// * `program` - The probabilistic program to differentiate
    /// * `num_params` - Expected number of parameters
    ///
    /// # Returns
    /// New adapter implementing `LogProbabilityModel`
    pub fn new(program: P, num_params: usize) -> Self {
        let adapter = InvisibleNutsAdapter::new(program, num_params);
        Self { adapter }
    }

    /// Get performance metadata about the gradient computation.
    pub fn metadata(&self) -> crate::autodiff::nuts_adapter::NutsAdapterMetadata {
        self.adapter.metadata()
    }
}

impl<P> LogProbabilityModel for InvisibleAutodiffAdapter<P>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, Vec<f64>)> {
        // Convert to slice for the adapter
        let params = position.as_slice();

        // Call the invisible autodiff adapter with safe math
        match self.adapter.evaluate(params) {
            Ok((potential_energy, negative_gradient)) => {
                // Check for non-finite values before returning
                if !potential_energy.is_finite() {
                    return Err(NutsError::ModelEvaluationError {
                        message: format!(
                            "Non-finite potential energy: {} - model likely has numerical issues",
                            if potential_energy.is_nan() { "NaN" } else { "Infinity" }
                        ),
                    });
                }

                // Check gradients for non-finite values
                for (i, &grad) in negative_gradient.iter().enumerate() {
                    if !grad.is_finite() {
                        return Err(NutsError::ModelEvaluationError {
                            message: format!(
                                "Non-finite gradient at parameter {}: {} - check model conditioning",
                                i,
                                if grad.is_nan() { "NaN" } else { "Infinity" }
                            ),
                        });
                    }
                }

                // NUTS expects log probability and its gradient
                // The adapter returns negative log prob (potential energy) and negative gradient
                // So we need to negate both to get what NUTS expects
                let log_prob = -potential_energy;
                let gradient: Vec<f64> = negative_gradient.iter().map(|&g| -g).collect();
                Ok((log_prob, gradient))
            }
            Err(AutodiffError::NumericalInstability { message }) => {
                // Enhanced error from safe math operations
                tracing::warn!("Numerical instability: {}", message);
                Err(NutsError::ModelEvaluationError {
                    message: format!("Model evaluation failed: {message}"),
                })
            }
            Err(e) => {
                // Log other errors for debugging
                tracing::debug!("Autodiff error during NUTS evaluation: {:?}", e);
                Err(NutsError::ModelEvaluationError {
                    message: format!("Autodiff error: {e}"),
                })
            }
        }
    }

    fn dimension(&self) -> usize {
        self.adapter.num_params()
    }
}

/// Create an invisible autodiff adapter for NUTS sampling.
///
/// This is a convenience function that creates an adapter with the
/// `LogProbabilityModel` trait implementation needed by NUTS.
///
/// # Arguments
/// * `program` - The probabilistic program to differentiate
/// * `num_params` - Expected number of parameters
///
/// # Returns
/// New adapter ready for use with NUTS
///
/// # Examples
///
/// ```rust
/// use aleator::autodiff::invisible_nuts_adapter::create_invisible_autodiff_adapter;
/// use aleator::nuts::{NutsSampler, NutsConfig};
/// use aleator_core::{Context, ContextError, distributions::normal};
///
/// #[derive(Clone)]
/// struct SimpleModel;
///
/// impl aleator_core::Program<aleator::autodiff::invisible::GradientContext> for SimpleModel {
///     type Output = f64;
///
///     fn run(&self, ctx: &mut aleator::autodiff::invisible::GradientContext) -> Result<Self::Output, ContextError> {
///         let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
///         ctx.observe("x", &normal(mu, 1.0), 2.0)?;
///         Ok(mu)
///     }
/// }
///
/// // Create adapter for NUTS
/// let adapter = create_invisible_autodiff_adapter(SimpleModel, 1);
///
/// // Use with NUTS sampler
/// let config = NutsConfig::default();
/// let mut sampler = NutsSampler::new(1, config).unwrap();
/// ```
pub fn create_invisible_autodiff_adapter<P>(program: P, num_params: usize) -> InvisibleAutodiffAdapter<P>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    InvisibleAutodiffAdapter::new(program, num_params)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)] // Safe in tests with known array sizes
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::metropolis_hastings::linalg::ParameterVector;
    use aleator_core::{Context, distributions::normal};

    #[derive(Clone)]
    struct TestModel;

    impl Program<GradientContext> for TestModel {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, aleator_core::ContextError> {
            let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
            ctx.observe("x", &normal(mu, 1.0), 2.0)?;
            Ok(mu)
        }
    }

    #[test]
    fn test_invisible_autodiff_adapter() {
        let adapter = create_invisible_autodiff_adapter(TestModel, 1);
        let position = ParameterVector::from_slice(&[0.5]);

        let (log_prob, gradient) = adapter.log_prob_and_gradient(&position).unwrap();

        // Verify we get finite values
        assert!(log_prob.is_finite());
        assert_eq!(gradient.len(), 1);
        assert!(gradient[0].is_finite());
    }

    #[test]
    fn test_adapter_metadata() {
        let adapter = create_invisible_autodiff_adapter(TestModel, 1);
        let metadata = adapter.metadata();
        assert_eq!(metadata.num_params, 1);
    }
}
