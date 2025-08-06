//! NUTS integration for automatic differentiation.
//!
//! This module provides the bridge between the autodiff system
//! and NUTS sampling. It implements the `LogProbabilityModel` trait
//! that NUTS expects, using the high-performance trace-compile-execute
//! autodiff engine.

use crate::autodiff::{GradientContext, GradientEngine};
use crate::metropolis_hastings::linalg::ParameterVector;
use crate::nuts::error::{NutsError, NutsResult};
use crate::nuts::hamiltonian::LogProbabilityModel;
use aleator_core::{ContextError, Program};
use std::marker::PhantomData;
use std::sync::Arc;

/// Adapter that implements `LogProbabilityModel` for NUTS using autodiff.
///
/// This provides seamless integration between the autodiff system and NUTS
/// sampling, enabling high-performance gradient computation with regular
/// f64 values (no Variable wrapper types).
///
/// # Transform Handling
///
/// When sampling from constrained distributions (e.g., Gamma, Beta), NUTS works
/// in unconstrained space while the model sees constrained values:
/// - NUTS provides unconstrained parameters
/// - The adapter automatically applies the appropriate transform
/// - The model receives constrained values
/// - Samples returned to the user are in the constrained space
#[derive(Clone)]
pub struct InvisibleAutodiffAdapter<P> {
    /// The probabilistic program
    program: P,
    /// Number of parameters
    num_params: usize,
    /// Gradient computation engine
    engine: Arc<GradientEngine>,
    /// Phantom data for the Program type
    _phantom: PhantomData<P>,
}

impl<P> InvisibleAutodiffAdapter<P>
where
    P: Program<GradientContext, Output = f64> + Clone + Send + Sync + 'static,
{
    /// Create a new autodiff adapter for NUTS.
    ///
    /// # Arguments
    /// * `program` - The probabilistic program to differentiate
    /// * `num_params` - Expected number of parameters
    ///
    /// # Returns
    /// New adapter implementing `LogProbabilityModel`
    pub fn new(program: P, num_params: usize) -> Self {
        Self {
            program,
            num_params,
            engine: Arc::new(GradientEngine::new()),
            _phantom: PhantomData,
        }
    }
}

impl<P> LogProbabilityModel for InvisibleAutodiffAdapter<P>
where
    P: Program<GradientContext, Output = f64> + Clone + Send + Sync + 'static,
{
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, Vec<f64>)> {
        // Convert to slice
        let params = position.as_slice();

        // Create a context for this evaluation
        let mut ctx = self.engine.create_context::<P>();
        ctx.set_params(params);

        // Run the program
        match self.program.run(&mut ctx) {
            Ok(_) => {
                // Complete tracing if needed
                if let Err(e) = ctx.complete_tracing() {
                    return Err(NutsError::ModelEvaluationError {
                        message: format!("Failed to complete tracing: {e}"),
                    });
                }

                // Get log probability and gradient
                let mut gradient = vec![0.0; self.num_params];
                let log_prob = ctx.get_log_prob_and_gradient(&mut gradient);

                // Check for non-finite values
                if !log_prob.is_finite() {
                    return Err(NutsError::ModelEvaluationError {
                        message: format!(
                            "Non-finite log probability: {} - model likely has numerical issues",
                            if log_prob.is_nan() { "NaN" } else { "Infinity" }
                        ),
                    });
                }

                // Check gradients for non-finite values
                for (i, &grad) in gradient.iter().enumerate() {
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
                // The autodiff returns log prob directly
                Ok((log_prob, gradient))
            }
            Err(ContextError::Distribution(err)) => Err(NutsError::ModelEvaluationError {
                message: format!("Distribution error: {err}"),
            }),
            Err(e) => Err(NutsError::ModelEvaluationError {
                message: format!("Model evaluation failed: {e}"),
            }),
        }
    }

    fn dimension(&self) -> usize {
        self.num_params
    }
}

/// Create an autodiff adapter for NUTS sampling.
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
pub fn create_autodiff_adapter<P>(program: P, num_params: usize) -> InvisibleAutodiffAdapter<P>
where
    P: Program<GradientContext, Output = f64> + Clone + Send + Sync + 'static,
{
    InvisibleAutodiffAdapter::new(program, num_params)
}
