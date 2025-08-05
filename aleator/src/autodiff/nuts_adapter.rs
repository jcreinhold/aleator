//! NUTS adapter for invisible autodiff system.
//!
//! This module provides integration between the invisible autodiff system
//! and NUTS sampling, enabling efficient gradient computation for HMC/NUTS.

use std::sync::Arc;

use crate::autodiff::error::AutodiffError;
use crate::autodiff::invisible::{GradientContext, GradientEngine};
use aleator_core::Program;

/// High-performance gradient function for NUTS using invisible autodiff.
///
/// This adapter provides the interface NUTS expects while using the new
/// invisible autodiff system underneath for maximum performance.
pub struct InvisibleNutsAdapter<P> {
    /// The gradient engine
    engine: Arc<GradientEngine>,
    /// The program to differentiate
    program: P,
    /// Number of parameters expected
    num_params: usize,
}

impl<P> InvisibleNutsAdapter<P>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    /// Create a new NUTS adapter for invisible autodiff.
    ///
    /// # Arguments
    /// * `program` - The probabilistic program to differentiate
    /// * `num_params` - Expected number of parameters
    ///
    /// # Returns
    /// New NUTS adapter using invisible autodiff
    pub fn new(program: P, num_params: usize) -> Self {
        let engine = Arc::new(GradientEngine::new());
        Self {
            engine,
            program,
            num_params,
        }
    }

    /// Compute log probability and gradient at given parameters.
    ///
    /// This is the main method NUTS calls for Hamiltonian dynamics.
    /// Uses invisible autodiff for maximum performance.
    ///
    /// # Arguments
    /// * `params` - Parameter values to evaluate at
    ///
    /// # Returns
    /// Tuple of (`log_probability`, `gradient_vector`)
    ///
    /// # Errors
    /// Returns error if evaluation fails or parameter count mismatches
    pub fn evaluate(&self, params: &[f64]) -> Result<(f64, Vec<f64>), AutodiffError> {
        if params.len() != self.num_params {
            return Err(AutodiffError::InvalidInput {
                message: format!("Expected {} parameters, got {}", self.num_params, params.len()),
            });
        }

        // Create gradient context
        let mut ctx = self.engine.create_context::<P>();
        ctx.set_params(params);

        // Execute program
        let _result = self.program.run(&mut ctx).map_err(|e| AutodiffError::InvalidInput {
            message: format!("Program execution failed: {e:?}"),
        })?;

        // Complete tracing to trigger compilation if needed
        ctx.complete_tracing().map_err(|e| AutodiffError::InvalidInput {
            message: format!("Tracing completion failed: {e:?}"),
        })?;

        // Get log probability and gradient
        let mut gradient = vec![0.0; self.num_params];
        let log_prob = ctx.get_log_prob_and_gradient(&mut gradient);

        // Validate result
        if !log_prob.is_finite() {
            return Err(AutodiffError::InvalidInput {
                message: format!("Non-finite log probability: {log_prob}"),
            });
        }

        for (i, &grad) in gradient.iter().enumerate() {
            if !grad.is_finite() {
                return Err(AutodiffError::InvalidInput {
                    message: format!("Non-finite gradient at parameter {i}: {grad}"),
                });
            }
        }

        // NUTS expects negative log probability (potential energy)
        // Our system computes log probability, so we negate it
        let potential_energy = -log_prob;
        let negative_gradient: Vec<f64> = gradient.iter().map(|&g| -g).collect();

        Ok((potential_energy, negative_gradient))
    }

    /// Get the number of parameters this adapter expects.
    pub const fn num_params(&self) -> usize {
        self.num_params
    }

    /// Check if the adapter is using compiled mode.
    pub fn is_compiled(&self) -> bool {
        // Create a temporary context to check compilation status
        let ctx = self.engine.create_context::<P>();
        !ctx.is_tape_based()
    }

    /// Get performance metadata about the gradient computation.
    pub fn metadata(&self) -> NutsAdapterMetadata {
        NutsAdapterMetadata {
            is_compiled: self.is_compiled(),
            num_params: self.num_params,
            engine_config: self.engine.config().clone(),
        }
    }
}

/// Metadata about the NUTS adapter performance characteristics.
///
/// Useful for diagnostics and performance tuning.
#[derive(Clone, Debug)]
pub struct NutsAdapterMetadata {
    /// Whether the gradient computation is compiled
    pub is_compiled: bool,
    /// Number of parameters
    pub num_params: usize,
    /// Engine configuration
    pub engine_config: crate::autodiff::invisible::EngineConfig,
}

/// Create a NUTS adapter for invisible autodiff.
///
/// Convenience function for creating adapters with sensible defaults.
///
/// # Arguments
/// * `program` - The probabilistic program to differentiate
/// * `num_params` - Expected number of parameters
///
/// # Returns
/// New NUTS adapter ready for use
///
/// # Examples
///
/// ```rust
/// use aleator::autodiff::nuts_adapter::create_nuts_adapter;
/// use aleator_core::{Context, ContextError, distributions::normal};
///
/// // Define a simple model (will need to implement Program trait)
/// struct SimpleModel;
///
/// impl aleator_core::Program<aleator::autodiff::invisible::GradientContext> for SimpleModel {
///     fn run(&self, ctx: &mut aleator::autodiff::invisible::GradientContext) -> Result<f64, ContextError> {
///         let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
///         ctx.observe("x", &normal(mu, 1.0), 2.0)?;
///         Ok(mu)
///     }
/// }
///
/// // Create NUTS adapter
/// let adapter = create_nuts_adapter(SimpleModel, 1);
///
/// // Use with NUTS sampler
/// let (potential_energy, gradient) = adapter.evaluate(&[0.5]).unwrap();
/// ```
pub fn create_nuts_adapter<P>(program: P, num_params: usize) -> InvisibleNutsAdapter<P>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    InvisibleNutsAdapter::new(program, num_params)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)] // Safe in tests with known array sizes
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_core::{Context, distributions::normal};
    use approx::assert_relative_ne;

    #[derive(Clone)]
    struct SimpleModel;

    impl Program<GradientContext> for SimpleModel {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, aleator_core::ContextError> {
            let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
            ctx.observe("x", &normal(mu, 1.0), 2.0)?;
            Ok(mu)
        }
    }

    #[test]
    fn test_nuts_adapter_creation() {
        let adapter = create_nuts_adapter(SimpleModel, 1);
        assert_eq!(adapter.num_params(), 1);
    }

    #[test]
    fn test_nuts_adapter_evaluation() {
        let adapter = create_nuts_adapter(SimpleModel, 1);
        let (potential_energy, gradient) = adapter.evaluate(&[0.5]).unwrap();

        // Verify we get finite values
        assert!(potential_energy.is_finite());
        assert_eq!(gradient.len(), 1);
        assert!(gradient[0].is_finite());

        // For this model, gradient should be non-zero
        assert_relative_ne!(gradient[0], 0.0);
    }

    #[derive(Clone)]
    struct SingleParamModel;

    impl Program<GradientContext> for SingleParamModel {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, aleator_core::ContextError> {
            let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
            Ok(mu)
        }
    }

    #[derive(Clone)]
    struct MultiParamModel;

    impl Program<GradientContext> for MultiParamModel {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, aleator_core::ContextError> {
            let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
            let sigma = ctx.sample("sigma", &normal(1.0, 0.5))?;
            ctx.observe("x", &normal(mu, sigma.abs()), 2.0)?;
            Ok(mu + sigma)
        }
    }

    #[test]
    fn test_nuts_adapter_parameter_validation() {
        let adapter = create_nuts_adapter(SingleParamModel, 2); // Expect 2 params

        // Should fail with wrong number of parameters
        let result = adapter.evaluate(&[0.5]); // Only provide 1 param
        assert!(result.is_err());
    }

    #[test]
    fn test_nuts_adapter_metadata() {
        let adapter = create_nuts_adapter(SingleParamModel, 1);
        let metadata = adapter.metadata();

        assert_eq!(metadata.num_params, 1);
        // Initially might not be compiled until first run
    }

    #[test]
    fn test_multiparameter_model() {
        let adapter = create_nuts_adapter(MultiParamModel, 2);
        let (potential_energy, gradient) = adapter.evaluate(&[0.5, 1.0]).unwrap();

        assert!(potential_energy.is_finite());
        assert_eq!(gradient.len(), 2);
        assert!(gradient[0].is_finite());
        assert!(gradient[1].is_finite());
    }
}
