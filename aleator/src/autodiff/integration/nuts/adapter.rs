//! NUTS adapter for the autodiff system.
//!
//! This module provides the bridge between the direct compiler and the NUTS sampler.

use std::sync::Arc;

use aleator_core::Program;

use crate::autodiff::GradientContext;
use crate::autodiff::compiler::{CompiledGradient, Compiler};
use crate::linalg::ParameterVector;
use crate::nuts::{LogProbabilityModel, NutsError, NutsResult};

/// Adapter that connects a probabilistic program to NUTS via autodiff.
///
/// This adapter handles:
/// - Tracing the program once to capture its structure
/// - Compiling to optimized machine code for fast gradient computation
/// - Providing the `LogProbabilityModel` interface required by NUTS
pub struct NUTSAutodiffAdapter<P: Program<GradientContext> + Clone + Send + Sync + 'static> {
    /// The probabilistic program to be sampled
    #[allow(dead_code)] // May be used in future for re-tracing
    program: P,
    /// Compiled gradient function
    compiled: Arc<CompiledGradient>,
    /// Parameter dimension
    dimension: usize,
}

impl<P: Program<GradientContext> + Clone + Send + Sync + 'static> NUTSAutodiffAdapter<P> {
    /// Create a new NUTS adapter for the given program.
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to sample from
    /// * `dimension` - Number of parameters in the model
    ///
    /// # Panics
    ///
    /// Panics if the program cannot be compiled (e.g., unsupported distributions)
    pub fn new(program: P, dimension: usize) -> Self {
        // Record the program to a graph
        #[allow(clippy::expect_used)] // Program compilation failure is unrecoverable
        let trace = super::program_recorder::record_program_to_graph(&program)
            .expect("Failed to trace program - check that all distributions are supported");

        // Verify dimension matches
        let actual_dimension = trace.num_parameters();
        if actual_dimension != dimension {
            tracing::warn!(
                "Dimension mismatch: expected {}, got {} from trace",
                dimension,
                actual_dimension
            );
        }

        // Compile the graph to machine code
        let mut compiler = Compiler::default();
        let compiled = compiler.compile(&trace).expect("Failed to compile graph");
        let compiled = Arc::new(compiled);

        Self {
            program,
            compiled,
            dimension: actual_dimension,
        }
    }
}

impl<P> LogProbabilityModel for NUTSAutodiffAdapter<P>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, ParameterVector)> {
        // Convert ParameterVector to slice for compiled function
        let params = position.as_slice();

        // Compute log probability and gradients using compiled function
        let (log_prob, gradients) = self.compiled.compute(params);

        // Check for numerical issues
        if !log_prob.is_finite() {
            return Err(NutsError::NumericalInstability {
                message: format!("Non-finite log probability: {log_prob}"),
            });
        }

        if gradients.iter().any(|&g| !g.is_finite()) {
            return Err(NutsError::NumericalInstability {
                message: "Non-finite gradient detected".to_string(),
            });
        }

        // Convert gradient vector to ParameterVector
        let gradient = ParameterVector::from_slice(&gradients);

        Ok((log_prob, gradient))
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
}

// The adapter is automatically Send + Sync when P is Send + Sync

/// Simplified adapter that doesn't expose the internals.
///
/// This is an alias for backward compatibility.
pub type InvisibleAutodiffAdapter<P> = NUTSAutodiffAdapter<P>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::api::distributions::normal;
    use crate::autodiff::api::values::Value;
    use aleator_core::ContextError;

    #[derive(Clone)]
    struct SimpleModel;

    impl Program<GradientContext> for SimpleModel {
        type Output = Value;

        fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
            let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
            // Now we can use mu directly as a Value (clone to avoid move)
            ctx.observe("x", &normal(mu.clone(), 1.0), 2.0)?;
            Ok(mu)
        }
    }

    #[test]
    #[ignore = "Implementation is incomplete"]
    fn test_nuts_adapter_creation() {
        let model = SimpleModel;
        let adapter = NUTSAutodiffAdapter::new(model, 1);
        assert_eq!(adapter.dimension(), 1);
    }
}
