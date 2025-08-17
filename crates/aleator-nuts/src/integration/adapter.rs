//! NUTS adapter for the autodiff system.
//!
//! This module provides the bridge between the direct compiler and the NUTS sampler.

use std::sync::Arc;

use aleator_core::Program;

use crate::{LogProbabilityModel, NutsError, NutsResult};
use aleator_autodiff::GradientContext;
use aleator_autodiff::compiler::{CompiledGradient, Compiler};
use aleator_linalg::ParameterVector;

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
        #[allow(clippy::expect_used)] // Compilation failure is unrecoverable during initialization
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

        tracing::trace!(
            params = ?params,
            dimension = self.dimension,
            "NUTS gradient computation: input parameters"
        );

        // Compute log probability and gradients using compiled function
        let (log_prob, gradients) = self.compiled.compute(params);

        tracing::debug!(
            log_prob = %log_prob,
            gradient_norm = %gradients.iter().map(|g| g * g).sum::<f64>().sqrt(),
            gradients = ?gradients,
            "NUTS gradient computation: raw results"
        );

        // Check for numerical issues
        if !log_prob.is_finite() {
            tracing::error!(
                log_prob = %log_prob,
                params = ?params,
                "Non-finite log probability detected"
            );
            return Err(NutsError::NumericalInstability {
                message: format!("Non-finite log probability: {log_prob}"),
            });
        }

        let non_finite_gradients: Vec<_> = gradients.iter().enumerate().filter(|&(_, g)| !g.is_finite()).collect();

        if !non_finite_gradients.is_empty() {
            tracing::error!(
                non_finite_count = non_finite_gradients.len(),
                non_finite_indices = ?non_finite_gradients.iter().map(|&(i, _)| i).collect::<Vec<_>>(),
                non_finite_values = ?non_finite_gradients.iter().map(|&(_, g)| *g).collect::<Vec<_>>(),
                params = ?params,
                "Non-finite gradients detected"
            );
            return Err(NutsError::NumericalInstability {
                message: "Non-finite gradient detected".to_string(),
            });
        }

        // Convert gradient vector to ParameterVector
        let gradient = ParameterVector::from_slice(&gradients);

        // Detailed logging for mathematical validation
        if tracing::enabled!(tracing::Level::TRACE) {
            let param_stats = params.iter().fold((f64::INFINITY, f64::NEG_INFINITY, 0.0), |acc, &p| {
                (acc.0.min(p), acc.1.max(p), acc.2 + p)
            });
            let grad_stats = gradients
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY, 0.0), |acc, &g| {
                    (acc.0.min(g), acc.1.max(g), acc.2 + g)
                });

            tracing::trace!(
                param_min = %param_stats.0,
                param_max = %param_stats.1,
                param_sum = %param_stats.2,
                grad_min = %grad_stats.0,
                grad_max = %grad_stats.1,
                grad_sum = %grad_stats.2,
                "NUTS gradient computation: parameter and gradient statistics"
            );
        }

        Ok((log_prob, gradient))
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_autodiff::api::distributions::normal;
    use aleator_autodiff::api::values::Value;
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
