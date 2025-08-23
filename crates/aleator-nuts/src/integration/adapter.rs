//! NUTS adapter for the autodiff system using vertical slices.
//!
//! This module provides the bridge between the vertical slice autodiff architecture
//! and the NUTS sampler, with automatic strategy selection and fallback support.

use std::sync::Arc;

use aleator_autodiff::{CompilationGraph, GradientContext, ReverseModeAlgorithm, ReverseModeConfig};
use aleator_core::Program;
use aleator_linalg::ParameterVector;

use crate::{LogProbabilityModel, NutsError, NutsResult};

/// Strategy for automatic differentiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutodiffStrategy {
    /// Use JIT-compiled reverse-mode AD (fastest for NUTS)
    ReverseMode,
    /// Use tape-based AD (fallback, more robust)
    TapeBased,
    /// Automatically select based on model characteristics
    Auto,
}

/// Adapter that connects a probabilistic program to NUTS via autodiff.
///
/// This adapter handles:
/// - Tracing the program once to capture its structure
/// - Selecting the best differentiation strategy
/// - Compiling to optimized machine code for fast gradient computation
/// - Providing the `LogProbabilityModel` interface required by NUTS
pub struct NUTSAutodiffAdapter<P: Program<GradientContext> + Clone + Send + Sync + 'static> {
    /// The probabilistic program to be sampled
    program: P,
    /// Compiled gradient function
    compiled: Arc<CompilationGraph>,
    /// Algorithm for executing the compiled function
    algorithm: ReverseModeAlgorithm,
    /// Parameter dimension
    dimension: usize,
    /// Strategy used for differentiation
    strategy: AutodiffStrategy,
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
        Self::with_strategy(program, dimension, AutodiffStrategy::Auto)
    }

    /// Create a new NUTS adapter with a specific differentiation strategy.
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to sample from
    /// * `dimension` - Number of parameters in the model
    /// * `strategy` - Differentiation strategy to use
    ///
    /// # Panics
    ///
    /// Panics if the program cannot be compiled
    #[allow(clippy::unreachable)] // Auto strategy is resolved to specific strategy
    pub fn with_strategy(program: P, dimension: usize, strategy: AutodiffStrategy) -> Self {
        // Record the program to a graph
        #[allow(clippy::expect_used)] // Program compilation failure is unrecoverable
        let graph = super::program_recorder::record_program_to_graph(&program)
            .expect("Failed to trace program - check that all distributions are supported");

        // Verify dimension matches
        let actual_dimension = graph.num_parameters;
        if actual_dimension != dimension {
            tracing::warn!(
                "Dimension mismatch: expected {}, got {} from trace",
                dimension,
                actual_dimension
            );
        }

        // Select differentiation strategy
        let selected_strategy = match strategy {
            AutodiffStrategy::Auto => AutodiffStrategy::ReverseMode,
            other => other,
        };

        // Compile using selected strategy
        let compiled = match selected_strategy {
            AutodiffStrategy::ReverseMode => {
                let config = ReverseModeConfig::default();
                let mut slice = ReverseModeAlgorithm::new(config);

                #[allow(clippy::expect_used)] // Compilation failure is unrecoverable
                let compiled = slice
                    .compile(graph)
                    .expect("Failed to compile graph with reverse-mode slice");

                tracing::info!("Using JIT-compiled reverse-mode autodiff");
                compiled
            }
            AutodiffStrategy::TapeBased => {
                // For tape-based slice, we need to convert the graph to a tape format
                // or use a different approach. For now, fall back to reverse mode
                // as tape-based needs different infrastructure
                tracing::warn!("Tape-based autodiff not yet implemented for Graph format, using reverse-mode");
                let config = ReverseModeConfig::default();
                let mut slice = ReverseModeAlgorithm::new(config);

                #[allow(clippy::expect_used)] // Compilation failure is unrecoverable
                let compiled = slice
                    .compile(graph)
                    .expect("Failed to compile graph with reverse-mode slice");

                compiled
            }
            AutodiffStrategy::Auto => unreachable!("Auto should be resolved above"),
        };

        let compiled = Arc::new(compiled);

        // Keep the algorithm for execution
        let algorithm = match selected_strategy {
            AutodiffStrategy::ReverseMode | AutodiffStrategy::TapeBased => {
                let config = ReverseModeConfig::default();
                ReverseModeAlgorithm::new(config)
            }
            AutodiffStrategy::Auto => unreachable!("Auto should be resolved above"),
        };

        Self {
            program,
            compiled,
            algorithm,
            dimension: actual_dimension,
            strategy: selected_strategy,
        }
    }

    /// Get the differentiation strategy being used.
    pub fn strategy(&self) -> AutodiffStrategy {
        self.strategy
    }

    /// Transform samples from unconstrained to constrained space.
    ///
    /// NUTS internally works in unconstrained space for numerical stability,
    /// but users typically want samples in the original constrained space.
    pub fn transform_to_constrained(&self, unconstrained_samples: &[ParameterVector]) -> Vec<ParameterVector> {
        unconstrained_samples
            .iter()
            .map(|sample| {
                let constrained = self.compiled.transform_to_constrained(sample.as_slice());
                ParameterVector::from_slice(&constrained)
            })
            .collect()
    }

    /// Transform a single sample from unconstrained to constrained space.
    pub fn transform_sample_to_constrained(&self, unconstrained_sample: &ParameterVector) -> ParameterVector {
        let constrained = self.compiled.transform_to_constrained(unconstrained_sample.as_slice());
        ParameterVector::from_slice(&constrained)
    }

    /// Run NUTS sampling and return results with automatic constraint transformation.
    ///
    /// This is a convenience method that runs the sampler and wraps the results
    /// to provide constrained samples by default.
    ///
    /// # Errors
    ///
    /// Returns error if sampler initialization fails or if sampling encounters numerical issues.
    pub fn sample(
        self,
        initial_position: ParameterVector,
        warmup: usize,
        samples: usize,
        config: crate::NutsConfig,
    ) -> Result<super::ConstrainedSamplingResults<P>, crate::NutsError> {
        let mut sampler = crate::NutsSampler::new(self.dimension, config)?;
        let raw_results = sampler.run(initial_position, warmup, samples, &self)?;
        Ok(super::ConstrainedSamplingResults::new(raw_results, self))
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
            strategy = ?self.strategy,
            compiled_fn_ptr = ?std::ptr::from_ref(&*self.compiled),
            "NUTS gradient computation: input parameters"
        );

        // Compute log probability and gradients using compiled function
        tracing::debug!("About to call algorithm.execute() for NUTS gradient");
        let (log_prob, gradients) = self
            .algorithm
            .execute(&self.compiled, params)
            .map_err(|e| NutsError::AutodiffError(e.to_string()))?;
        tracing::debug!(
            log_prob = log_prob,
            gradients_len = gradients.len(),
            "Compiled.compute() returned successfully"
        );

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

impl<P> Clone for NUTSAutodiffAdapter<P>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    fn clone(&self) -> Self {
        Self {
            program: self.program.clone(),
            compiled: Arc::clone(&self.compiled),
            dimension: self.dimension,
            strategy: self.strategy,
        }
    }
}

/// Builder for NUTS autodiff adapter with fluent configuration.
pub struct NUTSAutodiffAdapterBuilder<P> {
    program: P,
    dimension: usize,
    strategy: AutodiffStrategy,
}

impl<P: Program<GradientContext> + Clone + Send + Sync + 'static> NUTSAutodiffAdapterBuilder<P> {
    /// Create a new builder for the given program.
    pub fn new(program: P, dimension: usize) -> Self {
        Self {
            program,
            dimension,
            strategy: AutodiffStrategy::Auto,
        }
    }

    /// Set the differentiation strategy.
    #[must_use]
    pub fn strategy(mut self, strategy: AutodiffStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Build the NUTS autodiff adapter.
    #[must_use]
    pub fn build(self) -> NUTSAutodiffAdapter<P> {
        NUTSAutodiffAdapter::with_strategy(self.program, self.dimension, self.strategy)
    }
}
