//! NUTS adapter for automatic differentiation.
//!
//! This module provides a simple bridge between aleator-autodiff and the NUTS sampler.

use aleator_autodiff::{DifferentiationMode, GradientComputer, GradientContext, ServiceError};
use aleator_core::Program;
use aleator_linalg::ParameterVector;

use crate::{LogProbabilityModel, NutsError, NutsResult};

/// Strategy for automatic differentiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutodiffStrategy {
    /// Use reverse-mode AD (optimal for NUTS with many parameters)
    ReverseMode,
    /// Use forward-mode AD (optimal for few parameters)
    ForwardMode,
}

/// Adapter that connects a probabilistic program to NUTS via autodiff.
///
/// This adapter handles:
/// - Tracing the program to capture its structure
/// - Selecting the differentiation strategy
/// - Safe gradient computation via `SafeGradientComputer`
/// - Providing the `LogProbabilityModel` interface required by NUTS
pub struct NUTSAutodiffAdapter<P: Program<GradientContext> + Clone + Send + Sync + 'static> {
    /// The probabilistic program to be sampled
    program: P,
    /// The underlying safe gradient computer from aleator-autodiff
    computer: GradientComputer,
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
    /// # Returns
    ///
    /// A new adapter ready for use with NUTS sampling
    ///
    /// # Errors
    ///
    /// Returns error if the program cannot be compiled
    pub fn new(program: P, dimension: usize) -> Result<Self, NutsError> {
        Self::with_strategy(program, dimension, AutodiffStrategy::ReverseMode)
    }

    /// Create a new NUTS adapter with a specific differentiation strategy.
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to sample from
    /// * `dimension` - Number of parameters in the model
    /// * `strategy` - Differentiation strategy to use
    ///
    /// # Returns
    ///
    /// A new adapter ready for use with NUTS sampling
    ///
    /// # Errors
    ///
    /// Returns error if the program cannot be compiled
    pub fn with_strategy(program: P, dimension: usize, strategy: AutodiffStrategy) -> Result<Self, NutsError> {
        // Map strategy to differentiation mode
        let mode = match strategy {
            AutodiffStrategy::ReverseMode => DifferentiationMode::Reverse,
            AutodiffStrategy::ForwardMode => DifferentiationMode::Forward,
        };

        // Record the program to a graph
        let graph = super::program_recorder::record_program_to_graph(&program)
            .map_err(|e| NutsError::AutodiffError(format!("Failed to trace program: {e}")))?;

        // Create the safe gradient computer
        let computer = GradientComputer::new_with_mode(&graph, dimension, mode)
            .map_err(|e| NutsError::AutodiffError(format!("Failed to create gradient computer: {e}")))?;

        let actual_dimension = computer.dimension();
        if actual_dimension != dimension {
            tracing::warn!(
                "Dimension mismatch: expected {}, got {} from trace",
                dimension,
                actual_dimension
            );
        }

        tracing::info!("Using safe gradient computer with {:?} mode", mode);

        Ok(Self {
            program,
            computer,
            dimension: actual_dimension,
            strategy,
        })
    }

    /// Get the differentiation strategy being used.
    pub fn strategy(&self) -> AutodiffStrategy {
        self.strategy
    }

    /// Transform samples from unconstrained to constrained space.
    ///
    /// NUTS internally works in unconstrained space for numerical stability,
    /// but users typically want samples in the original constrained space.
    pub fn transform_to_constrained(&self, _unconstrained_samples: &[ParameterVector]) -> Vec<ParameterVector> {
        // For now, return unconstrained samples as-is
        // TODO: Add constraint transformation support to SafeGradientAdapter
        todo!("Constraint transformation not yet implemented in SafeGradientAdapter");
    }

    /// Transform a single sample from unconstrained to constrained space.
    pub fn transform_sample_to_constrained(&self, _unconstrained_sample: &ParameterVector) -> ParameterVector {
        // For now, return unconstrained sample as-is
        // TODO: Add constraint transformation support to SafeGradientAdapter
        todo!("Constraint transformation not yet implemented in SafeGradientAdapter");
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
        tracing::trace!(
            params = ?position.as_slice(),
            dimension = self.dimension,
            strategy = ?self.strategy,
            "NUTS gradient computation: input parameters"
        );

        // Use the safe gradient computer
        let (log_prob, gradient_vec) =
            self.computer
                .log_prob_and_gradient(position.as_slice())
                .map_err(|e| match e {
                    ServiceError::ValidationError(msg) => NutsError::InitializationError {
                        message: format!("Parameter validation failed: {msg}"),
                    },
                    ServiceError::ExecutionError(msg) => NutsError::NumericalInstability { message: msg },
                    ServiceError::CompilationFailed(msg) => NutsError::AutodiffError(msg),
                    ServiceError::AutodiffError(err) => NutsError::AutodiffError(err.to_string()),
                })?;

        // Check for numerical issues
        if !log_prob.is_finite() {
            return Err(NutsError::NumericalInstability {
                message: format!("Non-finite log probability: {log_prob}"),
            });
        }

        if gradient_vec.iter().any(|&g| !g.is_finite()) {
            return Err(NutsError::NumericalInstability {
                message: "Non-finite gradient detected".to_string(),
            });
        }

        // Convert gradient vector to ParameterVector
        let gradient = ParameterVector::from_slice(&gradient_vec);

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
        // We need to recreate the adapter since SafeGradientComputer doesn't implement Clone
        let mode = match self.strategy {
            AutodiffStrategy::ReverseMode => DifferentiationMode::Reverse,
            AutodiffStrategy::ForwardMode => DifferentiationMode::Forward,
        };

        // Record the program to a graph
        let graph = super::program_recorder::record_program_to_graph(&self.program)
            .expect("Failed to trace program during clone");

        let computer = GradientComputer::new_with_mode(&graph, self.dimension, mode)
            .expect("Failed to recreate gradient computer");

        Self {
            program: self.program.clone(),
            computer,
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
            strategy: AutodiffStrategy::ReverseMode,
        }
    }

    /// Set the differentiation strategy.
    #[must_use]
    pub fn strategy(mut self, strategy: AutodiffStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Build the NUTS autodiff adapter.
    ///
    /// # Errors
    ///
    /// Returns error if the program cannot be compiled
    pub fn build(self) -> Result<NUTSAutodiffAdapter<P>, NutsError> {
        NUTSAutodiffAdapter::with_strategy(self.program, self.dimension, self.strategy)
    }
}
