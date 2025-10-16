//! NUTS adapter for automatic differentiation.
//!
//! This module provides a simple bridge between aleator-autodiff and the NUTS sampler.

use aleator_autodiff::{CompilerConfig, GradientComputer, GradientContext};
use aleator_core::Program;
use aleator_linalg::ParameterVector;

use crate::{
    NutsError, NutsResult,
    dynamics::{LogProbabilityModel, ModelEvaluation},
};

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
        // Map strategy to CompilerConfig
        let config = match strategy {
            AutodiffStrategy::ForwardMode => CompilerConfig::forward(),
            AutodiffStrategy::ReverseMode => CompilerConfig::balanced(),
        };

        tracing::info!(
            "Creating gradient computer with {:?} mode for {} parameters",
            strategy,
            dimension
        );

        // Use the new unified interface with CompilerConfig
        let computer = GradientComputer::new(&program, dimension, config)
            .map_err(|e| NutsError::AutodiffError(format!("Failed to create gradient computer: {e}")))?;

        let actual_dimension = computer.dimension();
        if actual_dimension != dimension {
            tracing::warn!(
                "Dimension mismatch: expected {}, got {} from trace",
                dimension,
                actual_dimension
            );
        }

        tracing::info!("Using gradient computer with {:?} strategy", strategy);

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
}

impl<P> LogProbabilityModel for NUTSAutodiffAdapter<P>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    fn evaluate(&self, position: &ParameterVector) -> NutsResult<ModelEvaluation> {
        tracing::trace!(
            params = ?position.as_slice(),
            dimension = self.dimension,
            strategy = ?self.strategy,
            "NUTS gradient computation: input parameters"
        );

        // Use the compute method that returns a ComputationResult
        // The deep interface already maps all errors to AutodiffError
        let result = self
            .computer
            .compute(position.as_slice())
            .map_err(|e| NutsError::AutodiffError(e.to_string()))?;

        // Check for numerical issues
        if !result.log_prob.is_finite() {
            return Err(NutsError::NumericalInstability {
                message: format!("Non-finite log probability: {}", result.log_prob),
            });
        }

        if result.gradients.iter().any(|&g| !g.is_finite()) {
            return Err(NutsError::NumericalInstability {
                message: "Non-finite gradient detected".to_string(),
            });
        }

        if result.constrained_params.iter().any(|&c| !c.is_finite()) {
            return Err(NutsError::NumericalInstability {
                message: "Non-finite constrained parameter detected".to_string(),
            });
        }

        Ok(ModelEvaluation {
            log_prob: result.log_prob,
            gradient: ParameterVector::from_slice(&result.gradients),
            constrained_params: ParameterVector::from_slice(&result.constrained_params),
        })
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
        // We need to recreate the adapter since GradientComputer doesn't implement Clone
        let config = match self.strategy {
            AutodiffStrategy::ForwardMode => CompilerConfig::forward(),
            AutodiffStrategy::ReverseMode => CompilerConfig::balanced(),
        };

        // Use the new unified interface with CompilerConfig
        #[allow(clippy::expect_used)] // Can't bubble up errors in clone
        let computer =
            GradientComputer::new(&self.program, self.dimension, config).expect("Failed to recreate gradient computer");

        Self {
            program: self.program.clone(),
            computer,
            dimension: self.dimension,
            strategy: self.strategy,
        }
    }
}

impl<P> NUTSAutodiffAdapter<P>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    /// Create a copy of this adapter, returning an error if the gradient computer cannot be recreated.
    ///
    /// This is a fallible version of clone since the underlying gradient computer creation can fail.
    /// Use this method when you need to handle potential failures gracefully.
    ///
    /// # Errors
    ///
    /// Returns an error if the gradient computer cannot be recreated, typically due to
    /// compilation issues with the underlying probabilistic program.
    pub fn try_clone(&self) -> Result<Self, aleator_autodiff::AutodiffError> {
        let config = match self.strategy {
            AutodiffStrategy::ForwardMode => CompilerConfig::forward(),
            AutodiffStrategy::ReverseMode => CompilerConfig::balanced(),
        };

        let computer = GradientComputer::new(&self.program, self.dimension, config)?;

        Ok(Self {
            program: self.program.clone(),
            computer,
            dimension: self.dimension,
            strategy: self.strategy,
        })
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
