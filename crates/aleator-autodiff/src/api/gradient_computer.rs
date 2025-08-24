//! Safe gradient computation using JIT compilation.
//!
//! This module provides the main public interface for computing gradients
//! of probabilistic programs using automatic differentiation.

use super::{AutodiffError, ComputationResult, GradientContext};
use crate::compilation::{CompilationGraph, GraphOptimizer, OptimizationMetadata};
use crate::infrastructure::config::OptLevel;
use crate::infrastructure::ir::Graph;
use crate::infrastructure::signature::ModelSignature;
use aleator_core::Program;
use std::sync::Arc;
use std::time::Instant;
use tracing::{debug, info, instrument};

/// Gradient computer for probabilistic programs.
///
/// This is the main interface for computing gradients using automatic differentiation.
/// It compiles your model once and can then efficiently compute gradients for
/// different parameter values.
///
/// # Example
///
/// ```rust,ignore
/// use aleator_autodiff::{GradientComputer, GradientContext};
/// use aleator_core::Program;
///
/// struct MyModel;
/// impl Program<GradientContext> for MyModel {
///     type Output = f64;
///     fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
///         // Define your model here
///         Ok(0.0)
///     }
/// }
///
/// let computer = GradientComputer::new_from_program(&MyModel, 2)?;
/// let result = computer.compute(&[1.0, 2.0])?;
/// println!("Log prob: {}, Gradients: {:?}", result.log_prob, result.gradients);
/// ```
pub struct GradientComputer {
    /// Compiled computation graph
    compilation_graph: Arc<CompilationGraph>,
    /// Graph optimizer for future use
    #[allow(dead_code)]
    optimizer: GraphOptimizer,
    /// Parameter dimension
    dimension: usize,
    /// Whether to use forward mode (future feature)
    #[allow(dead_code)]
    use_forward_mode: bool,
}

impl GradientComputer {
    /// Create a gradient computer from a probabilistic program.
    ///
    /// This is the recommended way to create a gradient computer. The program
    /// will be traced and compiled for efficient gradient computation.
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to compute gradients for
    /// * `dimension` - The number of parameters in the model
    ///
    /// # Returns
    ///
    /// A gradient computer ready to compute gradients
    ///
    /// # Errors
    ///
    /// Returns an error if the program cannot be compiled
    #[instrument(skip(program))]
    pub fn new_from_program<P>(program: &P, dimension: usize) -> Result<Self, AutodiffError>
    where
        P: Program<GradientContext>,
    {
        info!(dimension = dimension, "Recording program to computation graph");

        // Record the program to a graph
        let graph = crate::api::context::record_program_to_graph(program)?;

        // Create with reverse mode (optimal for gradient computation)
        Self::new_internal(&graph, dimension, false)
    }

    /// Create a gradient computer with options for differentiation mode.
    ///
    /// This method provides a deep interface that hides internal implementation details
    /// while allowing users to choose between forward and reverse mode differentiation.
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to compute gradients for
    /// * `dimension` - The number of parameters in the model
    /// * `use_forward_mode` - If true, uses forward-mode differentiation;
    ///                        if false (default), uses reverse-mode which is optimal for NUTS
    ///
    /// # Returns
    ///
    /// A gradient computer ready to compute gradients
    ///
    /// # Errors
    ///
    /// Returns an error if the program cannot be compiled
    #[instrument(skip(program))]
    pub fn new_from_program_with_options<P>(
        program: &P,
        dimension: usize,
        use_forward_mode: bool,
    ) -> Result<Self, AutodiffError>
    where
        P: Program<GradientContext>,
    {
        info!(
            dimension = dimension,
            mode = if use_forward_mode { "forward" } else { "reverse" },
            "Recording program to computation graph with mode selection"
        );

        // Record the program to a graph
        let graph = crate::api::context::record_program_to_graph(program)?;

        // Create with selected mode
        Self::new_internal(&graph, dimension, use_forward_mode)
    }

    /// Create from an internal graph (for aleator-nuts integration).
    ///
    /// This method is pub(crate) and only for internal use.
    #[doc(hidden)]
    pub(crate) fn new_from_graph(graph: &Graph, dimension: usize) -> Result<Self, AutodiffError> {
        Self::new_internal(graph, dimension, false)
    }

    /// Create with a specific differentiation mode (internal use only).
    #[doc(hidden)]
    pub(crate) fn new_with_mode(
        graph: &Graph,
        dimension: usize,
        use_forward_mode: bool,
    ) -> Result<Self, AutodiffError> {
        Self::new_internal(graph, dimension, use_forward_mode)
    }

    /// Internal constructor that handles the actual creation.
    fn new_internal(graph: &Graph, dimension: usize, use_forward_mode: bool) -> Result<Self, AutodiffError> {
        info!(
            dimension = dimension,
            mode = if use_forward_mode { "forward" } else { "reverse" },
            "Compiling computation graph"
        );

        let start = Instant::now();

        // Create graph optimizer for future use
        let optimizer = GraphOptimizer::new();

        // For now, we don't optimize - this is for future use
        // let mut optimized_graph = graph.clone();
        // optimizer.optimize(&mut optimized_graph);

        // Create compilation graph
        let signature = ModelSignature::from_graph(graph, OptLevel::Maximum);
        let mut metadata = OptimizationMetadata::new();
        if use_forward_mode {
            metadata.add_pass("forward_mode".to_string());
        } else {
            metadata.add_pass("reverse_mode".to_string());
        }

        let compilation_graph = Arc::new(CompilationGraph::new(
            signature,
            graph.clone(),
            metadata,
            start.elapsed(),
        ));

        debug!("Gradient computer ready");

        Ok(Self {
            compilation_graph,
            optimizer,
            dimension,
            use_forward_mode,
        })
    }

    /// Compute log probability and gradients for the given parameters.
    ///
    /// This method efficiently computes:
    /// - The log probability of the model at the given parameters
    /// - The gradient with respect to each parameter
    /// - The parameters transformed to constrained space (for user presentation)
    ///
    /// # Arguments
    ///
    /// * `parameters` - Parameter values in unconstrained space
    ///
    /// # Returns
    ///
    /// A `ComputationResult` containing log probability, gradients, and constrained parameters
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The parameter count doesn't match the model dimension
    /// - Any parameters are NaN or infinite
    /// - Computation fails for numerical reasons
    #[instrument(skip(self, parameters), level = "trace")]
    pub fn compute(&self, parameters: &[f64]) -> Result<ComputationResult, AutodiffError> {
        // Validate dimension
        if parameters.len() != self.dimension {
            return Err(AutodiffError::DimensionMismatch {
                expected: self.dimension,
                actual: parameters.len(),
            });
        }

        // Validate parameters for NaN/infinity
        for (i, &param) in parameters.iter().enumerate() {
            if !param.is_finite() {
                return Err(AutodiffError::Validation(format!(
                    "Non-finite parameter at index {i}: {param}"
                )));
            }
        }

        // Execute using thread-local caching for memory isolation
        let computation_result = crate::execution::thread_local::execute(&self.compilation_graph, parameters)
            .map_err(|e| AutodiffError::Execution(e.to_string()))?;

        // Format result: [log_prob, grad_1, ..., grad_n, constrained_1, ..., constrained_n]
        let mut result =
            Vec::with_capacity(1 + computation_result.gradients.len() + computation_result.constrained_params.len());
        result.push(computation_result.log_prob);
        result.extend_from_slice(&computation_result.gradients);
        result.extend_from_slice(&computation_result.constrained_params);

        // Parse the result array
        // Format: [log_prob, grad_1, ..., grad_n, constrained_1, ..., constrained_n]
        let expected_len = 1 + 2 * self.dimension;
        if result.len() != expected_len {
            return Err(AutodiffError::InternalError(format!(
                "Unexpected result length: expected {}, got {}",
                expected_len,
                result.len()
            )));
        }

        let log_prob = result[0];
        let gradient = result[1..=self.dimension].to_vec();
        let constrained = result[(self.dimension + 1)..].to_vec();

        debug!("Computed gradient successfully");

        Ok(ComputationResult::new(log_prob, gradient, constrained))
    }

    /// Get the parameter dimension of the model.
    pub fn dimension(&self) -> usize {
        self.dimension
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::{ContextError, Program};

    // Simple test program
    struct TestModel;

    impl Program<GradientContext> for TestModel {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
            use crate::api::distributions::normal;

            // Simple model: x ~ Normal(0, 1)
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x.as_f64())
        }
    }

    #[test]
    fn test_gradient_computer_from_program() {
        let computer = GradientComputer::new_from_program(&TestModel, 1);
        assert!(computer.is_ok());

        let computer = computer.unwrap();
        assert_eq!(computer.dimension(), 1);

        // Test computation
        let result = computer.compute(&[0.5]);
        assert!(result.is_ok());

        let result = result.unwrap();
        assert!(result.log_prob.is_finite());
        assert_eq!(result.gradients.len(), 1);
        assert_eq!(result.constrained_params.len(), 1);
    }

    #[test]
    fn test_dimension_mismatch() {
        let computer = GradientComputer::new_from_program(&TestModel, 1).unwrap();

        // Try with wrong number of parameters
        let result = computer.compute(&[0.5, 1.0]);
        assert!(result.is_err());

        match result.unwrap_err() {
            AutodiffError::DimensionMismatch { expected, actual } => {
                assert_eq!(expected, 1);
                assert_eq!(actual, 2);
            }
            _ => panic!("Expected DimensionMismatch error"),
        }
    }
}
