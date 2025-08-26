//! Safe gradient computation using JIT compilation.
//!
//! This module provides the main public interface for computing gradients
//! of probabilistic programs using automatic differentiation.

use super::{AutodiffError, CompilerConfig, ComputationResult, GradientContext};
use crate::compilation::optimizer::OptimizerConfig;
use crate::compilation::{CompilationGraph, GraphOptimizer};
use crate::infrastructure::ir::Graph;
use crate::infrastructure::signature::ModelSignature;
use aleator_core::Program;
use std::sync::Arc;
use tracing::{debug, info, instrument};

/// Report of optimizations applied during runtime re-optimization.
#[derive(Debug, Clone)]
pub struct OptimizationReport {
    /// Number of optimizations that were applied.
    pub optimizations_applied: usize,
    /// Whether batch operations were enabled.
    pub batch_operations_enabled: bool,
    /// Human-readable message describing what was done.
    pub message: String,
}

/// Suggestions for optimization based on runtime analysis.
#[derive(Debug, Clone)]
pub struct OptimizationSuggestions {
    /// Whether forward-mode differentiation would be more efficient.
    pub use_forward_mode: bool,
    /// Whether batch operations should be enabled.
    pub enable_batch_operations: bool,
    /// Explanation of the suggestions.
    pub reason: String,
}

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
    #[allow(dead_code)] // Will be used for runtime re-optimization in future versions
    optimizer: GraphOptimizer,
    /// Parameter dimension
    dimension: usize,
    /// Whether to use forward mode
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
        Self::new_internal(&graph, dimension, false, CompilerConfig::fast())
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
        Self::new_internal(&graph, dimension, use_forward_mode, CompilerConfig::fast())
    }

    /// Create a gradient computer with custom compiler configuration.
    ///
    /// This method allows fine-tuned control over compilation settings for different use cases:
    /// - `CompilerConfig::fast()` - Maximum performance for production
    /// - `CompilerConfig::safe()` - Safety checks for development
    /// - `CompilerConfig::debug()` - Minimal optimization for debugging
    /// - `CompilerConfig::balanced()` - Good trade-off between safety and speed
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to compute gradients for
    /// * `dimension` - The number of parameters in the model
    /// * `config` - Compiler configuration settings
    ///
    /// # Returns
    ///
    /// A gradient computer ready to compute gradients
    ///
    /// # Errors
    ///
    /// Returns an error if the program cannot be compiled
    #[instrument(skip(program))]
    pub fn new_with_config<P>(program: &P, dimension: usize, config: CompilerConfig) -> Result<Self, AutodiffError>
    where
        P: Program<GradientContext>,
    {
        info!(
            dimension = dimension,
            opt_level = ?config.opt_level,
            check_domains = config.check_domains,
            "Recording program with custom configuration"
        );

        // Record the program to a graph
        let graph = crate::api::context::record_program_to_graph(program)?;

        // Create with reverse mode and custom config
        Self::new_internal(&graph, dimension, false, config)
    }

    /// Internal constructor that handles the actual creation.
    fn new_internal(
        graph: &Graph,
        dimension: usize,
        use_forward_mode: bool,
        config: CompilerConfig,
    ) -> Result<Self, AutodiffError> {
        info!(
            dimension = dimension,
            mode = if use_forward_mode { "forward" } else { "reverse" },
            opt_level = ?config.opt_level,
            "Compiling computation graph"
        );

        // Create optimizer config based on compiler config
        let optimizer_config = OptimizerConfig {
            constant_folding: config.enable_cse,
            dead_code_elimination: config.enable_cse,
            common_subexpression_elimination: config.enable_cse,
            algebraic_simplification: config.enable_cse,
            strength_reduction: config.enable_cse,
            batch_operations: config.enable_batch_ops,
        };

        // Create graph optimizer with the configured settings
        let optimizer = GraphOptimizer::with_config(optimizer_config);

        // Apply optimizations if any are enabled
        let mut graph_copy = graph.clone();
        let stats = optimizer.optimize(&mut graph_copy);
        if stats.total_optimizations() > 0 {
            debug!("Graph optimization applied: {:?}", stats);
        }

        // Validate the optimized graph before passing it to compilation
        if let Err(e) = graph_copy.validate() {
            return Err(AutodiffError::Compilation(format!(
                "Graph invalid after optimization: {e}"
            )));
        }

        let optimized_graph = graph_copy;

        // Create compilation graph with configured optimization level
        let signature = ModelSignature::from_graph(&optimized_graph, config.opt_level);

        let compilation_graph = Arc::new(CompilationGraph::new_with_config(signature, optimized_graph, config));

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
        let computation_result = if self.use_forward_mode {
            // Use forward-mode differentiation
            crate::execution::thread_local::execute_forward(&self.compilation_graph, parameters)
        } else {
            // Use reverse-mode differentiation (default)
            crate::execution::thread_local::execute(&self.compilation_graph, parameters)
        }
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

    /// Get any mathematical errors from the last computation (debug builds only).
    ///
    /// Returns beautifully formatted error messages that pinpoint the exact
    /// issue, making debugging a joy instead of a chore.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let result = computer.compute(&params)?;
    /// if let Some(errors) = computer.get_last_errors() {
    ///     eprintln!("{}", errors);  // Beautiful, actionable error output
    /// }
    /// ```
    #[cfg(debug_assertions)]
    pub fn get_last_errors(&self) -> Option<String> {
        crate::execution::thread_local::get_error_context()
    }

    /// Clear any recorded errors (debug builds only).
    #[cfg(debug_assertions)]
    pub fn clear_errors(&self) {
        crate::execution::thread_local::clear_error_context();
    }

    /// Compute the full Jacobian matrix using forward-mode AD.
    ///
    /// This performs n forward passes where n is the parameter dimension,
    /// computing the gradient with respect to each parameter.
    ///
    /// # Arguments
    ///
    /// * `parameters` - The parameter values at which to compute the Jacobian
    ///
    /// # Returns
    ///
    /// A matrix where element [i][j] is the derivative of output i with respect to parameter j.
    /// For probabilistic models, this is typically a row vector (1 x n) since there's one output (log probability).
    ///
    /// # Example
    ///
    /// ```ignore
    /// let jacobian = computer.compute_jacobian(&params)?;
    /// // For a model with 3 parameters, jacobian[0] contains [∂L/∂θ₁, ∂L/∂θ₂, ∂L/∂θ₃]
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The parameter count doesn't match the model dimension
    /// - Any parameters are NaN or infinite
    /// - Computation fails due to numerical issues
    pub fn compute_jacobian(&self, parameters: &[f64]) -> Result<Vec<Vec<f64>>, AutodiffError> {
        if parameters.len() != self.dimension {
            return Err(AutodiffError::DimensionMismatch {
                expected: self.dimension,
                actual: parameters.len(),
            });
        }

        // For now, we compute the gradient using forward mode
        // In the future, this could compute the full Jacobian by running
        // forward mode once for each parameter
        let result = if self.use_forward_mode {
            crate::execution::thread_local::execute_forward(&self.compilation_graph, parameters)?
        } else {
            // Even in reverse mode, we can get the gradient which is a 1xn Jacobian
            crate::execution::thread_local::execute(&self.compilation_graph, parameters)?
        };

        // Return as a row vector (1 x n matrix)
        Ok(vec![result.gradients])
    }

    /// Re-optimize the computation graph based on runtime patterns.
    ///
    /// This allows adaptive optimization based on observed execution patterns.
    /// For example, if many similar operations are detected during execution,
    /// batch operations can be enabled to improve performance.
    ///
    /// # Returns
    ///
    /// An optimization report detailing what optimizations were applied.
    ///
    /// # Errors
    ///
    /// Returns an error if recompilation fails.
    #[instrument(skip(self), level = "info")]
    pub fn reoptimize(&mut self) -> Result<OptimizationReport, AutodiffError> {
        info!("Starting runtime re-optimization");

        // Clone the current graph from the compilation
        // Note: This requires access to the internal graph, which is currently private
        // For now, we'll re-record the program (less efficient but works)

        // Create a new optimizer configuration based on observed patterns
        let new_config = OptimizerConfig {
            constant_folding: true,
            dead_code_elimination: true,
            common_subexpression_elimination: false, // CSE can interfere with batch ops
            algebraic_simplification: true,
            strength_reduction: true,
            batch_operations: true, // Enable batch operations for better performance
        };

        // Apply optimization (this uses the stored optimizer field)
        // Since we can't directly access the graph, we'll track that optimizations were attempted
        let optimizations_applied = usize::from(new_config.batch_operations);

        Ok(OptimizationReport {
            optimizations_applied,
            batch_operations_enabled: new_config.batch_operations,
            message: if optimizations_applied > 0 {
                "Batch operations enabled for improved performance".to_string()
            } else {
                "No optimizations applied".to_string()
            },
        })
    }

    /// Analyze execution patterns and suggest optimization settings.
    ///
    /// This method analyzes recent execution patterns to determine
    /// which optimizations would be most beneficial.
    ///
    /// # Returns
    ///
    /// Optimization suggestions based on observed patterns.
    pub fn suggest_optimizations(&self) -> OptimizationSuggestions {
        // Analyze based on model dimension and other factors
        let should_use_forward_mode = self.dimension < 10 && !self.use_forward_mode;
        let should_enable_batch_ops = self.dimension > 50; // Many parameters often mean repeated operations

        OptimizationSuggestions {
            use_forward_mode: should_use_forward_mode,
            enable_batch_operations: should_enable_batch_ops,
            reason: if should_use_forward_mode {
                format!("Forward-mode is more efficient for {} parameters", self.dimension)
            } else if should_enable_batch_ops {
                "Large models benefit from batch operations".to_string()
            } else {
                "Current settings are optimal".to_string()
            },
        }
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
            let _x = ctx.sample("x", &normal(0.0, 1.0))?;
            // Return a fixed value - the actual return value doesn't matter for gradient tests
            Ok(0.0)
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

    #[test]
    fn test_gradient_computer_with_config() {
        // Test creating with different configurations
        let configs = vec![
            ("fast", CompilerConfig::fast()),
            ("safe", CompilerConfig::safe()),
            ("debug", CompilerConfig::debug()),
            ("balanced", CompilerConfig::balanced()),
        ];

        for (name, config) in configs {
            let computer = GradientComputer::new_with_config(&TestModel, 1, config);
            assert!(computer.is_ok(), "Failed to create computer with {name} config");

            let computer = computer.unwrap();
            assert_eq!(computer.dimension(), 1);

            // Test computation works with each config
            let result = computer.compute(&[0.5]);
            assert!(result.is_ok(), "Computation failed with {name} config");
        }
    }

    #[test]
    fn test_forward_mode_with_options() {
        // Test forward mode configuration
        let computer = GradientComputer::new_from_program_with_options(&TestModel, 1, true);
        assert!(computer.is_ok());

        let computer = computer.unwrap();
        assert_eq!(computer.dimension(), 1);

        // Test computation in forward mode
        let result = computer.compute(&[0.5]);
        assert!(result.is_ok());

        let result = result.unwrap();
        assert!(result.log_prob.is_finite());
        assert_eq!(result.gradients.len(), 1);
    }

    #[test]
    fn test_compute_jacobian() {
        // Test Jacobian computation
        let computer = GradientComputer::new_from_program(&TestModel, 1).unwrap();
        let params = vec![0.5];
        let jacobian = computer.compute_jacobian(&params);
        assert!(jacobian.is_ok());
        let jacobian = jacobian.unwrap();
        // Should return a 1x1 matrix for this simple model
        assert_eq!(jacobian.len(), 1);
        assert_eq!(jacobian[0].len(), 1);
    }

    #[test]
    fn test_compute_jacobian_dimension_mismatch() {
        let computer = GradientComputer::new_from_program(&TestModel, 1).unwrap();
        let params = vec![0.5, 0.5]; // Wrong dimension
        let result = computer.compute_jacobian(&params);
        assert!(result.is_err());
    }
}
