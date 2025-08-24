//! Forward-mode automatic differentiation API.
//!
//! This module provides the high-level API for forward-mode automatic differentiation,
//! which is efficient for computing Jacobians when there are few inputs and many outputs.

use std::sync::Arc;
use std::time::Duration;

use crate::api::ComputationResult;
use crate::compilation::{CompilationGraph, OptimizationMetadata};
use crate::execution::executor::GradientExecutor;
use crate::infrastructure::config::{CompilerConfig, OptLevel};
use crate::infrastructure::errors::AutodiffError;
use crate::infrastructure::ir::Graph;
use crate::infrastructure::signature::ModelSignature;

/// Configuration for forward-mode differentiation.
#[derive(Clone, Debug)]
pub struct ForwardModeConfig {
    /// Enable JIT compilation optimizations.
    pub enable_jit_optimization: bool,
    /// Use SIMD instructions for batch operations.
    pub use_simd: bool,
    /// Cache compiled functions.
    pub enable_caching: bool,
    /// Maximum cache size in MB.
    pub max_cache_size_mb: usize,
}

impl Default for ForwardModeConfig {
    fn default() -> Self {
        Self {
            enable_jit_optimization: true,
            use_simd: true,
            enable_caching: true,
            max_cache_size_mb: 100,
        }
    }
}

/// Forward-mode automatic differentiation algorithm.
///
/// This algorithm propagates derivatives forward through the computation,
/// making it efficient for functions with few inputs and many outputs.
///
/// # Example
///
/// ```ignore
/// use aleator_autodiff::api::forward_mode::ForwardModeAlgorithm;
///
/// // Create a forward-mode algorithm from a graph
/// let algo = ForwardModeAlgorithm::from_graph(graph);
///
/// // Compute Jacobian matrix
/// let (values, jacobian) = algo.compute_jacobian(&params)?;
/// ```
pub struct ForwardModeAlgorithm {
    /// Configuration for forward mode
    #[allow(dead_code)] // Will be used when batch processing is implemented
    config: ForwardModeConfig,
    /// The computation graph (optional, set when needed)
    graph: Option<Arc<Graph>>,
    /// Configuration for the compiler
    #[allow(dead_code)] // Will be used when custom compilation options are needed
    compiler_config: CompilerConfig,
    /// The gradient executor (for consistency with reverse mode)
    #[allow(dead_code)] // Reserved for future batch execution features
    executor: GradientExecutor,
    /// Cached compilation graph
    compilation_graph: Option<CompilationGraph>,
}

impl ForwardModeAlgorithm {
    /// Create a new forward-mode algorithm.
    pub fn new(config: ForwardModeConfig) -> Self {
        let compiler_config = if config.enable_jit_optimization {
            CompilerConfig::fast()
        } else {
            CompilerConfig::default()
        };

        Self {
            config,
            graph: None,
            compiler_config,
            executor: GradientExecutor::default(),
            compilation_graph: None,
        }
    }

    /// Create a new forward-mode algorithm from a computation graph.
    pub fn from_graph(graph: Arc<Graph>) -> Self {
        Self {
            config: ForwardModeConfig::default(),
            graph: Some(graph),
            compiler_config: CompilerConfig::default(),
            executor: GradientExecutor::default(),
            compilation_graph: None,
        }
    }

    /// Create with custom configuration.
    pub fn with_config(graph: Arc<Graph>, config: CompilerConfig) -> Self {
        Self {
            config: ForwardModeConfig::default(),
            graph: Some(graph),
            compiler_config: config,
            executor: GradientExecutor::default(),
            compilation_graph: None,
        }
    }

    /// Execute the compiled function with parameters.
    ///
    /// This method provides compatibility with `ReverseModeAlgorithm`'s interface.
    ///
    /// # Errors
    ///
    /// Returns an error if execution fails or parameters are invalid.
    pub fn execute(&self, graph: &CompilationGraph, params: &[f64]) -> Result<ComputationResult, AutodiffError> {
        // For forward mode, we delegate to the compiled forward-mode function
        // This uses thread-local caching just like reverse mode
        crate::execution::thread_local::execute_forward(graph, params)
    }

    /// Compute the Jacobian matrix for the function.
    ///
    /// Returns `(values, jacobian)` where:
    /// - `values`: The function output values (currently just log probability)
    /// - `jacobian`: The Jacobian matrix (rows = outputs, cols = inputs)
    ///
    /// # Design Note: Why No Constrained Values?
    /// 
    /// The Jacobian computes derivatives of outputs w.r.t. inputs:
    /// - **Inputs**: Unconstrained parameters (what NUTS/HMC propose in)
    /// - **Output**: Log probability (what we're maximizing)
    /// 
    /// Constrained values are intermediate computations used internally to evaluate
    /// the log probability, but they're not part of the derivative relationship
    /// we're computing. Users of the Jacobian need sensitivity information for:
    /// - Optimization algorithms
    /// - Sensitivity analysis 
    /// - Understanding parameter influence
    ///
    /// If users need constrained values, they should use `compute_gradient()` or
    /// `execute()` which return the full `ComputationResult` including constrained parameters.
    ///
    /// # Current Implementation Limitation
    /// 
    /// This currently computes the same gradient multiple times (once per parameter).
    /// True forward-mode AD would compute different directional derivatives by seeding
    /// different input parameters. This is a placeholder until we implement proper
    /// forward-mode compilation with configurable seed vectors.
    ///
    /// # Errors
    ///
    /// Returns an error if compilation or execution fails.
    pub fn compute_jacobian(&mut self, params: &[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>), AutodiffError> {
        // Get number of parameters before mutable borrow
        let graph = self
            .graph
            .as_ref()
            .ok_or_else(|| AutodiffError::Compilation("No graph set for forward-mode algorithm".to_string()))?;
        let num_params = graph.num_parameters;

        // Get or create compilation graph
        let compilation_graph = self.get_or_create_compilation_graph()?;
        let mut jacobian = Vec::with_capacity(num_params);
        let mut values = Vec::new();

        // TODO: This is inefficient - we're computing the same gradient multiple times.
        // Proper forward-mode would seed different input parameters to get different
        // columns of the Jacobian. For now, this is a placeholder that at least
        // returns the correct shape.
        for seed_idx in 0..num_params {
            // Execute with forward mode for this seed parameter
            // Once we have proper forward-mode compilation with seeding,
            // we'll call the appropriate execute function here
            let result = crate::execution::thread_local::execute_forward(compilation_graph, params)?;

            if seed_idx == 0 {
                values.push(result.log_prob);
            }
            // Currently returns the same gradient each time - will be fixed when
            // we implement proper forward-mode with seed vectors
            jacobian.push(result.gradients);
        }

        Ok((values, jacobian))
    }

    /// Compute the gradient using forward mode.
    ///
    /// This is less efficient than reverse mode for gradient computation,
    /// but is included for completeness and testing.
    ///
    /// # Errors
    ///
    /// Returns an error if compilation or execution fails.
    pub fn compute_gradient(&mut self, params: &[f64]) -> Result<ComputationResult, AutodiffError> {
        // Get or create compilation graph
        let compilation_graph = self.get_or_create_compilation_graph()?;
        crate::execution::thread_local::execute_forward(compilation_graph, params)
    }

    /// Get or create the compilation graph.
    fn get_or_create_compilation_graph(&mut self) -> Result<&CompilationGraph, AutodiffError> {
        if self.compilation_graph.is_none() {
            let graph = self
                .graph
                .as_ref()
                .ok_or_else(|| AutodiffError::Compilation("No graph set for forward-mode algorithm".to_string()))?;

            // Create compilation graph from IR graph
            let signature = ModelSignature::from_graph(graph, OptLevel::Maximum);
            let metadata = OptimizationMetadata::new();

            let compilation_graph =
                CompilationGraph::new(signature, (**graph).clone(), metadata, Duration::from_millis(0));

            self.compilation_graph = Some(compilation_graph);
        }

        self.compilation_graph
            .as_ref()
            .ok_or_else(|| AutodiffError::Compilation("Failed to create compilation graph".to_string()))
    }

    /// Get the number of parameters.
    pub fn num_parameters(&self) -> usize {
        self.graph.as_ref().map_or(0, |g| g.num_parameters)
    }

    /// Check if the algorithm supports batched evaluation.
    ///
    /// Forward mode naturally supports batching by computing multiple
    /// directional derivatives simultaneously.
    pub fn supports_batching(&self) -> bool {
        true
    }
}

/// Builder for forward-mode algorithms with configuration options.
pub struct ForwardModeBuilder {
    config: CompilerConfig,
}

impl ForwardModeBuilder {
    /// Create a new builder with default configuration.
    pub fn new() -> Self {
        Self {
            config: CompilerConfig::default(),
        }
    }

    /// Enable or disable native transforms.
    pub fn with_native_transforms(mut self, enabled: bool) -> Self {
        self.config.use_native_transforms = enabled;
        self
    }

    /// Set the optimization level.
    pub fn with_optimization_level(mut self, level: crate::infrastructure::config::OptLevel) -> Self {
        self.config.opt_level = level;
        self
    }

    /// Build the forward-mode algorithm with the configured options.
    pub fn build(self, graph: Arc<Graph>) -> ForwardModeAlgorithm {
        ForwardModeAlgorithm::with_config(graph, self.config)
    }
}

impl Default for ForwardModeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, GraphBuilder, OpType};

    #[test]
    fn test_forward_mode_creation() {
        // Create a simple graph
        let mut builder = GraphBuilder::new();
        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let two = builder.add_constant(2.0);
        let y = builder.add_operation(OpType::Mul, vec![x, two]);
        builder.mark_as_direct_output(y);
        let graph = Arc::new(builder.build().unwrap());

        // Create forward-mode algorithm
        let algo = ForwardModeAlgorithm::from_graph(graph);
        assert_eq!(algo.num_parameters(), 1);
        assert!(algo.supports_batching());
    }

    #[test]
    fn test_forward_mode_builder() {
        let mut builder = GraphBuilder::new();
        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let y = builder.add_operation(OpType::Exp, vec![x]);
        builder.mark_as_direct_output(y);
        let graph = Arc::new(builder.build().unwrap());

        // Build with custom configuration
        let algo = ForwardModeBuilder::new()
            .with_native_transforms(true)
            .with_optimization_level(crate::infrastructure::config::OptLevel::Maximum)
            .build(graph);

        assert_eq!(algo.num_parameters(), 1);
    }
}
