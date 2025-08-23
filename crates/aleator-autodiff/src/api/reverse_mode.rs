//! Reverse-mode automatic differentiation algorithm.
//!
//! This is the primary differentiation strategy for NUTS sampling,
//! optimized for models with many parameters but single output (log probability).
//!
//! # Architecture
//!
//! The reverse-mode algorithm uses a three-stage pipeline:
//! 1. **Trace**: Build computation graph from model execution
//! 2. **Compile**: Generate optimized machine code via Cranelift
//! 3. **Execute**: Run compiled function with different parameters
//!
//! This approach is optimal for MCMC where the same model is evaluated
//! thousands of times with different parameter values.

use crate::api::GradientContext;
use crate::compilation::{CompilationGraph, GraphOptimizer, GraphTracer, OptimizerConfig};
use crate::execution::{ExecutionConfig, GradientExecutor};
use crate::infrastructure::ir::Graph;

/// Configuration for reverse-mode differentiation.
#[derive(Clone, Debug)]
pub struct ReverseModeConfig {
    /// Enable JIT compilation optimizations.
    pub enable_jit_optimization: bool,
    /// Use SIMD instructions for batch operations.
    pub use_simd: bool,
    /// Cache compiled functions.
    pub enable_caching: bool,
    /// Maximum cache size in MB.
    pub max_cache_size_mb: usize,
}

impl Default for ReverseModeConfig {
    fn default() -> Self {
        Self {
            enable_jit_optimization: true,
            use_simd: true,
            enable_caching: true,
            max_cache_size_mb: 100,
        }
    }
}

impl ReverseModeConfig {
    /// Validate the configuration.
    ///
    /// # Errors
    /// Returns an error if cache size is 0 when caching is enabled.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_cache_size_mb == 0 && self.enable_caching {
            return Err("Cache size must be > 0 when caching is enabled".to_string());
        }
        Ok(())
    }
}

/// Reverse-mode automatic differentiation algorithm.
///
/// This is the workhorse of NUTS sampling, providing fast gradient
/// computation through JIT compilation and optimization.
pub struct ReverseModeAlgorithm {
    config: ReverseModeConfig,
    tracer: GraphTracer,
    optimizer: GraphOptimizer,
    executor: GradientExecutor,
    // JitCompiler removed - compilation now handled through GradientExecutor
    // cache removed - dangerous Arc<CompiledFunction> eliminated
}

impl ReverseModeAlgorithm {
    /// Create a new reverse-mode algorithm.
    pub fn new(config: ReverseModeConfig) -> Self {
        // Configure components based on settings
        let optimizer_config = if config.enable_jit_optimization {
            OptimizerConfig::aggressive()
        } else {
            OptimizerConfig::minimal()
        };

        let exec_config = ExecutionConfig {
            check_numerics: true,
            max_parameters: 10000,
            enable_profiling: false,
        };

        // Cache removed for safety

        Self {
            config,
            tracer: GraphTracer::new(),
            optimizer: GraphOptimizer::with_config(optimizer_config),
            executor: GradientExecutor::with_config(exec_config),
            // JitCompiler removed - compilation now handled through GradientExecutor
            // cache removed
        }
    }
}

impl ReverseModeAlgorithm {
    /// Trace the model execution to build computation graph.
    ///
    /// # Errors
    /// Returns an error if tracing fails or model execution errors.
    pub fn trace(&mut self, ctx: &mut GradientContext) -> Result<Graph, crate::infrastructure::errors::AutodiffError> {
        // Trace the model execution to build computation graph
        let graph = self.tracer.trace_from_context(ctx)?;
        Ok(graph)
    }

    /// Compile the traced graph into an optimized compilation graph.
    ///
    /// The actual JIT compilation happens lazily on first execution
    /// via thread-local caching.
    ///
    /// # Errors
    /// Returns an error if optimization fails.
    pub fn compile(
        &mut self,
        mut trace: Graph,
    ) -> Result<CompilationGraph, crate::infrastructure::errors::AutodiffError> {
        // Debug: Check parameters before optimization
        let params_before: Vec<_> = trace.parameters().collect();
        tracing::debug!("Parameters before optimization: {:?}", params_before);

        // Optimize the graph if enabled (do this BEFORE caching logic)
        if self.config.enable_jit_optimization {
            let stats = self.optimizer.optimize(&mut trace);
            tracing::debug!(
                "Graph optimization: {} total optimizations applied",
                stats.total_optimizations()
            );

            // Debug: Check parameters after optimization
            let params_after: Vec<_> = trace.parameters().collect();
            tracing::debug!("Parameters after optimization: {:?}", params_after);
        }

        // Create compilation graph - actual JIT happens lazily
        use crate::compilation::OptimizationMetadata;
        use crate::infrastructure::signature::ModelSignature;

        let signature = ModelSignature::from_graph(&trace, crate::infrastructure::config::OptLevel::Maximum);
        let mut metadata = OptimizationMetadata::new();
        if self.config.enable_jit_optimization {
            metadata.add_pass("graph_optimization".to_string());
        }

        let compilation_graph = CompilationGraph::new(
            signature,
            trace,
            metadata,
            std::time::Duration::from_millis(0), // Compilation time tracked at JIT time
        );

        Ok(compilation_graph)
    }

    /// Execute the compiled function with parameters.
    ///
    /// Uses thread-local caching to compile on first use per thread,
    /// then reuses the compiled function for subsequent executions.
    ///
    /// # Errors
    /// Returns an error if execution fails or parameters are invalid.
    pub fn execute(
        &self,
        graph: &CompilationGraph,
        params: &[f64],
    ) -> Result<(f64, Vec<f64>), crate::infrastructure::errors::AutodiffError> {
        // Execute using thread-local caching
        crate::execution::thread_local::execute(graph, params)
    }

    /// Get the name of this differentiation strategy.
    pub fn name(&self) -> &'static str {
        "reverse_mode"
    }
}
