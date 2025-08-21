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

pub mod compile;
pub mod execute;
pub mod optimize;
pub mod trace;

use crate::api::GradientContext;
use crate::compiler::runtime::cache::{FunctionCache, ModelSignature};
use crate::compiler::shared::ir::Graph;

use super::{AlgorithmConfig, DiffResult, DifferentiationAlgorithm, ModelComplexity};

pub use compile::{CompiledFunction, JitCompiler};
pub use execute::{ExecutionConfig, GradientExecutor};
pub use optimize::{GraphOptimizer, OptimizationStats, OptimizerConfig};
pub use trace::{GraphTracer, OptimizationStats as TraceStats};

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

impl AlgorithmConfig for ReverseModeConfig {
    fn validate(&self) -> Result<(), String> {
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
    compiler: JitCompiler,
    optimizer: GraphOptimizer,
    executor: GradientExecutor,
    cache: Option<FunctionCache>,
}

impl ReverseModeAlgorithm {
    /// Create a new reverse-mode algorithm.
    pub fn new(config: ReverseModeConfig) -> Self {
        // Configure components based on settings
        let compiler_config = if config.enable_jit_optimization {
            crate::compiler::config::CompilerConfig::fast()
        } else {
            crate::compiler::config::CompilerConfig::debug()
        };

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

        // Create cache if enabled
        let cache = if config.enable_caching {
            Some(FunctionCache::new(config.max_cache_size_mb * 1024 * 1024))
        } else {
            None
        };

        Self {
            config,
            tracer: GraphTracer::new(),
            compiler: JitCompiler::with_config(compiler_config),
            optimizer: GraphOptimizer::with_config(optimizer_config),
            executor: GradientExecutor::with_config(exec_config),
            cache,
        }
    }
}

impl DifferentiationAlgorithm for ReverseModeAlgorithm {
    type Config = ReverseModeConfig;
    type Trace = Graph;
    type Compiled = CompiledFunction;

    fn new(config: Self::Config) -> Self {
        Self::new(config)
    }

    fn trace(&mut self, ctx: &mut GradientContext) -> DiffResult<Self::Trace> {
        // Trace the model execution to build computation graph
        let graph = self.tracer.trace_from_context(ctx)?;
        Ok(graph)
    }

    fn compile(&mut self, mut trace: Self::Trace) -> DiffResult<Self::Compiled> {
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

        // Check cache if enabled
        if let Some(ref cache) = self.cache {
            let signature = ModelSignature::from_graph(&trace)
                .with_optimization_level(format!("{:?}", self.compiler.optimization_level()));

            // Try to get from cache or compile
            let compile_fn = || {
                // Compile to machine code (graph is already optimized)
                self.compiler.compile_graph(&trace)
            };

            // Get from cache or compile
            match cache.get_or_compile(&signature, compile_fn) {
                Ok(cached) => Ok((*cached).clone()),
                Err(e) => Err(e),
            }
        } else {
            // No cache - compile directly
            let compiled = self.compiler.compile_graph(&trace)?;
            Ok(compiled)
        }
    }

    fn execute(&self, compiled: &Self::Compiled, params: &[f64]) -> DiffResult<(f64, Vec<f64>)> {
        // Execute the compiled function
        self.executor.execute(compiled, params)
    }

    fn name(&self) -> &'static str {
        "reverse_mode"
    }

    fn supports_model(&self, complexity: ModelComplexity) -> bool {
        // Reverse mode is best for all complexity levels
        matches!(
            complexity,
            ModelComplexity::Simple | ModelComplexity::Moderate | ModelComplexity::Complex
        )
    }
}

// Re-export CompiledFunction from compile module
// (already exported above)
