//! Compilation stage for reverse-mode autodiff - NEW IMPLEMENTATION.
//!
//! This module generates optimized machine code from computation graphs
//! using the Cranelift JIT compiler, working directly with the new IR.

use std::sync::Arc;
use tracing::trace;

use crate::compiler::config::{CompilerConfig, OptLevel};
use crate::compiler::jit::ir_compiler::{GraphCompiledGradient, IrCraneliftCompiler};
use crate::compiler::shared::ir::Graph;
use crate::infrastructure::errors::AutodiffError;
use crate::runtime::cache::{CompiledFunction as CachedFunction, FunctionCache, ModelSignature};

/// JIT compiler for reverse-mode automatic differentiation.
///
/// This compiler takes computation graphs and generates optimized
/// machine code for gradient computation using Cranelift.
///
/// # Caching
///
/// The compiler maintains a cache of compiled functions to avoid
/// recompilation of the same model structure. This is particularly
/// beneficial for:
/// - Parallel MCMC chains running the same model
/// - Warm-start scenarios
/// - Repeated evaluations during hyperparameter tuning
pub struct JitCompiler {
    /// The underlying Cranelift compiler.
    cranelift: IrCraneliftCompiler,
    /// Optimization level for code generation.
    optimization_level: OptLevel,
    /// Configuration for the compiler.
    #[allow(dead_code)] // Will be used when we implement more optimization features
    config: CompilerConfig,
    /// Function cache for avoiding recompilation.
    cache: Option<Arc<FunctionCache>>,
}

impl JitCompiler {
    /// Create a new JIT compiler with default configuration.
    pub fn new() -> Self {
        let config = CompilerConfig::fast();
        Self {
            cranelift: IrCraneliftCompiler::new(&config),
            optimization_level: config.opt_level,
            config,
            cache: Some(Arc::new(FunctionCache::new())),
        }
    }

    /// Create a new JIT compiler with specified configuration.
    pub fn with_config(config: CompilerConfig) -> Self {
        Self {
            cranelift: IrCraneliftCompiler::new(&config),
            optimization_level: config.opt_level,
            config,
            cache: Some(Arc::new(FunctionCache::new())),
        }
    }

    /// Create a new JIT compiler with a shared cache.
    ///
    /// This allows multiple compilers to share the same cache,
    /// which is useful for parallel chains.
    pub fn with_shared_cache(config: CompilerConfig, cache: Arc<FunctionCache>) -> Self {
        Self {
            cranelift: IrCraneliftCompiler::new(&config),
            optimization_level: config.opt_level,
            config,
            cache: Some(cache),
        }
    }

    /// Create a new JIT compiler without caching.
    ///
    /// This is useful for testing or when models are known to be unique.
    pub fn without_cache(config: CompilerConfig) -> Self {
        Self {
            cranelift: IrCraneliftCompiler::new(&config),
            optimization_level: config.opt_level,
            config,
            cache: None,
        }
    }

    /// Compile a computation graph into machine code.
    ///
    /// This generates optimized native code for computing both the
    /// log probability and its gradients with respect to all parameters.
    ///
    /// If caching is enabled, the compiler will first check if a compiled
    /// function already exists for this model structure. This avoids
    /// recompilation for repeated evaluations.
    ///
    /// # Errors
    /// Returns error if:
    /// - Graph validation fails
    /// - Cranelift compilation fails
    /// - Memory allocation fails
    pub fn compile_graph(&mut self, graph: &Graph) -> Result<CompiledFunction, AutodiffError> {
        trace!("JitCompiler::compile_graph called with {} nodes", graph.nodes.len());
        trace!(
            "Graph has parameter NodeId(0)? {}",
            graph.nodes.contains_key(&crate::compiler::shared::ir::NodeId(0))
        );
        // Check cache if enabled
        if let Some(cache) = &self.cache {
            // Compute model signature for cache lookup
            let signature = ModelSignature::from_graph(graph, self.optimization_level);

            // Try to get from cache or compile
            let cached = cache.get_or_compile(&signature, || {
                // Compile the graph
                let compiled = self.cranelift.compile(graph);

                // Estimate size for cache eviction
                let size_bytes = signature.estimate_size_bytes();

                Ok(CachedFunction {
                    function: compiled,
                    size_bytes,
                })
            })?;

            // Wrap in our compiled function type
            Ok(CompiledFunction {
                inner: Arc::new(cached.function.clone()),
                num_parameters: graph.num_parameters,
                optimization_level: self.optimization_level,
            })
        } else {
            // No cache - compile directly
            let compiled = self.cranelift.compile(graph);

            // Wrap in our compiled function type
            Ok(CompiledFunction {
                inner: Arc::new(compiled),
                num_parameters: graph.num_parameters,
                optimization_level: self.optimization_level,
            })
        }
    }

    /// Get cache statistics if caching is enabled.
    pub fn cache_stats(&self) -> Option<crate::runtime::cache::CacheStats> {
        self.cache.as_ref().map(|c| c.stats())
    }

    /// Clear the function cache if enabled.
    pub fn clear_cache(&self) {
        if let Some(cache) = &self.cache {
            cache.clear();
        }
    }

    /// Get the optimization level.
    pub fn optimization_level(&self) -> OptLevel {
        self.optimization_level
    }
}

impl Default for JitCompiler {
    fn default() -> Self {
        Self::new()
    }
}

/// A compiled gradient function ready for execution.
#[derive(Clone)]
pub struct CompiledFunction {
    /// The compiled function.
    pub(super) inner: Arc<GraphCompiledGradient>,
    /// Number of parameters expected.
    pub(super) num_parameters: usize,
    /// Optimization level used.
    pub(super) optimization_level: OptLevel,
}

impl CompiledFunction {
    /// Compute log probability and gradients.
    ///
    /// # Panics
    /// Panics if the parameter count doesn't match.
    pub fn compute(&self, params: &[f64]) -> (f64, Vec<f64>) {
        assert_eq!(
            params.len(),
            self.num_parameters,
            "Parameter count mismatch: expected {}, got {}",
            self.num_parameters,
            params.len()
        );

        self.inner.compute(params)
    }

    /// Get the number of parameters this function expects.
    pub fn num_parameters(&self) -> usize {
        self.num_parameters
    }

    /// Get the optimization level used for compilation.
    pub fn optimization_level(&self) -> OptLevel {
        self.optimization_level
    }

    /// Estimate the size of this compiled function in bytes.
    pub fn size_bytes(&self) -> usize {
        // Rough estimate: base overhead + per-parameter overhead
        std::mem::size_of::<GraphCompiledGradient>() + self.num_parameters * 32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::shared::ir::{Constraint, GraphBuilder, OpType};

    #[test]
    fn test_compiler_creation() {
        let compiler = JitCompiler::new();
        assert_eq!(compiler.optimization_level(), OptLevel::Maximum);
    }

    #[test]
    fn test_compiler_with_config() {
        let config = CompilerConfig::debug();
        let compiler = JitCompiler::with_config(config);
        assert_eq!(compiler.optimization_level(), OptLevel::Debug);
    }

    #[test]
    fn test_simple_graph_compilation() {
        let mut compiler = JitCompiler::new();
        let mut builder = GraphBuilder::new();

        // Simple graph: y = x + 2
        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let two = builder.add_constant(2.0);
        let y = builder.add_operation(OpType::Add, vec![x, two]);
        builder.mark_output(y);

        let graph = builder.build().unwrap();
        let compiled = compiler.compile_graph(&graph).unwrap();

        assert_eq!(compiled.num_parameters(), 1);
    }
}
