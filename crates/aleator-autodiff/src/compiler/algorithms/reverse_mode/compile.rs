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
            // TEMPORARY FIX: Disable caching to investigate memory corruption
            // The cache might be causing JIT function pointers to be shared unsafely
            cache: None,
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

        // Extract parameter constraints from the graph
        let parameter_constraints = Self::extract_parameter_constraints(graph);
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
                parameter_constraints,
            })
        } else {
            // No cache - compile directly with fresh JIT module for safety
            tracing::debug!("Creating fresh JIT compiler for memory safety");
            
            // CRITICAL MEMORY SAFETY FIX: Create a completely fresh JIT compiler
            // to prevent memory corruption from module reuse
            let mut fresh_compiler = IrCraneliftCompiler::new(&self.config);
            let compiled = fresh_compiler.compile(graph);

            // Wrap in our compiled function type
            Ok(CompiledFunction {
                inner: Arc::new(compiled),
                num_parameters: graph.num_parameters,
                optimization_level: self.optimization_level,
                parameter_constraints,
            })
        }
    }

    /// Get cache statistics if caching is enabled.
    pub fn cache_stats(&self) -> Option<crate::runtime::cache::CacheStats> {
        None // Cache disabled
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

    /// Extract parameter constraints from a graph.
    ///
    /// Returns a vector where index i contains the constraint for parameter i.
    fn extract_parameter_constraints(graph: &Graph) -> Vec<crate::compiler::shared::ir::Constraint> {
        use crate::compiler::shared::ir::{Constraint, Node};

        let mut constraints = vec![Constraint::Unconstrained; graph.num_parameters];

        for node in graph.nodes.values() {
            if let Node::Parameter { index, constraint } = node
                && *index < constraints.len()
            {
                constraints[*index] = *constraint;
            }
        }

        constraints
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
    /// Constraints for each parameter (for transform between constrained/unconstrained spaces).
    pub(super) parameter_constraints: Vec<crate::compiler::shared::ir::Constraint>,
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

    /// Transform parameters from unconstrained to constrained space.
    ///
    /// This applies the appropriate transforms based on parameter constraints:
    /// - Unconstrained: identity (no transform)
    /// - Positive: exp transform
    /// - `UnitInterval`: sigmoid transform
    ///
    /// # Panics
    ///
    /// Panics if the parameter count doesn't match the expected number.
    pub fn transform_to_constrained(&self, unconstrained_params: &[f64]) -> Vec<f64> {
        assert_eq!(
            unconstrained_params.len(),
            self.num_parameters,
            "Parameter count mismatch"
        );

        unconstrained_params
            .iter()
            .zip(&self.parameter_constraints)
            .map(|(&x, &constraint)| match constraint {
                crate::compiler::shared::ir::Constraint::Unconstrained => x,
                crate::compiler::shared::ir::Constraint::Positive => x.exp(),
                crate::compiler::shared::ir::Constraint::UnitInterval => {
                    1.0 / (1.0 + (-x).exp()) // sigmoid
                }
            })
            .collect()
    }

    /// Transform parameters from constrained to unconstrained space.
    ///
    /// This applies the inverse transforms:
    /// - Unconstrained: identity (no transform)
    /// - Positive: log transform
    /// - `UnitInterval`: logit transform
    ///
    /// # Panics
    ///
    /// Panics if the parameter count doesn't match the expected number.
    pub fn transform_to_unconstrained(&self, constrained_params: &[f64]) -> Vec<f64> {
        assert_eq!(
            constrained_params.len(),
            self.num_parameters,
            "Parameter count mismatch"
        );

        constrained_params
            .iter()
            .zip(&self.parameter_constraints)
            .map(|(&x, &constraint)| match constraint {
                crate::compiler::shared::ir::Constraint::Unconstrained => x,
                crate::compiler::shared::ir::Constraint::Positive => {
                    if x <= 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        x.ln()
                    }
                }
                crate::compiler::shared::ir::Constraint::UnitInterval => {
                    if x <= 0.0 || x >= 1.0 {
                        // Clamp to avoid infinities
                        if x <= 0.0 { f64::NEG_INFINITY } else { f64::INFINITY }
                    } else {
                        (x / (1.0 - x)).ln() // logit
                    }
                }
            })
            .collect()
    }

    /// Get the constraints for each parameter.
    pub fn parameter_constraints(&self) -> &[crate::compiler::shared::ir::Constraint] {
        &self.parameter_constraints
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
        builder.mark_as_direct_output(y);

        let graph = builder.build().unwrap();
        let compiled = compiler.compile_graph(&graph).unwrap();

        assert_eq!(compiled.num_parameters(), 1);
    }
}
