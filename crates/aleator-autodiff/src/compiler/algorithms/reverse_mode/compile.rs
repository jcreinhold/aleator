//! Compilation stage for reverse-mode autodiff.
//!
//! This module generates optimized machine code from computation graphs
//! using the Cranelift JIT compiler.

use tracing::trace;

use crate::compiler::config::{CompilerConfig, OptLevel};
use crate::compiler::jit::ir_compiler::{GraphCompiledGradient, IrCraneliftCompiler};
use crate::compiler::shared::ir::Graph;
use crate::infrastructure::errors::AutodiffError;

/// JIT compiler for reverse-mode automatic differentiation.
///
/// This compiler takes computation graphs and generates optimized
/// machine code for gradient computation using Cranelift.
///
/// # Memory Safety
///
/// Each compilation creates a fresh JIT context to ensure memory isolation.
/// No function pointers are cached or shared between executions.
pub struct JitCompiler {
    /// Configuration for the compiler.
    config: CompilerConfig,
    /// Optimization level for code generation.
    optimization_level: OptLevel,
}

impl JitCompiler {
    /// Create a new JIT compiler with default configuration.
    pub fn new() -> Self {
        let config = CompilerConfig::fast();
        Self {
            optimization_level: config.opt_level,
            config,
        }
    }

    /// Create a new JIT compiler with specified configuration.
    pub fn with_config(config: CompilerConfig) -> Self {
        Self {
            optimization_level: config.opt_level,
            config,
        }
    }

    /// Compile a computation graph into machine code.
    ///
    /// This generates optimized native code for computing both the
    /// log probability and its gradients with respect to all parameters.
    ///
    /// # Memory Safety
    ///
    /// Creates a fresh JIT compiler for each compilation to prevent
    /// memory corruption from module reuse.
    ///
    /// # Errors
    /// Returns error if:
    /// - Graph validation fails
    /// - Cranelift compilation fails
    /// - Memory allocation fails
    pub fn compile_graph(&mut self, graph: &Graph) -> Result<CompiledFunction, AutodiffError> {
        trace!("JitCompiler::compile_graph called with {} nodes", graph.nodes.len());

        // Extract parameter constraints from the graph
        let parameter_constraints = Self::extract_parameter_constraints(graph);

        // CRITICAL MEMORY SAFETY: Create a completely fresh JIT compiler
        // to prevent memory corruption from module reuse
        tracing::debug!("Creating fresh JIT compiler for memory safety");
        let mut fresh_compiler = IrCraneliftCompiler::new(&self.config);
        let compiled = fresh_compiler.compile(graph);

        // Return the compiled function
        Ok(CompiledFunction {
            inner: compiled,
            num_parameters: graph.num_parameters,
            optimization_level: self.optimization_level,
            parameter_constraints,
        })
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
///
/// # Memory Safety
///
/// This struct owns the compiled function directly without Arc,
/// preventing shared JIT pointers that cause memory corruption.
pub struct CompiledFunction {
    /// The compiled function (owned, not shared).
    inner: GraphCompiledGradient,
    /// Number of parameters expected.
    num_parameters: usize,
    /// Optimization level used.
    optimization_level: OptLevel,
    /// Constraints for each parameter (for transform between constrained/unconstrained spaces).
    parameter_constraints: Vec<crate::compiler::shared::ir::Constraint>,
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

    /// Transform parameters from unconstrained to constrained space.
    ///
    /// This applies the appropriate transforms based on parameter constraints:
    /// - Unconstrained: identity (no transform)
    /// - Positive: exponential transform
    /// - `UnitInterval`: sigmoid transform
    ///
    /// # Panics
    /// Panics if the parameter count doesn't match expected parameters.
    pub fn transform_to_constrained(&self, unconstrained: &[f64]) -> Vec<f64> {
        use crate::compiler::shared::ir::Constraint;

        assert_eq!(unconstrained.len(), self.num_parameters);

        unconstrained
            .iter()
            .zip(&self.parameter_constraints)
            .map(|(&value, &constraint)| match constraint {
                Constraint::Unconstrained => value,
                Constraint::Positive => value.exp(),
                Constraint::UnitInterval => 1.0 / (1.0 + (-value).exp()),
            })
            .collect()
    }

    /// Transform parameters from constrained to unconstrained space.
    ///
    /// This applies the inverse transforms:
    /// - Unconstrained: identity (no transform)  
    /// - Positive: logarithm
    /// - `UnitInterval`: logit transform
    ///
    /// # Panics
    /// Panics if the parameter count doesn't match expected parameters.
    pub fn transform_to_unconstrained(&self, constrained: &[f64]) -> Vec<f64> {
        use crate::compiler::shared::ir::Constraint;

        assert_eq!(constrained.len(), self.num_parameters);

        constrained
            .iter()
            .zip(&self.parameter_constraints)
            .map(|(&value, &constraint)| match constraint {
                Constraint::Unconstrained => value,
                Constraint::Positive => value.ln(),
                Constraint::UnitInterval => (value / (1.0 - value)).ln(),
            })
            .collect()
    }
}
