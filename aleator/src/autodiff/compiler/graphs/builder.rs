//! Compiler that generates machine code from computation graphs.
//!
//! This module implements Phase 4 of the autodiff system: compiling computation
//! graphs into efficient machine code for gradient evaluation. Following the
//! "Simple Made Easy" principle, we separate graph traversal from code generation.

use super::graph::ComputationGraph;
use crate::autodiff::infrastructure::errors::AutodiffError;

/// Compiled function for gradient computation.
///
/// This wraps the graph-compiled gradient function and provides
/// a simple interface for computing gradients.
#[derive(Clone)]
pub struct CompiledGradient {
    /// The compiled gradient function
    inner: super::super::jit::graph_compiler::GraphCompiledGradient,
    /// Number of parameters in the model
    num_params: usize,
}

impl CompiledGradient {
    /// Compute log probability and gradients.
    ///
    /// # Panics
    /// Panics if the parameter count doesn't match the expected number.
    pub fn compute(&self, params: &[f64]) -> (f64, Vec<f64>) {
        assert_eq!(
            params.len(),
            self.num_params,
            "Parameter count mismatch: expected {}, got {}",
            self.num_params,
            params.len()
        );

        self.inner.compute(params)
    }

    /// Get the number of parameters this compiled function expects.
    pub fn num_parameters(&self) -> usize {
        self.num_params
    }
}

/// Graph compiler that produces executable gradient functions.
///
/// This compiler takes computation graphs and generates efficient machine code
/// for evaluating log probabilities and gradients.
pub struct Compiler {
    /// Backend compiler for generating machine code
    backend: super::super::jit::graph_compiler::CraneliftGraphCompiler,
}

impl Compiler {
    /// Create a new compiler with default configuration.
    pub fn new() -> Self {
        Self {
            backend: super::super::jit::graph_compiler::CraneliftGraphCompiler::default(),
        }
    }

    /// Compile a computation graph into an executable gradient function.
    ///
    /// # Errors
    /// Returns error if compilation fails.
    pub fn compile(&mut self, graph: &ComputationGraph) -> Result<CompiledGradient, AutodiffError> {
        let compiled = self.backend.compile(graph);

        Ok(CompiledGradient {
            inner: compiled,
            num_params: graph.num_parameters(),
        })
    }
}

impl Default for Compiler {
    fn default() -> Self {
        Self::new()
    }
}
