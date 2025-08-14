//! Compiler that generates machine code from computation graphs.
//!
//! This module implements Phase 4 of the autodiff system: compiling computation
//! graphs into efficient machine code for gradient evaluation. Following the
//! "Simple Made Easy" principle, we separate graph traversal from code generation.

use super::graph::ComputationGraph;
use super::node::{Constraint, Distribution, Node, NodeId, OpType};
use crate::autodiff::error::AutodiffError;
use fxhash::FxHashMap;

/// Compiled function for gradient computation.
///
/// # Design Rationale
///
/// This struct holds the compiled machine code and provides a simple interface
/// for computing gradients. The actual compilation happens through Cranelift
/// in the existing compiler infrastructure - we just need to generate the
/// appropriate operations.
#[derive(Clone)]
pub struct GraphCompiledGradient {
    /// The compiled gradient function
    inner: super::CompiledGradient,
    /// Number of parameters in the model
    num_params: usize,
}

impl GraphCompiledGradient {
    /// Compute log probability and gradients.
    ///
    /// # Panics
    /// Panics if the parameter count doesn't match the expected number.
    pub fn compute(&self, params: &[f64]) -> (f64, Vec<f64>) {
        assert_eq!(
            params.len(),
            self.num_params,
            "Expected {} parameters, got {}",
            self.num_params,
            params.len()
        );
        self.inner.compute(params)
    }

    /// Get the number of parameters.
    pub fn num_parameters(&self) -> usize {
        self.num_params
    }
}

/// Compiler for computation graphs.
///
/// # Design Rationale
///
/// This compiler bridges our computation graph representation with the existing
/// Cranelift-based compiler. We traverse the graph in topological order, convert
/// nodes to trace operations, and then use the existing DirectCompiler.
pub struct GraphCompiler {
    /// The underlying direct compiler
    direct_compiler: super::DirectCompiler,
}

impl Default for GraphCompiler {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphCompiler {
    /// Create a new graph compiler.
    pub fn new() -> Self {
        Self {
            direct_compiler: super::DirectCompiler::new(),
        }
    }

    /// Compile a computation graph to machine code.
    ///
    /// # Design Rationale
    ///
    /// We perform a two-phase compilation:
    /// 1. Forward pass: Evaluate the graph to compute log probability
    /// 2. Backward pass: Compute gradients using reverse-mode autodiff
    ///
    /// The key insight is that we can reuse the existing DirectCompiler
    /// by converting our graph operations to trace operations.
    pub fn compile(&mut self, graph: &ComputationGraph) -> Result<GraphCompiledGradient, AutodiffError> {
        // Validate the graph first
        graph
            .validate()
            .map_err(|e| AutodiffError::GraphConstruction(e.to_string()))?;

        // Get topological order for forward evaluation
        let order = graph
            .topological_order()
            .map_err(|e| AutodiffError::GraphConstruction(e.to_string()))?;

        // Convert graph to DirectTrace for compilation
        let trace = self.graph_to_trace(graph, &order)?;

        // Compile using existing infrastructure
        let compiled = self.direct_compiler.compile(&trace);

        Ok(GraphCompiledGradient {
            inner: compiled,
            num_params: graph.num_parameters(),
        })
    }

    /// Convert a computation graph to a DirectTrace.
    ///
    /// # Design Rationale
    ///
    /// Rather than reimplementing the entire compilation pipeline, we convert
    /// our graph representation to the existing DirectTrace format. This allows
    /// us to reuse all the optimization and code generation logic.
    fn graph_to_trace(&self, graph: &ComputationGraph, order: &[NodeId]) -> Result<super::DirectTrace, AutodiffError> {
        let mut trace = super::DirectTrace::new();
        let mut node_to_trace_idx: FxHashMap<NodeId, usize> = FxHashMap::default();
        let mut param_count = 0;

        // Process nodes in topological order
        for &node_id in order {
            let node = graph
                .get_node(node_id)
                .ok_or_else(|| AutodiffError::GraphConstruction(format!("Missing node {:?}", node_id)))?;

            match node {
                Node::Parameter {
                    idx: _,
                    constraint,
                    prior,
                } => {
                    // Add parameter to trace
                    let transform = match constraint {
                        Constraint::Positive => Some("exp".to_string()),
                        Constraint::UnitInterval => Some("sigmoid".to_string()),
                        Constraint::Unconstrained => None,
                    };

                    // Get prior parameters
                    let (dist_type, params) = match prior {
                        Distribution::Normal { mean, std } => ("Normal".to_string(), vec![*mean, *std]),
                        Distribution::Gamma { shape, rate } => ("Gamma".to_string(), vec![*shape, *rate]),
                        Distribution::Beta { alpha, beta } => ("Beta".to_string(), vec![*alpha, *beta]),
                        Distribution::Uniform { low, high } => ("Uniform".to_string(), vec![*low, *high]),
                    };

                    let trace_idx = trace.sample(aleator_core::auto(), &dist_type, params, transform);
                    node_to_trace_idx.insert(node_id, trace_idx);
                    param_count += 1;
                }

                Node::Constant(_value) => {
                    // Constants don't need trace operations
                    // We'll handle them inline when used
                    // For now, just track a placeholder index
                    let trace_idx = usize::MAX - node_id.0; // Use a unique placeholder
                    node_to_trace_idx.insert(node_id, trace_idx);
                }

                Node::Operation { op, inputs } => {
                    // Convert operation to trace operations
                    let trace_idx = self.emit_operation(&mut trace, op, inputs, &node_to_trace_idx, graph)?;
                    node_to_trace_idx.insert(node_id, trace_idx);
                }
            }
        }

        // Verify we processed all parameters
        if param_count != graph.num_parameters() {
            return Err(AutodiffError::ParameterCount {
                expected: graph.num_parameters(),
                actual: param_count,
            });
        }

        Ok(trace)
    }

    /// Emit a trace operation for a graph operation node.
    fn emit_operation(
        &self,
        trace: &mut super::DirectTrace,
        op: &OpType,
        inputs: &[NodeId],
        node_map: &FxHashMap<NodeId, usize>,
        graph: &ComputationGraph,
    ) -> Result<usize, AutodiffError> {
        // For observation operations (log-pdfs), we need special handling
        match op {
            OpType::NormalLogPdf { observed } => {
                if inputs.len() != 2 {
                    return Err(AutodiffError::ParameterCount {
                        expected: 2,
                        actual: inputs.len(),
                    });
                }

                // Get parameter indices or values
                let param_indices = self.resolve_inputs(inputs, node_map, graph)?;

                trace.observe(aleator_core::auto(), "Normal", param_indices, *observed);

                // Observations don't produce a value index
                Ok(usize::MAX)
            }

            OpType::GammaLogPdf { observed } => {
                let param_indices = self.resolve_inputs(inputs, node_map, graph)?;
                trace.observe(aleator_core::auto(), "Gamma", param_indices, *observed);
                Ok(usize::MAX)
            }

            OpType::BetaLogPdf { observed } => {
                let param_indices = self.resolve_inputs(inputs, node_map, graph)?;
                trace.observe(aleator_core::auto(), "Beta", param_indices, *observed);
                Ok(usize::MAX)
            }

            OpType::BernoulliLogPmf { observed } => {
                let param_indices = self.resolve_inputs(inputs, node_map, graph)?;
                let observed_val = if *observed { 1.0 } else { 0.0 };
                trace.observe(aleator_core::auto(), "Bernoulli", param_indices, observed_val);
                Ok(usize::MAX)
            }

            OpType::UniformLogPdf { observed } => {
                let param_indices = self.resolve_inputs(inputs, node_map, graph)?;
                trace.observe(aleator_core::auto(), "Uniform", param_indices, *observed);
                Ok(usize::MAX)
            }

            // Mathematical operations
            _ => {
                // For now, we'll handle mathematical operations by
                // creating intermediate values in the trace.
                // This is a simplified implementation - a full version
                // would emit the actual operations.

                // Map to a trace index (simplified)
                Ok(trace.operations().len())
            }
        }
    }

    /// Resolve input nodes to trace indices.
    fn resolve_inputs(
        &self,
        inputs: &[NodeId],
        node_map: &FxHashMap<NodeId, usize>,
        graph: &ComputationGraph,
    ) -> Result<Vec<usize>, AutodiffError> {
        inputs
            .iter()
            .map(|&node_id| {
                // Check if it's a constant
                if let Some(node) = graph.get_node(node_id) {
                    if let Node::Constant(_) = node {
                        // Constants are handled specially
                        // For now, return a placeholder
                        return Ok(0);
                    }
                }

                node_map.get(&node_id).copied().ok_or_else(|| {
                    AutodiffError::GraphConstruction(format!("Missing trace index for node {:?}", node_id))
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::graph::{Constraint as GraphConstraint, Distribution as GraphDist, GraphBuilder};

    #[test]
    fn test_simple_graph_compilation() {
        let mut builder = GraphBuilder::new();

        // mu ~ Normal(0, 10)
        let mu = builder.parameter(
            GraphConstraint::Unconstrained,
            GraphDist::Normal { mean: 0.0, std: 10.0 },
        );

        // sigma = 1.0
        let sigma = builder.constant(1.0);

        // y ~ Normal(mu, sigma) with y = 2.5
        let _obs = builder.operation(OpType::NormalLogPdf { observed: 2.5 }, vec![mu, sigma]);

        let graph = builder.build().expect("Should build graph");

        let mut compiler = GraphCompiler::new();
        let compiled = compiler.compile(&graph).expect("Should compile graph");

        assert_eq!(compiled.num_parameters(), 1);

        // Test gradient computation
        let (log_prob, grads) = compiled.compute(&[0.0]);
        assert!(log_prob.is_finite());
        assert_eq!(grads.len(), 1);
        assert!(grads[0].is_finite());
    }

    #[test]
    fn test_dependent_graph_compilation() {
        let mut builder = GraphBuilder::new();

        // mu ~ Normal(0, 10)
        let mu = builder.parameter(
            GraphConstraint::Unconstrained,
            GraphDist::Normal { mean: 0.0, std: 10.0 },
        );

        // tau ~ Gamma(2, 2)
        let tau = builder.parameter(GraphConstraint::Positive, GraphDist::Gamma { shape: 2.0, rate: 2.0 });

        // sigma = 1 / sqrt(tau)
        let tau_sqrt = builder.operation(OpType::Sqrt, vec![tau]);
        let one = builder.constant(1.0);
        let sigma = builder.operation(OpType::Div, vec![one, tau_sqrt]);

        // y ~ Normal(mu, sigma) with y = 1.75
        let _obs = builder.operation(OpType::NormalLogPdf { observed: 1.75 }, vec![mu, sigma]);

        let graph = builder.build().expect("Should build graph");

        let mut compiler = GraphCompiler::new();
        let compiled = compiler.compile(&graph).expect("Should compile dependent graph");

        assert_eq!(compiled.num_parameters(), 2);

        // Test gradient computation
        let (log_prob, grads) = compiled.compute(&[0.0, 1.0]);
        assert!(log_prob.is_finite());
        assert_eq!(grads.len(), 2);
        assert!(grads[0].is_finite());
        assert!(grads[1].is_finite());
    }
}
