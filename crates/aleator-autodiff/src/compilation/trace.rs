//! Tracing stage for reverse-mode autodiff - NEW IMPLEMENTATION.
//!
//! This module works directly with the new IR format without any legacy conversions.

use fxhash::FxHashMap;

use crate::api::GradientContext;
use crate::compiler::shared::ir::{ComputationPattern, Graph, Node, NodeId};
use crate::infrastructure::errors::AutodiffError;

/// Traces model execution to build computation graphs.
///
/// The `GraphTracer` is responsible for:
/// - Extracting graphs from `GradientContext` recordings
/// - Optimizing graph structure during construction
/// - Validating the resulting graph
pub struct GraphTracer {
    /// Cache for constant deduplication.
    constant_cache: FxHashMap<OrderedFloat, NodeId>,
}

/// Wrapper for f64 that implements Eq and Hash for use in `HashMap`.
#[derive(Debug, Clone, Copy)]
struct OrderedFloat(f64);

impl PartialEq for OrderedFloat {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for OrderedFloat {}

impl std::hash::Hash for OrderedFloat {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl GraphTracer {
    /// Create a new graph tracer.
    pub fn new() -> Self {
        Self {
            constant_cache: FxHashMap::default(),
        }
    }

    /// Trace a model execution from a gradient context.
    ///
    /// This extracts the computation graph from the context's recordings
    /// and optimizes it for reverse-mode AD.
    ///
    /// # Errors
    /// Returns error if:
    /// - Context is not in recording mode
    /// - Graph extraction fails
    /// - Graph validation fails
    pub fn trace_from_context(&mut self, ctx: &mut GradientContext) -> Result<Graph, AutodiffError> {
        // Ensure context is in recording mode
        if !ctx.is_recording() {
            return Err(AutodiffError::Trace(
                "Context must be in recording mode for tracing".to_string(),
            ));
        }

        // Complete any pending trace operations
        ctx.complete_tracing()?;

        // Extract the graph directly from context (already in new IR format)
        let mut graph = ctx.build_graph()?;

        // Optimize the graph
        self.optimize_graph(&mut graph);

        // Validate the graph
        graph.validate().map_err(|e| AutodiffError::Graph(e.to_string()))?;

        Ok(graph)
    }

    /// Optimize a graph for reverse-mode AD.
    fn optimize_graph(&mut self, graph: &mut Graph) {
        // Deduplicate constants
        self.deduplicate_constants(graph);

        // TODO: Additional optimizations can be added here
        // - Common subexpression elimination
        // - Dead code elimination
        // - Algebraic simplification
    }

    /// Deduplicate constant nodes in the graph.
    fn deduplicate_constants(&mut self, graph: &mut Graph) {
        self.constant_cache.clear();
        let mut replacements: FxHashMap<NodeId, NodeId> = FxHashMap::default();

        // Find duplicate constants
        for (&id, node) in &graph.nodes {
            if let Node::Constant(value) = node {
                let ordered_val = OrderedFloat(*value);
                if let Some(&existing_id) = self.constant_cache.get(&ordered_val) {
                    replacements.insert(id, existing_id);
                } else {
                    self.constant_cache.insert(ordered_val, id);
                }
            }
        }

        // Update references in operation nodes
        for node in graph.nodes.values_mut() {
            if let Node::Operation { inputs, .. } = node {
                for input in inputs {
                    if let Some(&replacement) = replacements.get(input) {
                        *input = replacement;
                    }
                }
            }
        }

        // Update pattern-specific node references
        match &mut graph.pattern {
            crate::compiler::shared::ir::ComputationPattern::DirectOutput { output_node } => {
                if let Some(&replacement) = replacements.get(output_node) {
                    *output_node = replacement;
                }
            }
            crate::compiler::shared::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                for term in log_pdf_terms {
                    if let Some(&replacement) = replacements.get(term) {
                        *term = replacement;
                    }
                }
            }
        }

        // Update pattern outputs with replacements
        match &mut graph.pattern {
            ComputationPattern::DirectOutput { output_node } => {
                if let Some(&replacement) = replacements.get(output_node) {
                    *output_node = replacement;
                }
            }
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                for term in log_pdf_terms {
                    if let Some(&replacement) = replacements.get(term) {
                        *term = replacement;
                    }
                }
            }
        }

        // Update dependency edges
        for deps in graph.dependents.values_mut() {
            for dep in deps {
                if let Some(&replacement) = replacements.get(dep) {
                    *dep = replacement;
                }
            }
        }

        for deps in graph.dependencies.values_mut() {
            for dep in deps {
                if let Some(&replacement) = replacements.get(dep) {
                    *dep = replacement;
                }
            }
        }

        // Remove duplicate nodes
        for &dup_id in replacements.keys() {
            graph.nodes.remove(&dup_id);
            graph.dependents.remove(&dup_id);
            graph.dependencies.remove(&dup_id);
        }
    }
}

impl Default for GraphTracer {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics about trace optimization.
#[derive(Debug, Default, Clone)]
pub struct OptimizationStats {
    /// Number of duplicate constants removed.
    pub constants_deduplicated: usize,
    /// Number of common subexpressions eliminated.
    pub cse_eliminations: usize,
    /// Number of dead nodes removed.
    pub dead_nodes_removed: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::shared::ir::GraphBuilder;

    #[test]
    fn test_graph_tracer_creation() {
        let tracer = GraphTracer::new();
        assert!(tracer.constant_cache.is_empty());
    }

    #[test]
    fn test_ordered_float_equality() {
        let a = OrderedFloat(1.0);
        let b = OrderedFloat(1.0);
        let c = OrderedFloat(2.0);

        assert_eq!(a, b);
        assert_ne!(a, c);

        // Test NaN handling
        let nan1 = OrderedFloat(f64::NAN);
        let nan2 = OrderedFloat(f64::NAN);
        // NaN with same bit pattern should be equal
        assert_eq!(nan1, nan2);
        // Different NaN bit patterns won't be equal
        // But same NaN should equal itself
        assert_eq!(nan1.0.to_bits(), nan2.0.to_bits());
    }

    #[test]
    fn test_constant_deduplication() {
        let mut tracer = GraphTracer::new();
        let mut builder = GraphBuilder::new();

        // Create graph with duplicate constants
        let c1 = builder.add_constant(1.0);
        let c2 = builder.add_constant(1.0); // Duplicate
        let c3 = builder.add_constant(2.0);
        let x = builder.add_parameter(0, crate::compiler::shared::ir::Constraint::Unconstrained);

        // Use the constants
        let op1 = builder.add_operation(crate::compiler::shared::ir::OpType::Add, vec![x, c1]);
        let op2 = builder.add_operation(crate::compiler::shared::ir::OpType::Add, vec![x, c2]);
        let op3 = builder.add_operation(crate::compiler::shared::ir::OpType::Add, vec![op1, op2]);
        builder.mark_as_direct_output(op3);

        let mut graph = builder.build().unwrap();
        let initial_node_count = graph.nodes.len();

        // Deduplicate constants
        tracer.deduplicate_constants(&mut graph);

        // Should have removed one duplicate constant
        assert_eq!(graph.nodes.len(), initial_node_count - 1);

        // c2 should have been replaced with c1 in operations
        // Both op1 and op2 should now reference the same constant
        if let Node::Operation { inputs, .. } = graph.get_node(op2).unwrap() {
            assert_eq!(inputs[1], c1); // c2 replaced with c1
        }

        // c3 should still exist
        assert!(graph.get_node(c3).is_some());
    }
}
