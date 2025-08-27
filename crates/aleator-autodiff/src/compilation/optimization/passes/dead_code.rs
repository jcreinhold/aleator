//! Dead code elimination optimization.
//!
//! This pass removes nodes that don't contribute to the computation result.

use super::OptimizationPass;
use crate::infrastructure::ir::{ComputationPattern, Graph, Node, NodeId};
use fxhash::FxHashSet;

/// Optimization pass that removes unreachable nodes from the graph.
///
/// A node is considered "live" if it:
/// 1. Is an output node (direct output or log PDF term)
/// 2. Is a parameter (always preserved)
/// 3. Is transitively referenced by a live node
pub struct DeadNodeEliminationPass;

impl OptimizationPass for DeadNodeEliminationPass {
    fn name(&self) -> &'static str {
        "dead-node-elimination"
    }

    fn priority(&self) -> i32 {
        1 // Run late, after other optimizations
    }

    fn apply(&self, graph: &Graph) -> Option<Graph> {
        // Find all live nodes
        let live_nodes = self.find_live_nodes(graph);

        // Check if any nodes are dead
        let total_nodes = graph.node_count();
        if live_nodes.len() >= total_nodes {
            return None; // No dead nodes
        }

        // Create new graph with only live nodes
        let mut new_graph = Graph::new();

        // Copy pattern
        new_graph.pattern = graph.pattern.clone();

        // Add all live nodes
        for &node_id in &live_nodes {
            if let Some(node) = graph.get_node(node_id) {
                new_graph.add_node(node_id, node.clone());
            }
        }

        // Update pattern to only include live output nodes
        match &mut new_graph.pattern {
            ComputationPattern::DirectOutput { output_node } => {
                if !live_nodes.contains(output_node) {
                    // This shouldn't happen, but handle gracefully
                    new_graph.pattern = ComputationPattern::LogProbAccumulation {
                        log_pdf_terms: Vec::new(),
                    };
                }
            }
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                log_pdf_terms.retain(|id| live_nodes.contains(id));
            }
        }

        Some(new_graph)
    }
}

impl DeadNodeEliminationPass {
    /// Find all live nodes in the graph.
    fn find_live_nodes(&self, graph: &Graph) -> FxHashSet<NodeId> {
        let mut live = FxHashSet::default();
        let mut worklist = Vec::new();

        // Start with output nodes
        match &graph.pattern {
            ComputationPattern::DirectOutput { output_node } => {
                worklist.push(*output_node);
            }
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                worklist.extend(log_pdf_terms);
            }
        }

        // Add all parameters (they're always live as they're our inputs)
        for (node_id, node) in graph.nodes() {
            if matches!(node, Node::Parameter { .. }) {
                worklist.push(node_id);
            }
        }

        // Add all observed random variables (they contribute to likelihood)
        for (node_id, node) in graph.nodes() {
            if matches!(node, Node::RandomVariable { is_observed: true, .. }) {
                worklist.push(node_id);
            }
        }

        // Transitively mark all dependencies as live
        while let Some(node_id) = worklist.pop() {
            if live.insert(node_id) {
                // First time seeing this node, add its inputs to worklist
                if let Some(node) = graph.get_node(node_id) {
                    for input_id in node.all_inputs() {
                        if !live.contains(&input_id) {
                            worklist.push(input_id);
                        }
                    }
                }
            }
        }

        live
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, Distribution, GraphBuilder, OpType};

    #[test]
    fn test_dead_node_elimination() {
        let mut builder = GraphBuilder::new();

        // Create a graph with dead nodes
        let p1 = builder.add_parameter(0, Constraint::Unconstrained);
        let p2 = builder.add_parameter(1, Constraint::Unconstrained);

        // This will be dead
        let dead_sum = builder.add_operation(OpType::Add, vec![p1, p2]);
        let dead_mul = builder.add_operation(OpType::Mul, vec![dead_sum, p1]);

        // This will be live
        let live_mul = builder.add_operation(OpType::Mul, vec![p1, p1]);
        builder.mark_as_direct_output(live_mul);

        let graph = builder.build().unwrap();
        assert_eq!(graph.node_count(), 5); // 2 params + 3 ops

        // Apply optimization
        let pass = DeadNodeEliminationPass;
        let optimized = pass.apply(&graph).expect("Should eliminate dead nodes");

        // Should only have p1 and live_mul (p2, dead_sum, dead_mul removed)
        assert_eq!(optimized.node_count(), 2); // p1 + live_mul
        assert!(optimized.contains_node(p1));
        assert!(optimized.contains_node(live_mul));
        assert!(!optimized.contains_node(p2));
        assert!(!optimized.contains_node(dead_sum));
        assert!(!optimized.contains_node(dead_mul));
    }

    #[test]
    fn test_preserves_all_outputs() {
        let mut builder = GraphBuilder::new();

        // Create a graph with multiple outputs
        let p1 = builder.add_parameter(0, Constraint::Unconstrained);
        let p2 = builder.add_parameter(1, Constraint::Unconstrained);

        let sum = builder.add_operation(OpType::Add, vec![p1, p2]);
        let product = builder.add_operation(OpType::Mul, vec![p1, p2]);

        // Both are outputs
        builder.mark_as_log_pdf_term(sum);
        builder.mark_as_log_pdf_term(product);

        let graph = builder.build().unwrap();
        let initial_count = graph.node_count();

        // Apply optimization
        let pass = DeadNodeEliminationPass;
        let result = pass.apply(&graph);

        // Should not remove anything (all nodes contribute to outputs)
        assert!(result.is_none() || result.as_ref().unwrap().node_count() == initial_count);
    }

    #[test]
    fn test_preserves_observed_random_variables() {
        let mut builder = GraphBuilder::new();

        // Create a graph with observed random variable
        let mu = builder.add_parameter(0, Constraint::Unconstrained);
        let sigma = builder.add_constant(1.0);

        // This is observed and should be preserved
        let obs = builder.add_random_variable(Distribution::Normal { mean: mu, std: sigma }, true, Some(2.5));

        // Dead computation
        let dead = builder.add_operation(OpType::Mul, vec![mu, mu]);

        builder.mark_as_log_pdf_term(obs);

        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = DeadNodeEliminationPass;
        let optimized = pass.apply(&graph).expect("Should eliminate dead nodes");

        // Should preserve observed RV and its dependencies
        assert!(optimized.contains_node(mu));
        assert!(optimized.contains_node(sigma));
        assert!(optimized.contains_node(obs));
        assert!(!optimized.contains_node(dead));
    }

    #[test]
    fn test_transitive_dependencies() {
        let mut builder = GraphBuilder::new();

        // Create a chain of dependencies
        let p1 = builder.add_parameter(0, Constraint::Unconstrained);
        let c1 = builder.add_constant(2.0);
        let op1 = builder.add_operation(OpType::Add, vec![p1, c1]);
        let op2 = builder.add_operation(OpType::Mul, vec![op1, c1]);
        let op3 = builder.add_operation(OpType::Neg, vec![op2]);

        // Dead branch
        let p2 = builder.add_parameter(1, Constraint::Unconstrained);
        let dead = builder.add_operation(OpType::Mul, vec![p2, p2]);

        builder.mark_as_direct_output(op3);

        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = DeadNodeEliminationPass;
        let optimized = pass.apply(&graph).expect("Should eliminate dead nodes");

        // Should preserve the chain leading to output
        assert!(optimized.contains_node(p1));
        assert!(optimized.contains_node(c1));
        assert!(optimized.contains_node(op1));
        assert!(optimized.contains_node(op2));
        assert!(optimized.contains_node(op3));

        // Should remove dead branch
        assert!(!optimized.contains_node(p2));
        assert!(!optimized.contains_node(dead));
    }
}
