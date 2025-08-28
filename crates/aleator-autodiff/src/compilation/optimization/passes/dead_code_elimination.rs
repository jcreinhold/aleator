//! Dead code elimination optimization.
//!
//! This pass removes nodes that don't contribute to the computation result.

use super::OptimizationPass;
use crate::infrastructure::ir::{ComputationPattern, Expr, ExprId, Graph};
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

    fn apply(&self, graph: &mut Graph) -> bool {
        // Find all live nodes
        let live_nodes = self.find_live_nodes(graph);

        // Check if any nodes are dead
        let total_nodes = graph.node_count();
        if live_nodes.len() >= total_nodes {
            return false; // No dead nodes
        }

        // Collect dead nodes
        let all_nodes: FxHashSet<_> = graph.nodes().map(|(id, _)| id).collect();
        let dead_nodes: Vec<_> = all_nodes.difference(&live_nodes).copied().collect();

        // Remove dead nodes
        for node_id in dead_nodes {
            graph.remove_node(node_id);
        }

        // Update pattern to only include live output nodes
        match &mut graph.pattern {
            ComputationPattern::DirectOutput { output_node } => {
                if !live_nodes.contains(output_node) {
                    // This shouldn't happen, but handle gracefully
                    graph.pattern = ComputationPattern::LogProbAccumulation {
                        log_pdf_terms: Vec::new(),
                    };
                }
            }
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                log_pdf_terms.retain(|id| live_nodes.contains(id));
            }
        }

        true
    }
}

impl DeadNodeEliminationPass {
    /// Find all live nodes in the graph.
    fn find_live_nodes(&self, graph: &Graph) -> FxHashSet<ExprId> {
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

        // Note: Parameters are NOT automatically live - they must be used
        // to be considered live. They'll be marked live if they're
        // transitively reachable from outputs.

        // Add all observed random variables (they contribute to likelihood)
        for (node_id, node) in graph.nodes() {
            if matches!(node, Expr::RandomVariable { is_observed: true, .. }) {
                worklist.push(node_id);
            }
        }

        // Transitively mark all dependencies as live
        while let Some(node_id) = worklist.pop() {
            if live.insert(node_id) {
                // First time seeing this node, add its inputs to worklist
                let inputs = graph.get_inputs(node_id);
                for input_id in inputs {
                    if !live.contains(input_id) {
                        worklist.push(*input_id);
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
    use crate::infrastructure::distributions::DistributionKind;
    use crate::infrastructure::ir::{Constraint, Expr, GraphBuilder};

    #[test]
    fn test_dead_node_elimination() {
        let mut builder = GraphBuilder::new();

        // Create a graph with dead nodes
        let p1 = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let p2 = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        // This will be dead
        let dead_sum = builder.add_expression(Expr::Add, vec![p1, p2]);
        let dead_mul = builder.add_expression(Expr::Mul, vec![dead_sum, p1]);

        // This will be live
        let live_mul = builder.add_expression(Expr::Mul, vec![p1, p1]);
        builder.mark_as_direct_output(live_mul);

        let mut graph = builder.build().unwrap();
        assert_eq!(graph.node_count(), 5); // 2 params + 3 ops

        // Apply optimization
        let pass = DeadNodeEliminationPass;
        let changed = pass.apply(&mut graph);
        assert!(changed, "Should eliminate dead nodes");

        // Should only have p1 and live_mul (p2, dead_sum, dead_mul removed)
        assert_eq!(graph.node_count(), 2); // p1 + live_mul
        assert!(graph.contains_node(p1));
        assert!(graph.contains_node(live_mul));
        assert!(!graph.contains_node(p2));
        assert!(!graph.contains_node(dead_sum));
        assert!(!graph.contains_node(dead_mul));
    }

    #[test]
    fn test_preserves_all_outputs() {
        let mut builder = GraphBuilder::new();

        // Create a graph with multiple outputs
        let p1 = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let p2 = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        let sum = builder.add_expression(Expr::Add, vec![p1, p2]);
        let product = builder.add_expression(Expr::Mul, vec![p1, p2]);

        // Both are outputs
        builder.mark_as_log_pdf_term(sum);
        builder.mark_as_log_pdf_term(product);

        let mut graph = builder.build().unwrap();
        let initial_count = graph.node_count();

        // Apply optimization
        let pass = DeadNodeEliminationPass;
        let changed = pass.apply(&mut graph);

        // Should not remove anything (all nodes contribute to outputs)
        assert!(!changed || graph.node_count() == initial_count);
    }

    #[test]
    fn test_preserves_observed_random_variables() {
        let mut builder = GraphBuilder::new();

        // Create a graph with observed random variable
        let mu = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let sigma = builder.add_expression(Expr::Constant(1.0), vec![]);

        // This is observed and should be preserved
        let obs = builder.add_expression(
            Expr::RandomVariable {
                distribution: DistributionKind::Normal,
                parameters: vec![mu, sigma],
                is_observed: true,
                observed_value: Some(2.5),
            },
            vec![mu, sigma],
        );

        // Dead computation
        let dead = builder.add_expression(Expr::Mul, vec![mu, mu]);

        builder.mark_as_log_pdf_term(obs);

        let mut graph = builder.build().unwrap();

        // Apply optimization
        let pass = DeadNodeEliminationPass;
        let changed = pass.apply(&mut graph);
        assert!(changed, "Should eliminate dead nodes");

        // Should preserve observed RV and its dependencies
        assert!(graph.contains_node(mu));
        assert!(graph.contains_node(sigma));
        assert!(graph.contains_node(obs));
        assert!(!graph.contains_node(dead));
    }

    #[test]
    fn test_transitive_dependencies() {
        let mut builder = GraphBuilder::new();

        // Create a chain of dependencies
        let p1 = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let c1 = builder.add_expression(Expr::Constant(2.0), vec![]);
        let op1 = builder.add_expression(Expr::Add, vec![p1, c1]);
        let op2 = builder.add_expression(Expr::Mul, vec![op1, c1]);
        let op3 = builder.add_expression(Expr::Neg, vec![op2]);

        // Dead branch
        let p2 = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let dead = builder.add_expression(Expr::Mul, vec![p2, p2]);

        builder.mark_as_direct_output(op3);

        let mut graph = builder.build().unwrap();

        // Apply optimization
        let pass = DeadNodeEliminationPass;
        let changed = pass.apply(&mut graph);
        assert!(changed, "Should eliminate dead nodes");

        // Should preserve the chain leading to output
        assert!(graph.contains_node(p1));
        assert!(graph.contains_node(c1));
        assert!(graph.contains_node(op1));
        assert!(graph.contains_node(op2));
        assert!(graph.contains_node(op3));

        // Should remove dead branch
        assert!(!graph.contains_node(p2));
        assert!(!graph.contains_node(dead));
    }
}
