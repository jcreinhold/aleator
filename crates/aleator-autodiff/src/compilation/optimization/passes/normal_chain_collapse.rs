//! Normal chain collapse optimization.
//!
//! This pass detects chains of Normal distributions and collapses them
//! using the convolution property.

use super::OptimizationPass;
use crate::infrastructure::ir::{Distribution, Graph, Node, NodeId, OpType};
use fxhash::FxHashSet;

/// Optimization pass that collapses chains of Normal distributions.
///
/// Mathematical correctness:
/// If X ~ N(μ₁, σ₁²) and Y|X ~ N(X, σ₂²), then Y ~ N(μ₁, σ₁² + σ₂²)
///
/// Proof: Y = X + ε where ε ~ N(0, σ₂²) independent of X
/// => E[Y] = E[X] + E[ε] = μ₁ + 0 = μ₁
/// => Var[Y] = Var[X] + Var[ε] = σ₁² + σ₂²
pub struct NormalChainCollapsePass;

impl OptimizationPass for NormalChainCollapsePass {
    fn name(&self) -> &'static str {
        "normal-chain-collapse"
    }

    fn priority(&self) -> i32 {
        8 // Run after conjugate collapse but before other passes
    }

    fn apply(&self, graph: &mut Graph) -> bool {
        // Find Normal distribution chains
        let chains = self.find_normal_chains(graph);

        tracing::debug!(
            "NormalChainCollapse: Found {} chains in graph with {} nodes",
            chains.len(),
            graph.node_count()
        );

        if chains.is_empty() {
            tracing::debug!("NormalChainCollapse: No chains found");
            return false;
        }

        // Apply all chain collapses
        for chain in chains {
            self.collapse_chain(graph, &chain);
        }

        true
    }
}

impl NormalChainCollapsePass {
    /// Find all chains of Normal distributions in the graph.
    fn find_normal_chains(&self, graph: &Graph) -> Vec<Vec<NodeId>> {
        let mut chains = Vec::new();
        let mut visited = FxHashSet::default();

        tracing::trace!(
            "Starting to find normal chains in graph with {} nodes",
            graph.node_count()
        );

        // Start from each Normal random variable
        for (node_id, node) in graph.nodes() {
            if visited.contains(&node_id) {
                continue;
            }

            if let Node::RandomVariable {
                distribution: Distribution::Normal { .. },
                ..
            } = node
            {
                tracing::trace!("Found Normal distribution at node {:?}", node_id);
                // Try to build a chain starting from this node
                if let Some(chain) = self.build_chain_from(graph, node_id, &mut visited)
                    && chain.len() > 1
                {
                    tracing::debug!("Built chain of length {} starting from {:?}", chain.len(), node_id);
                    chains.push(chain);
                } else {
                    tracing::trace!("Could not build chain from {:?}", node_id);
                }
            }
        }

        tracing::debug!("Found {} total chains", chains.len());
        chains
    }

    /// Build a chain starting from the given Normal node.
    fn build_chain_from(&self, graph: &Graph, start: NodeId, visited: &mut FxHashSet<NodeId>) -> Option<Vec<NodeId>> {
        let mut chain = vec![start];
        visited.insert(start);

        let mut current = start;
        tracing::trace!("Building chain from {:?}", start);

        // Follow the chain forward
        loop {
            let next_opt = self.find_dependent_normal(graph, current);
            if let Some(next) = next_opt {
                tracing::trace!("Found dependent normal {:?} for {:?}", next, current);
            } else {
                tracing::trace!("No dependent normal found for {:?}", current);
                break;
            }
            let next = next_opt?;

            // Check if this forms a valid chain link
            if let Some(Node::RandomVariable {
                distribution: Distribution::Normal { mean, .. },
                ..
            }) = graph.get_node(next)
            {
                // The mean should be the previous node in the chain
                if *mean != current {
                    break;
                }

                if visited.contains(&next) {
                    break; // Avoid cycles
                }

                chain.push(next);
                visited.insert(next);
                current = next;
            } else {
                break;
            }
        }

        if chain.len() > 1 { Some(chain) } else { None }
    }

    /// Find a Normal distribution that depends on the given node as its mean.
    fn find_dependent_normal(&self, graph: &Graph, node: NodeId) -> Option<NodeId> {
        // Look through all nodes to find one that uses this as its mean
        for (candidate_id, candidate) in graph.nodes() {
            if let Node::RandomVariable {
                distribution: Distribution::Normal { mean, .. },
                ..
            } = candidate
                && *mean == node
            {
                return Some(candidate_id);
            }
        }
        None
    }

    /// Collapse a chain of Normal distributions.
    fn collapse_chain(&self, graph: &mut Graph, chain: &[NodeId]) {
        if chain.len() < 2 {
            return;
        }

        // Get the first node's mean and accumulate variances
        let first_node = graph.get_node(chain[0]).cloned();
        let (first_mean, new_std) = match first_node {
            Some(Node::RandomVariable {
                distribution: Distribution::Normal { mean, std },
                ..
            }) => {
                // Try to compute variance at compile time if all stds are constants
                if let Some(combined_std) = self.try_compute_combined_std_constant(graph, chain) {
                    // All stds are constants, we can compute the combined std at compile time
                    let std_node = graph.next_node_id();
                    graph.add_node(std_node, Node::Constant(combined_std));
                    (mean, std_node)
                } else {
                    // Need runtime computation
                    // Start with the first node's variance
                    let mut total_var = self.create_variance_node(graph, std);

                    // Add variances from the rest of the chain
                    for &node_id in &chain[1..] {
                        if let Some(Node::RandomVariable {
                            distribution: Distribution::Normal { std: chain_std, .. },
                            ..
                        }) = graph.get_node(node_id)
                        {
                            let chain_var = self.create_variance_node(graph, *chain_std);
                            total_var = self.add_variances(graph, total_var, chain_var);
                        }
                    }

                    // Create new standard deviation from total variance
                    let new_std = graph.next_node_id();
                    graph.add_node(
                        new_std,
                        Node::Operation {
                            op: OpType::Sqrt,
                            inputs: vec![total_var],
                        },
                    );

                    (mean, new_std)
                }
            }
            _ => return,
        };

        // Get the last node's observation status
        let last_node = chain[chain.len() - 1];
        let (is_observed, observed_value) = match graph.get_node(last_node) {
            Some(Node::RandomVariable {
                is_observed,
                observed_value,
                ..
            }) => (*is_observed, *observed_value),
            _ => (false, None),
        };

        // Replace the last node with the collapsed distribution
        graph.update_node_in_place(
            last_node,
            Node::RandomVariable {
                distribution: Distribution::Normal {
                    mean: first_mean,
                    std: new_std,
                },
                is_observed,
                observed_value,
            },
        );

        // Remove intermediate nodes (keep first and last)
        for &node_id in &chain[1..chain.len() - 1] {
            graph.remove_node(node_id);
        }

        // If the first node is different from the last, and it's not observed, remove it
        if chain[0] != last_node
            && let Some(Node::RandomVariable { is_observed: false, .. }) = graph.get_node(chain[0])
        {
            graph.remove_node(chain[0]);
        }
    }

    /// Try to compute the combined standard deviation at compile time.
    /// Returns None if any std is not a constant.
    fn try_compute_combined_std_constant(&self, graph: &Graph, chain: &[NodeId]) -> Option<f64> {
        let mut total_variance = 0.0;

        for &node_id in chain {
            if let Some(Node::RandomVariable {
                distribution: Distribution::Normal { std, .. },
                ..
            }) = graph.get_node(node_id)
            {
                // Check if std is a constant
                if let Some(Node::Constant(std_val)) = graph.get_node(*std) {
                    total_variance += std_val * std_val;
                } else {
                    // Not a constant, can't compute at compile time
                    return None;
                }
            }
        }

        Some(total_variance.sqrt())
    }

    /// Create a variance node from a standard deviation node (σ² = σ * σ).
    fn create_variance_node(&self, graph: &mut Graph, std: NodeId) -> NodeId {
        let var_id = graph.next_node_id();
        graph.add_node(
            var_id,
            Node::Operation {
                op: OpType::Mul,
                inputs: vec![std, std],
            },
        );
        var_id
    }

    /// Add two variance nodes.
    fn add_variances(&self, graph: &mut Graph, var1: NodeId, var2: NodeId) -> NodeId {
        let sum_id = graph.next_node_id();
        graph.add_node(
            sum_id,
            Node::Operation {
                op: OpType::Add,
                inputs: vec![var1, var2],
            },
        );
        sum_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::GraphBuilder;

    fn init_tracing() {
        let _ = tracing_subscriber::fmt()
            .with_env_filter("aleator_autodiff=trace")
            .with_test_writer()
            .try_init();
    }

    #[test]
    fn test_normal_chain_collapse() {
        init_tracing();
        let mut builder = GraphBuilder::new();

        // Create chain: X ~ N(0, 1), Y ~ N(X, 2), Z ~ N(Y, 3)
        let mean0 = builder.add_constant(0.0);
        let std1 = builder.add_constant(1.0);
        let x = builder.add_random_variable(Distribution::Normal { mean: mean0, std: std1 }, false, None);

        let std2 = builder.add_constant(2.0);
        let y = builder.add_random_variable(Distribution::Normal { mean: x, std: std2 }, false, None);

        let std3 = builder.add_constant(3.0);
        let z = builder.add_random_variable(
            Distribution::Normal { mean: y, std: std3 },
            true, // observed
            Some(5.0),
        );

        builder.mark_as_log_pdf_term(z);
        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = NormalChainCollapsePass;

        tracing::debug!("Original graph has {} nodes", graph.node_count());
        #[cfg(debug_assertions)]
        {
            tracing::trace!("Original nodes:");
            for (id, _node) in graph.nodes() {
                tracing::trace!("  {}", graph.format_node_debug(id));
            }
        }

        let initial_count = graph.node_count();
        let mut graph = graph;
        let applied = pass.apply(&mut graph);
        assert!(applied, "Should find chain");
        tracing::debug!("Optimized graph has {} nodes", graph.node_count());
        #[cfg(debug_assertions)]
        {
            tracing::trace!("Optimized nodes:");
            for (id, _node) in graph.nodes() {
                tracing::trace!("  {}", graph.format_node_debug(id));
            }
        }

        // With compile-time variance computation:
        // Original: 3 std constants + 1 mean constant + 3 RVs = 7 nodes
        // After: 3 original std constants (unused) + 1 mean constant + 1 combined std constant + 1 final RV = 6 nodes
        // We remove 2 intermediate RVs and add 1 constant = net reduction of 1 node
        assert!(
            graph.node_count() < initial_count,
            "Optimization should reduce nodes: {} -> {}",
            initial_count,
            graph.node_count()
        );
        assert!(graph.contains_node(z));

        // The final node should still be observed
        match graph.get_node(z) {
            Some(Node::RandomVariable {
                distribution: Distribution::Normal { mean, .. },
                is_observed: true,
                observed_value: Some(5.0),
                ..
            }) => {
                // Mean should be the original mean (0)
                assert_eq!(*mean, mean0);
            }
            _ => panic!("Final node should be Normal with observation"),
        }
    }

    #[test]
    fn test_variance_addition() {
        init_tracing();
        // Test that variances add correctly
        // N(0,1) -> N(·,2) -> N(·,3)
        // Total variance should be 1² + 2² + 3² = 1 + 4 + 9 = 14
        // Total std should be √14 ≈ 3.74

        let mut builder = GraphBuilder::new();

        let mean0 = builder.add_constant(0.0);
        let std1 = builder.add_constant(1.0);
        let x = builder.add_random_variable(Distribution::Normal { mean: mean0, std: std1 }, false, None);

        let std2 = builder.add_constant(2.0);
        let y = builder.add_random_variable(Distribution::Normal { mean: x, std: std2 }, false, None);

        let std3 = builder.add_constant(3.0);
        let z = builder.add_random_variable(Distribution::Normal { mean: y, std: std3 }, true, Some(1.0));

        builder.mark_as_log_pdf_term(z);
        let graph = builder.build().unwrap();

        let pass = NormalChainCollapsePass;
        let mut graph = graph;
        let applied = pass.apply(&mut graph);
        assert!(applied, "Should find chain");

        // With constant standard deviations, the variance computation is done at compile time
        // Check that we have a new constant with the combined std value
        // Expected: sqrt(1² + 2² + 3²) = sqrt(14) ≈ 3.74
        let mut found_combined_std = false;
        for (_, node) in graph.nodes() {
            if let Node::Constant(val) = node {
                // Check if this is approximately sqrt(14)
                if (*val - 3.741_657_386_773_941_3).abs() < 0.0001 {
                    found_combined_std = true;
                    break;
                }
            }
        }

        assert!(found_combined_std, "Should have computed combined std as a constant");

        // Should NOT have runtime variance computation operations since it's all constants
        for (_, node) in graph.nodes() {
            if let Node::Operation { op, .. } = node {
                match op {
                    OpType::Mul | OpType::Add | OpType::Sqrt => {
                        panic!("Should not have runtime variance operations when stds are constants");
                    }
                    _ => {}
                }
            }
        }
    }
}
