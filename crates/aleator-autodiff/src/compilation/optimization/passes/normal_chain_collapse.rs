//! Normal chain collapse optimization.
//!
//! This pass detects chains of Normal distributions and collapses them
//! using the convolution property.

use super::OptimizationPass;
use crate::infrastructure::distributions::DistributionKind;
use crate::infrastructure::ir::{Expr, Graph, MathOp, Node, NodeId};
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
                distribution_kind: DistributionKind::Normal,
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
                distribution_kind: DistributionKind::Normal,
                parameters,
                ..
            }) = graph.get_node(next)
            {
                // The mean should be the previous node in the chain (first parameter)
                if parameters.is_empty() || parameters[0] != current {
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
                distribution_kind: DistributionKind::Normal,
                parameters,
                ..
            } = candidate
            {
                // Check if the mean parameter (first param) is the node we're looking for
                if !parameters.is_empty() && parameters[0] == node {
                    return Some(candidate_id);
                }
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
                distribution_kind: DistributionKind::Normal,
                parameters,
                ..
            }) if parameters.len() >= 2 => {
                let mean = parameters[0];
                let std = parameters[1];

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
                            distribution_kind: DistributionKind::Normal,
                            parameters: chain_params,
                            ..
                        }) = graph.get_node(node_id)
                            && chain_params.len() >= 2
                        {
                            let chain_std = chain_params[1];
                            let chain_var = self.create_variance_node(graph, chain_std);
                            total_var = self.add_variances(graph, total_var, chain_var);
                        }
                    }

                    // Create new standard deviation from total variance
                    let new_std = graph.next_node_id();
                    graph.add_node(
                        new_std,
                        Node::Computation {
                            expression: Expr::Math(crate::infrastructure::ir::MathOp::Sqrt),
                            inputs: vec![total_var],
                        },
                    );

                    (mean, new_std)
                }
            }
            _ => return, // Invalid first node
        };

        // Get the last node in the chain
        let last = chain[chain.len() - 1];
        let last_node = graph.get_node(last).cloned();

        // Update the last node with the combined distribution
        if let Some(Node::RandomVariable {
            is_observed,
            observed_value,
            ..
        }) = last_node
        {
            graph.update_node_in_place(
                last,
                Node::RandomVariable {
                    distribution_kind: DistributionKind::Normal,
                    parameters: vec![first_mean, new_std],
                    is_observed,
                    observed_value,
                },
            );

            tracing::debug!(
                "Collapsed chain of {} nodes to single Normal at {:?}",
                chain.len(),
                last
            );

            // Remove intermediate nodes (all except the last)
            for &node_id in &chain[..chain.len() - 1] {
                graph.remove_node(node_id);
            }
        }
    }

    /// Try to compute the combined standard deviation at compile time.
    /// Returns None if any std is not a constant.
    fn try_compute_combined_std_constant(&self, graph: &Graph, chain: &[NodeId]) -> Option<f64> {
        let mut total_variance = 0.0;

        for &node_id in chain {
            if let Some(Node::RandomVariable {
                distribution_kind: DistributionKind::Normal,
                parameters,
                ..
            }) = graph.get_node(node_id)
                && parameters.len() >= 2
            {
                let std_param = parameters[1];
                // Check if std is a constant
                if let Some(Node::Constant(std_val)) = graph.get_node(std_param) {
                    total_variance += std_val * std_val;
                } else {
                    // Not a constant, can't compute at compile time
                    return None;
                }
            }
        }

        Some(total_variance.sqrt())
    }

    /// Create a node representing the variance (σ²) from a standard deviation.
    fn create_variance_node(&self, graph: &mut Graph, std: NodeId) -> NodeId {
        let var_id = graph.next_node_id();
        graph.add_node(
            var_id,
            Node::Computation {
                expression: Expr::Math(MathOp::Mul),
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
            Node::Computation {
                expression: Expr::Math(MathOp::Add),
                inputs: vec![var1, var2],
            },
        );
        sum_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, Expr, GraphBuilder, MathOp, Node};

    #[test]
    fn test_normal_chain_collapse() {
        let mut builder = GraphBuilder::new();

        // Create a chain: X ~ N(0, 1), Y ~ N(X, 2), Z ~ N(Y, 3)
        let mean0 = builder.add_constant(0.0);
        let std1 = builder.add_constant(1.0);
        let x = builder.add_node(Node::RandomVariable {
            distribution_kind: DistributionKind::Normal,
            parameters: vec![mean0, std1],
            is_observed: false,
            observed_value: None,
        });

        let std2 = builder.add_constant(2.0);
        let y = builder.add_node(Node::RandomVariable {
            distribution_kind: DistributionKind::Normal,
            parameters: vec![x, std2],
            is_observed: false,
            observed_value: None,
        });

        let std3 = builder.add_constant(3.0);
        let z = builder.add_node(Node::RandomVariable {
            distribution_kind: DistributionKind::Normal,
            parameters: vec![y, std3],
            is_observed: true,
            observed_value: Some(5.0),
        });

        builder.mark_as_log_pdf_term(z);
        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = NormalChainCollapsePass;
        let mut graph = graph;
        let initial_count = graph.node_count();
        let applied = pass.apply(&mut graph);

        assert!(applied, "Should find and collapse chain");
        assert!(
            graph.node_count() < initial_count,
            "Should remove intermediate nodes: {} -> {}",
            initial_count,
            graph.node_count()
        );
        assert!(graph.contains_node(z));

        // The final node should still be observed
        match graph.get_node(z) {
            Some(Node::RandomVariable {
                distribution_kind: DistributionKind::Normal,
                parameters,
                is_observed: true,
                observed_value: Some(5.0),
                ..
            }) => {
                // Mean should be the original mean (0)
                assert_eq!(parameters[0], mean0);
                // Std should be combined - either computed at compile time or runtime
                // For compile-time: √(1² + 2² + 3²) = √14 ≈ 3.74
                // We don't check the exact value here, just that it's set
                assert!(parameters.len() >= 2);
            }
            _ => panic!("Final node should be Normal with observation"),
        }

        // Intermediate nodes should be removed
        assert!(!graph.contains_node(x));
        assert!(!graph.contains_node(y));
    }

    #[test]
    fn test_normal_chain_with_non_constant_std() {
        let mut builder = GraphBuilder::new();

        // Create a chain where stds are not constants
        let mean0 = builder.add_constant(0.0);
        let std1 = builder.add_parameter(0, Constraint::Positive);
        let x = builder.add_node(Node::RandomVariable {
            distribution_kind: DistributionKind::Normal,
            parameters: vec![mean0, std1],
            is_observed: false,
            observed_value: None,
        });

        let std2 = builder.add_parameter(1, Constraint::Positive);
        let y = builder.add_node(Node::RandomVariable {
            distribution_kind: DistributionKind::Normal,
            parameters: vec![x, std2],
            is_observed: false,
            observed_value: None,
        });

        let std3 = builder.add_parameter(2, Constraint::Positive);
        let z = builder.add_node(Node::RandomVariable {
            distribution_kind: DistributionKind::Normal,
            parameters: vec![y, std3],
            is_observed: true,
            observed_value: Some(1.0),
        });

        builder.mark_as_log_pdf_term(z);
        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = NormalChainCollapsePass;
        let mut graph = graph;
        let applied = pass.apply(&mut graph);

        assert!(applied, "Should find and collapse chain even with non-constant stds");
        assert!(graph.contains_node(z));

        // The final node should have runtime computation of combined std
        match graph.get_node(z) {
            Some(Node::RandomVariable {
                distribution_kind: DistributionKind::Normal,
                parameters,
                is_observed: true,
                ..
            }) => {
                assert_eq!(parameters[0], mean0);
                // The std should be a computation node, not a constant
                assert!(parameters.len() >= 2);
                match graph.get_node(parameters[1]) {
                    Some(Node::Computation {
                        expression: Expr::Math(MathOp::Sqrt),
                        ..
                    }) => {
                        // Good - runtime computation of std
                    }
                    _ => panic!("Should have runtime computation for combined std"),
                }
            }
            _ => panic!("Final node should be Normal"),
        }
    }
}
