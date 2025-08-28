//! Tree balancing optimization pass.
//!
//! This pass converts deep left-associative chains of associative operations
//! into balanced trees to prevent stack overflow and improve performance.
//!
//! For example, it transforms:
//! ```text
//! Add(Add(Add(a,b),c),d) -> Add(Add(a,b), Add(c,d))
//! ```
//!
//! This reduces tree depth from O(n) to O(log n).

use super::OptimizationPass;
use crate::infrastructure::ir::{Expr, ExprId, Graph};
use fxhash::FxHashMap;
use tracing::{debug, trace};

/// Tree balancing pass that converts deep chains into balanced trees.
pub struct TreeBalancingPass;

impl OptimizationPass for TreeBalancingPass {
    fn name(&self) -> &'static str {
        "tree_balancing"
    }

    fn priority(&self) -> i32 {
        90 // Run early to prevent stack overflow in other passes
    }

    fn apply(&self, graph: &mut Graph) -> bool {
        debug!("Starting tree balancing pass");

        // Find deep associative chains
        let chains = find_deep_chains(graph);

        if chains.is_empty() {
            debug!("No deep chains found");
            return false;
        }

        debug!("Found {} deep chains to balance", chains.len());

        // Balance each chain
        for chain in chains {
            balance_chain(graph, chain);
        }

        true
    }
}

/// Represents a chain of associative operations.
#[derive(Debug)]
struct Chain {
    /// The associative operation type (Add or Mul)
    operation: Expr,
    /// List of leaf nodes in the chain
    leaves: Vec<ExprId>,
    /// Root node of the chain
    root: ExprId,
}

/// Find deep chains of associative operations in the graph.
fn find_deep_chains(graph: &Graph) -> Vec<Chain> {
    let mut chains = Vec::new();
    let mut visited = FxHashMap::default();

    // Threshold for considering a chain "deep"
    const MIN_CHAIN_DEPTH: usize = 8;

    for (node_id, expr) in graph.nodes() {
        // Only process Add and Mul operations
        if !matches!(expr, Expr::Add | Expr::Mul) {
            continue;
        }

        // Skip if already part of another chain
        if visited.contains_key(&node_id) {
            continue;
        }

        // Try to build a chain starting from this node
        if let Some(chain) = extract_chain(graph, node_id, expr.clone(), &mut visited)
            && chain.leaves.len() >= MIN_CHAIN_DEPTH
        {
            trace!(
                "Found {:?} chain with {} leaves at root {:?}",
                chain.operation,
                chain.leaves.len(),
                chain.root
            );
            chains.push(chain);
        }
    }

    chains
}

/// Extract a chain of associative operations starting from the given node.
fn extract_chain(graph: &Graph, root: ExprId, operation: Expr, visited: &mut FxHashMap<ExprId, bool>) -> Option<Chain> {
    let mut leaves = Vec::new();
    let mut to_process = vec![root];

    // Mark root as visited
    visited.insert(root, true);

    while let Some(node) = to_process.pop() {
        let node_expr = graph.get_expr(node)?;

        // Check if this is the same operation
        if std::mem::discriminant(node_expr) != std::mem::discriminant(&operation) {
            // This is a leaf node
            leaves.push(node);
            continue;
        }

        // Get inputs to this operation
        let inputs = graph.get_inputs(node);
        if inputs.len() != 2 {
            // Associative operations should have exactly 2 inputs
            leaves.push(node);
            continue;
        }

        // Process both inputs
        for &input in inputs {
            // Mark as visited to avoid reprocessing
            visited.entry(input).or_insert(false);

            // Check if input is the same operation type
            if let Some(input_expr) = graph.get_expr(input) {
                if std::mem::discriminant(input_expr) == std::mem::discriminant(&operation) {
                    // Continue traversing the chain
                    to_process.push(input);
                } else {
                    // This is a leaf
                    leaves.push(input);
                }
            }
        }
    }

    if leaves.len() < 2 {
        return None;
    }

    Some(Chain {
        operation,
        leaves,
        root,
    })
}

/// Balance a chain of associative operations.
fn balance_chain(graph: &mut Graph, chain: Chain) {
    debug!(
        "Balancing {:?} chain with {} leaves",
        chain.operation,
        chain.leaves.len()
    );

    // Check if all leaves are non-operations (can be collapsed into a single batch operation)
    let all_leaves_are_values = chain.leaves.iter().all(|&leaf| {
        if let Some(expr) = graph.get_expr(leaf) {
            matches!(expr, Expr::Constant(_) | Expr::Parameter { .. })
                || !matches!(expr, Expr::Add | Expr::Mul | Expr::Sum | Expr::Product)
        } else {
            false
        }
    });

    if all_leaves_are_values && chain.leaves.len() >= 4 {
        // Convert to batch operation for better performance
        let batch_op = match chain.operation {
            Expr::Add => Expr::Sum,
            Expr::Mul => Expr::Product,
            _ => {
                // For other operations, fall back to balanced tree
                let balanced_root = build_balanced_tree(graph, &chain.operation, chain.leaves);
                if balanced_root != chain.root {
                    let balanced_expr = graph.get_expr(balanced_root).cloned();
                    let balanced_inputs = graph.get_inputs(balanced_root).to_vec();
                    if let Some(expr) = balanced_expr {
                        graph.update_expr_in_place(chain.root, expr, balanced_inputs);
                    }
                }
                return;
            }
        };

        debug!("Converting chain to batch operation: {:?}", batch_op);

        // Update the root to be a batch operation with all leaves as inputs
        graph.update_expr_in_place(chain.root, batch_op, chain.leaves);
    } else {
        // Build balanced tree from leaves
        let balanced_root = build_balanced_tree(graph, &chain.operation, chain.leaves);

        // Replace the old chain root with the balanced tree root
        if balanced_root != chain.root {
            // Get the expression and inputs of the balanced root
            let balanced_expr = graph.get_expr(balanced_root).cloned();
            let balanced_inputs = graph.get_inputs(balanced_root).to_vec();

            if let Some(expr) = balanced_expr {
                // Update the chain root to point to the balanced tree
                graph.update_expr_in_place(chain.root, expr, balanced_inputs);
            }
        }
    }
}

/// Build a balanced tree from a list of leaf nodes.
fn build_balanced_tree(graph: &mut Graph, operation: &Expr, mut leaves: Vec<ExprId>) -> ExprId {
    // Build tree bottom-up using a queue
    while leaves.len() > 1 {
        let mut next_level = Vec::new();

        // Pair up nodes at current level
        let mut i = 0;
        while i < leaves.len() {
            if i + 1 < leaves.len() {
                // Create a new node combining two leaves
                let left = leaves[i];
                let right = leaves[i + 1];
                let new_node = graph.next_node_id();
                graph.add_expr(new_node, operation.clone(), vec![left, right]);
                next_level.push(new_node);
                i += 2;
            } else {
                // Odd number of nodes, carry the last one forward
                next_level.push(leaves[i]);
                i += 1;
            }
        }

        leaves = next_level;
    }

    // Return the root of the balanced tree
    leaves[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, GraphBuilder};

    #[test]
    fn test_deep_chain_detection() {
        let mut builder = GraphBuilder::new();

        // Create a deep left-associative chain: ((((a+b)+c)+d)+e)
        let a = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let b = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        let mut sum = builder.add_expression(Expr::Add, vec![a, b]);

        // Add 10 more parameters to create a deep chain
        for i in 2..12 {
            let param = builder.add_expression(
                Expr::Parameter {
                    index: i,
                    constraint: Constraint::Unconstrained,
                },
                vec![],
            );
            sum = builder.add_expression(Expr::Add, vec![sum, param]);
        }

        builder.mark_as_log_pdf_term(sum);

        let mut graph = builder.build().unwrap();
        let initial_depth = calculate_tree_depth(&graph, sum);

        // Apply tree balancing
        let pass = TreeBalancingPass;
        let changed = pass.apply(&mut graph);

        assert!(changed, "Should have modified the graph");

        let balanced_depth = calculate_tree_depth(&graph, sum);

        // Depth should be logarithmic after balancing
        assert!(
            balanced_depth < initial_depth / 2,
            "Tree depth should be significantly reduced: {initial_depth} -> {balanced_depth}"
        );
    }

    #[test]
    fn test_mul_chain_balancing() {
        let mut builder = GraphBuilder::new();

        // Create a deep multiplication chain
        let params: Vec<_> = (0..16)
            .map(|i| {
                builder.add_expression(
                    Expr::Parameter {
                        index: i,
                        constraint: Constraint::Positive,
                    },
                    vec![],
                )
            })
            .collect();

        let mut product = params[0];
        for &param in &params[1..] {
            product = builder.add_expression(Expr::Mul, vec![product, param]);
        }

        builder.mark_as_log_pdf_term(product);

        let mut graph = builder.build().unwrap();

        // Apply tree balancing
        let pass = TreeBalancingPass;
        let changed = pass.apply(&mut graph);

        assert!(changed, "Should have balanced the multiplication chain");
    }

    /// Helper function to calculate tree depth
    fn calculate_tree_depth(graph: &Graph, root: ExprId) -> usize {
        let mut max_depth = 0;
        let mut stack = vec![(root, 1)];

        while let Some((node, depth)) = stack.pop() {
            max_depth = max_depth.max(depth);

            for &input in graph.get_inputs(node) {
                stack.push((input, depth + 1));
            }
        }

        max_depth
    }

    #[test]
    fn test_batch_operation_conversion() {
        // Test that deep chains of simple values get converted to batch operations
        let mut builder = GraphBuilder::new();

        // Create 8 parameters (enough to trigger batch conversion)
        let params: Vec<_> = (0..8)
            .map(|i| {
                builder.add_expression(
                    Expr::Parameter {
                        index: i,
                        constraint: Constraint::Unconstrained,
                    },
                    vec![],
                )
            })
            .collect();

        // Create a deep addition chain
        let mut sum = params[0];
        for &param in &params[1..] {
            sum = builder.add_expression(Expr::Add, vec![sum, param]);
        }

        builder.mark_as_log_pdf_term(sum);

        let mut graph = builder.build().unwrap();

        // Apply tree balancing
        let pass = TreeBalancingPass;
        let changed = pass.apply(&mut graph);

        assert!(changed, "Should have modified the graph");

        // The root should now be a Sum operation with all params as inputs
        let root_expr = graph.get_expr(sum);
        assert!(
            matches!(root_expr, Some(Expr::Sum)),
            "Root should be converted to Sum, got: {root_expr:?}"
        );

        // Check that it has all params as direct inputs
        let inputs = graph.get_inputs(sum);
        assert_eq!(inputs.len(), 8, "Sum should have 8 direct inputs");
    }

    #[test]
    fn test_product_batch_conversion() {
        // Test that multiplication chains get converted to Product operation
        let mut builder = GraphBuilder::new();

        // Create 10 parameters (enough to trigger batch conversion)
        let params: Vec<_> = (0..10)
            .map(|i| {
                builder.add_expression(
                    Expr::Parameter {
                        index: i,
                        constraint: Constraint::Positive,
                    },
                    vec![],
                )
            })
            .collect();

        // Create a deep multiplication chain
        let mut product = params[0];
        for &param in &params[1..] {
            product = builder.add_expression(Expr::Mul, vec![product, param]);
        }

        builder.mark_as_log_pdf_term(product);

        let mut graph = builder.build().unwrap();

        // Apply tree balancing
        let pass = TreeBalancingPass;
        let changed = pass.apply(&mut graph);

        assert!(changed, "Should have modified the graph");

        // The root should now be a Product operation with all params as inputs
        let root_expr = graph.get_expr(product);
        assert!(
            matches!(root_expr, Some(Expr::Product)),
            "Root should be converted to Product, got: {root_expr:?}"
        );

        // Check that it has all params as direct inputs
        let inputs = graph.get_inputs(product);
        assert_eq!(inputs.len(), 10, "Product should have 10 direct inputs");
    }

    #[test]
    fn test_prevents_stack_overflow() {
        // Test that tree balancing prevents stack overflow on very large models
        let mut builder = GraphBuilder::new();

        // Create a very deep chain that would overflow without balancing
        let size = 2000;
        let params: Vec<_> = (0..size)
            .map(|i| {
                builder.add_expression(
                    Expr::Parameter {
                        index: i,
                        constraint: Constraint::Unconstrained,
                    },
                    vec![],
                )
            })
            .collect();

        let mut sum = params[0];
        for &param in &params[1..] {
            sum = builder.add_expression(Expr::Add, vec![sum, param]);
        }

        builder.mark_as_log_pdf_term(sum);

        let mut graph = builder.build().unwrap();

        // Apply tree balancing
        let pass = TreeBalancingPass;
        let changed = pass.apply(&mut graph);
        assert!(changed, "Should have balanced the large chain");

        // After balancing, depth should be logarithmic
        let depth = calculate_tree_depth(&graph, sum);
        assert!(depth < 50, "Tree depth should be logarithmic: {depth}");

        // Verify the graph can still be traversed without stack overflow
        let topo_order = graph.topological_order();
        assert!(topo_order.is_ok(), "Should compute topological order without overflow");
    }
}
