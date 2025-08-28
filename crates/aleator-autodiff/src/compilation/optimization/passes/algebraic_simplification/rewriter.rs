//! Rewrite engine for applying algebraic transformations.
//!
//! This module handles the mechanics of rewriting graph nodes
//! based on algebraic patterns.

use crate::infrastructure::ir::{Expr, ExprId, Graph};
use fxhash::FxHashSet;
use std::collections::VecDeque;

/// Apply a rewrite rule to the graph.
///
/// This function replaces all uses of `from` with `to` throughout the graph,
/// enabling algebraic simplifications like replacing `x + 0` with `x`.
///
/// # Design Rationale
/// We chose to modify the graph in-place rather than creating a new graph
/// because optimization passes typically make localized changes. Cloning
/// thousands of nodes to modify five would create unnecessary allocation
/// pressure during fixed-point iteration.
///
/// # Safety
/// - Prevents cycles by checking if `to` is a descendant of `from`
/// - Preserves graph invariants by updating all references consistently
/// - Only removes `from` if it becomes unreferenced
pub fn apply_rewrite(graph: &mut Graph, from: ExprId, to: ExprId) {
    // Safety check: Prevent cycles by ensuring 'to' is not a descendant of 'from'
    if would_create_cycle(graph, from, to) {
        tracing::warn!("Skipping rewrite {:?} -> {:?} to prevent cycle", from, to);
        return;
    }

    // Safety check: Don't rewrite to self (no-op)
    if from == to {
        return;
    }

    // Get all nodes that depend on 'from'
    let dependents = graph.get_dependents(from).map(<[ExprId]>::to_vec).unwrap_or_default();

    // For each dependent node, update its inputs
    for dependent_id in dependents {
        // Get the current expression and inputs
        let expr = graph.get_expr(dependent_id).cloned();
        if let Some(expr) = expr {
            let mut inputs = graph.get_inputs(dependent_id).to_vec();

            // Replace references in regular inputs
            let mut modified = false;
            for input in &mut inputs {
                if *input == from {
                    *input = to;
                    modified = true;
                }
            }

            // Handle RandomVariable parameters specially
            let new_expr = if let Expr::RandomVariable {
                distribution,
                mut parameters,
                is_observed,
                observed_value,
            } = expr.clone()
            {
                for param in &mut parameters {
                    if *param == from {
                        *param = to;
                        modified = true;
                    }
                }
                Expr::RandomVariable {
                    distribution,
                    parameters,
                    is_observed,
                    observed_value,
                }
            } else {
                expr
            };

            // Update the node if we made changes
            if modified {
                graph.update_expr_in_place(dependent_id, new_expr, inputs);
            }
        }
    }

    // Update computation pattern if needed
    if let crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } = &mut graph.pattern {
        for term in log_pdf_terms {
            if *term == from {
                *term = to;
            }
        }
    }

    // Remove the old node if it's no longer referenced
    if graph.get_dependents(from).is_none_or(<[ExprId]>::is_empty) {
        // Additional safety: Only remove if it's not in the required nodes
        let required = graph.required_nodes();
        if !required.contains(&from) {
            graph.remove_node(from);
            tracing::trace!("Removed unreferenced node {:?} after rewrite", from);
        }
    }
}

/// Check if rewriting `from` to `to` would create a cycle.
///
/// A cycle would be created if `from` is a descendant of `to`,
/// because then we'd be making something depend on its own descendant.
fn would_create_cycle(graph: &Graph, from: ExprId, to: ExprId) -> bool {
    // BFS to check if 'from' is reachable from 'to'
    let mut visited = FxHashSet::default();
    let mut queue = VecDeque::new();
    queue.push_back(to);
    visited.insert(to);

    while let Some(current) = queue.pop_front() {
        // Check dependencies of current node
        if let Some(deps) = graph.get_dependencies(current) {
            for &dep in deps {
                if dep == from {
                    // Found 'from' as a dependency of something reachable from 'to'
                    return true;
                }
                if visited.insert(dep) {
                    queue.push_back(dep);
                }
            }
        }

        // Also check RandomVariable parameters
        if let Some(Expr::RandomVariable { parameters, .. }) = graph.get_expr(current) {
            for &param in parameters {
                if param == from {
                    return true;
                }
                if visited.insert(param) {
                    queue.push_back(param);
                }
            }
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::Constraint;

    #[test]
    fn test_simple_rewrite() {
        let mut graph = Graph::new();

        // Create nodes: x + 0 = add
        let x = graph.next_node_id();
        graph.add_expr(
            x,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        let zero = graph.next_node_id();
        graph.add_expr(zero, Expr::Constant(0.0), vec![]);

        let add = graph.next_node_id();
        graph.add_expr(add, Expr::Add, vec![x, zero]);

        // Apply rewrite: replace add with x
        apply_rewrite(&mut graph, add, x);

        // Since add has no dependents and is not in log_pdf_terms, it should be removed
        assert!(!graph.contains_node(add));
    }

    #[test]
    fn test_rewrite_with_dependents() {
        let mut graph = Graph::new();

        // Create nodes: (x + 0) * 2 = y
        let x = graph.next_node_id();
        graph.add_expr(
            x,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        let zero = graph.next_node_id();
        graph.add_expr(zero, Expr::Constant(0.0), vec![]);

        let add = graph.next_node_id();
        graph.add_expr(add, Expr::Add, vec![x, zero]);

        let two = graph.next_node_id();
        graph.add_expr(two, Expr::Constant(2.0), vec![]);

        let mul = graph.next_node_id();
        graph.add_expr(mul, Expr::Mul, vec![add, two]);

        // Apply rewrite: replace add with x
        apply_rewrite(&mut graph, add, x);

        // The multiplication should now use x directly
        let mul_inputs = graph.get_inputs(mul);
        assert_eq!(mul_inputs.len(), 2);
        assert_eq!(mul_inputs[0], x);
        assert_eq!(mul_inputs[1], two);

        // The add node should be removed
        assert!(!graph.contains_node(add));
    }

    #[test]
    fn test_cycle_prevention() {
        let mut graph = Graph::new();

        // Create nodes: x = f(y), y = g(z)
        let z = graph.next_node_id();
        graph.add_expr(
            z,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        let y = graph.next_node_id();
        graph.add_expr(y, Expr::Exp, vec![z]);

        let x = graph.next_node_id();
        graph.add_expr(x, Expr::Log, vec![y]);

        // Try to rewrite y -> x (would create cycle: x depends on y)
        apply_rewrite(&mut graph, y, x);

        // The rewrite should be rejected, y should still exist
        assert!(graph.contains_node(y));

        // x should still depend on y
        let x_inputs = graph.get_inputs(x);
        assert_eq!(x_inputs[0], y);
    }

    #[test]
    fn test_self_rewrite_noop() {
        let mut graph = Graph::new();

        let x = graph.next_node_id();
        graph.add_expr(
            x,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        // Try to rewrite x -> x (no-op)
        apply_rewrite(&mut graph, x, x);

        // Nothing should change
        assert!(graph.contains_node(x));
    }

    #[test]
    fn test_rewrite_in_random_variable() {
        let mut graph = Graph::new();

        // Create nodes for Normal(mu, sigma)
        let mu = graph.next_node_id();
        graph.add_expr(
            mu,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        let zero = graph.next_node_id();
        graph.add_expr(zero, Expr::Constant(0.0), vec![]);

        let mu_plus_zero = graph.next_node_id();
        graph.add_expr(mu_plus_zero, Expr::Add, vec![mu, zero]);

        let sigma = graph.next_node_id();
        graph.add_expr(
            sigma,
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        let rv = graph.next_node_id();
        graph.add_expr(
            rv,
            Expr::RandomVariable {
                distribution: crate::infrastructure::distributions::DistributionKind::Normal,
                parameters: vec![mu_plus_zero, sigma],
                is_observed: false,
                observed_value: None,
            },
            vec![],
        );

        // Apply rewrite: replace mu_plus_zero with mu
        apply_rewrite(&mut graph, mu_plus_zero, mu);

        // The random variable should now use mu directly
        if let Some(Expr::RandomVariable { parameters, .. }) = graph.get_expr(rv) {
            assert_eq!(parameters[0], mu);
            assert_eq!(parameters[1], sigma);
        } else {
            panic!("RandomVariable not found");
        }

        // The mu_plus_zero node should be removed
        assert!(!graph.contains_node(mu_plus_zero));
    }

    #[test]
    fn test_rewrite_preserves_log_pdf_terms() {
        let mut graph = Graph::new();

        // Create a simple log PDF term
        let x = graph.next_node_id();
        graph.add_expr(
            x,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        let zero = graph.next_node_id();
        graph.add_expr(zero, Expr::Constant(0.0), vec![]);

        let x_plus_zero = graph.next_node_id();
        graph.add_expr(x_plus_zero, Expr::Add, vec![x, zero]);

        // Add as log PDF term
        graph.add_log_pdf_term(x_plus_zero);

        // Apply rewrite
        apply_rewrite(&mut graph, x_plus_zero, x);

        // Check that the pattern was updated
        if let crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } = &graph.pattern {
            assert!(log_pdf_terms.contains(&x));
            assert!(!log_pdf_terms.contains(&x_plus_zero));
        } else {
            panic!("Expected LogProbAccumulation pattern");
        }
    }

    #[test]
    fn test_integration_with_patterns() {
        use super::super::patterns::simplify_patterns;

        let mut graph = Graph::new();

        // Build: (x + 0) * (1 * y) = result
        let x = graph.next_node_id();
        graph.add_expr(
            x,
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        let y = graph.next_node_id();
        graph.add_expr(
            y,
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        let zero = graph.next_node_id();
        graph.add_expr(zero, Expr::Constant(0.0), vec![]);

        let one = graph.next_node_id();
        graph.add_expr(one, Expr::Constant(1.0), vec![]);

        // x + 0
        let x_plus_zero = graph.next_node_id();
        graph.add_expr(x_plus_zero, Expr::Add, vec![x, zero]);

        // 1 * y
        let one_times_y = graph.next_node_id();
        graph.add_expr(one_times_y, Expr::Mul, vec![one, y]);

        // (x + 0) * (1 * y)
        let result = graph.next_node_id();
        graph.add_expr(result, Expr::Mul, vec![x_plus_zero, one_times_y]);

        // Mark result as output
        graph.add_log_pdf_term(result);

        // Apply pattern simplification
        let changed = simplify_patterns(&mut graph);
        assert!(changed, "Expected simplification to make changes");

        // After simplification, the result should multiply x and y
        let result_inputs = graph.get_inputs(result);
        assert_eq!(result_inputs.len(), 2);

        // Check that we have x and y as inputs (order may vary)
        assert!(
            (result_inputs[0] == x && result_inputs[1] == y) || (result_inputs[0] == y && result_inputs[1] == x),
            "Expected result to directly multiply x and y, got {result_inputs:?}"
        );
    }
}
