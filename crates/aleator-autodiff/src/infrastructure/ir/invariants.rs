//! Graph invariants that must be maintained through optimizations.
//!
//! This module provides checks to ensure the graph remains valid after
//! any transformation, catching bugs early in development.

use super::Graph;
use std::collections::BTreeSet;

/// Collection of graph invariant checks.
pub struct GraphInvariants;

impl GraphInvariants {
    /// Verify that parameter count and indices are preserved.
    pub fn check_parameters(graph: &Graph) -> Result<(), String> {
        let params = graph.parameters();
        let expected_count = graph.num_parameters();

        if params.len() != expected_count {
            return Err(format!(
                "Parameter count mismatch: expected {}, found {}",
                expected_count,
                params.len()
            ));
        }

        // Check for missing indices
        let indices: BTreeSet<_> = params.iter().map(|(_, idx, _)| *idx).collect();
        for i in 0..expected_count {
            if !indices.contains(&i) {
                return Err(format!("Missing parameter index: {i}"));
            }
        }

        // Verify parameter registry is consistent
        for (node_id, index, _) in &params {
            if let Some(registry_node) = graph.get_parameter_node(*index) {
                if registry_node != *node_id {
                    return Err(format!(
                        "Parameter registry mismatch: index {index} maps to {registry_node:?} in registry but {node_id:?} in nodes"
                    ));
                }
            } else {
                return Err(format!("Parameter index {index} missing from registry"));
            }
        }

        Ok(())
    }

    /// Verify that all node references are valid.
    pub fn check_references(graph: &Graph) -> Result<(), String> {
        for (node_id, _node) in graph.nodes() {
            // Check all inputs including those from distributions
            let inputs = graph.get_inputs(node_id);
            for input_id in inputs {
                if !graph.contains_node(*input_id) {
                    return Err(format!("Node {node_id:?} references non-existent input {input_id:?}"));
                }
            }
        }

        // Check pattern references
        use super::ComputationPattern;
        match &graph.pattern {
            ComputationPattern::DirectOutput { output_node } => {
                if !graph.contains_node(*output_node) {
                    return Err(format!(
                        "DirectOutput pattern references non-existent node {output_node:?}"
                    ));
                }
            }
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                for &term_id in log_pdf_terms {
                    if !graph.contains_node(term_id) {
                        return Err(format!(
                            "LogProbAccumulation pattern references non-existent node {term_id:?}"
                        ));
                    }
                }
            }
        }

        Ok(())
    }

    /// Verify that the graph is acyclic.
    pub fn check_acyclic(graph: &Graph) -> Result<(), String> {
        match graph.topological_order() {
            Ok(_) => Ok(()),
            Err(e) => Err(format!("Graph contains cycles: {e:?}")),
        }
    }

    /// Run all invariant checks.
    pub fn check_all(graph: &Graph) -> Result<(), String> {
        Self::check_parameters(graph)?;
        Self::check_references(graph)?;
        Self::check_acyclic(graph)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, Expr, GraphBuilder};

    #[test]
    fn test_valid_graph_passes_invariants() {
        let mut builder = GraphBuilder::new();
        let x = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let y = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let sum = builder.add_expression(Expr::Add, vec![x, y]);
        builder.mark_as_direct_output(sum);

        let graph = builder.build().unwrap();
        assert!(GraphInvariants::check_all(&graph).is_ok());
    }

    #[test]
    fn test_missing_parameter_detected() {
        let mut graph = Graph::new();
        // Add parameter with index 1 but not 0
        graph.add_expr(
            crate::infrastructure::ir::ExprId(0),
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );

        let result = GraphInvariants::check_parameters(&graph);
        assert!(result.is_err());
        let err_msg = result.unwrap_err();
        // When we add parameter with index 1, the graph thinks it has 2 parameters (0 and 1)
        // but parameter 0 is missing, so we get a count mismatch first
        assert!(
            err_msg.contains("Parameter count mismatch") || err_msg.contains("Missing parameter index: 0"),
            "Unexpected error message: {err_msg}"
        );
    }
}
