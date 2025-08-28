//! Common Subexpression Elimination optimization.
//!
//! This module identifies and eliminates duplicate computations in the graph,
//! replacing them with references to previously computed values.

use fxhash::FxHashMap;
use std::hash::Hash;
use tracing::debug;

use super::super::OptimizationPass;
use crate::infrastructure::ir::{Expr, ExprId, Graph};

/// A canonical representation of an expression for CSE.
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
enum Expression {
    /// A constant value (using bit representation for exact equality)
    Constant(u64),
    /// An operation with canonicalized inputs
    /// We store the string representation of the expression for hashing
    Operation { expr_str: String, inputs: Vec<ExprId> },
    /// A parameter reference
    Parameter(usize),
}

/// Performs common subexpression elimination on a computation graph.
///
/// This optimization identifies duplicate computations and replaces them
/// with references to the first occurrence, reducing redundant work.
pub struct CommonSubexpressionEliminator {
    /// Map from expressions to their first occurrence node
    expression_map: FxHashMap<Expression, ExprId>,
    /// Map from nodes to their replacement (if eliminated)
    replacements: FxHashMap<ExprId, ExprId>,
    /// Statistics for reporting
    eliminated_count: usize,
}

impl CommonSubexpressionEliminator {
    /// Create a new CSE optimizer.
    pub fn new() -> Self {
        Self {
            expression_map: FxHashMap::default(),
            replacements: FxHashMap::default(),
            eliminated_count: 0,
        }
    }

    /// Optimize a graph by eliminating common subexpressions.
    ///
    /// Returns true if any optimizations were made.
    pub fn optimize(&mut self, graph: &mut Graph) -> bool {
        debug!(
            "Starting CSE optimization on graph with {} nodes",
            graph.nodes().count()
        );

        // Debug: Show parameters before CSE
        let params_before: Vec<_> = graph.parameters();
        debug!("Parameters before CSE: {:?}", params_before);

        // First pass: identify common subexpressions
        self.identify_common_subexpressions(graph);

        // Second pass: rewrite the graph
        if self.replacements.is_empty() {
            debug!("CSE found no duplicate computations");
            false
        } else {
            self.rewrite_graph(graph);
            debug!("CSE eliminated {} duplicate computations", self.eliminated_count);
            true
        }
    }

    /// Check if a node is used as input to distribution operations.
    /// Such nodes shouldn't be merged as they serve different distribution contexts.
    fn is_distribution_input(&self, node_id: ExprId, graph: &Graph) -> bool {
        // Check if this node is directly used by any distribution operation
        if let Some(dependents) = graph.get_dependents(node_id) {
            for &dep_id in dependents {
                if let Some(expr) = graph.get_expr(dep_id)
                    && Self::is_distribution_operation(expr)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Identify common subexpressions in the graph.
    fn identify_common_subexpressions(&mut self, graph: &Graph) {
        // Process nodes in topological order to ensure dependencies are processed first
        let order = match graph.topological_order() {
            Ok(order) => order,
            Err(e) => {
                debug!("Cannot perform CSE on graph with cycles: {:?}", e);
                return;
            }
        };

        for node_id in order {
            if let Some(expr) = graph.get_expr(node_id) {
                // Skip distribution operations - they represent distinct observations
                // even if they have the same inputs (e.g., multiple samples from same distribution)
                if Self::is_distribution_operation(expr) {
                    continue;
                }

                // Skip nodes that are inputs to distributions
                // These serve different distribution contexts and shouldn't be merged
                if self.is_distribution_input(node_id, graph) {
                    debug!("Skipping distribution input node {:?} from CSE", node_id);
                    continue;
                }

                let canonical_expr = self.node_to_expression(node_id, graph, expr);

                // Check if we've seen this expression before
                if let Some(&existing_id) = self.expression_map.get(&canonical_expr) {
                    // Found a duplicate!
                    if existing_id != node_id {
                        #[cfg(debug_assertions)]
                        {
                            let node_name = graph.format_node_debug(node_id);
                            let existing_name = graph.format_node_debug(existing_id);
                            debug!(
                                "CSE: Found duplicate - {} duplicates {}, expr: {:?}",
                                node_name, existing_name, expr
                            );
                        }
                        #[cfg(not(debug_assertions))]
                        debug!(
                            "CSE: Found duplicate - Node {:?} duplicates Node {:?}, expr: {:?}",
                            node_id, existing_id, expr
                        );
                        self.replacements.insert(node_id, existing_id);
                        self.eliminated_count += 1;
                    }
                } else {
                    // First occurrence of this expression
                    self.expression_map.insert(canonical_expr, node_id);
                }
            }
        }
    }

    /// Convert a node to its canonical expression representation.
    fn node_to_expression(&self, node_id: ExprId, graph: &Graph, expr: &Expr) -> Expression {
        match expr {
            Expr::Parameter { index, .. } => Expression::Parameter(*index),
            Expr::Constant(value) => {
                // Use bit representation for exact floating-point equality
                Expression::Constant(value.to_bits())
            }
            Expr::RandomVariable { .. } => {
                // RandomVariable nodes are not eligible for CSE
                // They represent unique probabilistic entities
                // Use a unique constant that changes each time to avoid CSE
                Expression::Constant(node_id.0 as u64)
            }
            _ => {
                // All other expressions are operations
                let inputs = graph.get_inputs(node_id);

                // Canonicalize inputs by following replacements
                let canonical_inputs: Vec<ExprId> = inputs.iter().map(|&id| self.get_canonical_id(id)).collect();

                // For commutative operations, sort inputs for canonical form
                let canonical_inputs = if Self::is_commutative(expr) {
                    let mut sorted = canonical_inputs;
                    sorted.sort_by_key(|id| id.0);
                    sorted
                } else {
                    canonical_inputs
                };

                Expression::Operation {
                    expr_str: format!("{expr:?}"),
                    inputs: canonical_inputs,
                }
            }
        }
    }

    /// Get the canonical ID for a node (following replacement chain).
    fn get_canonical_id(&self, id: ExprId) -> ExprId {
        // Follow the chain of replacements to find the ultimate canonical node
        let mut current = id;
        let mut visited = fxhash::FxHashSet::default();

        while let Some(&replacement) = self.replacements.get(&current) {
            // Detect cycles in replacement chain (shouldn't happen but let's be safe)
            if !visited.insert(current) {
                // Cycle detected, return original ID
                return id;
            }
            current = replacement;
        }

        current
    }

    /// Check if an operation is commutative.
    fn is_commutative(expr: &Expr) -> bool {
        matches!(expr, Expr::Add | Expr::Mul | Expr::Max | Expr::Min)
    }

    /// Check if an operation is a distribution operation (log PDF/PMF).
    /// These represent distinct observations and shouldn't be merged by CSE.
    fn is_distribution_operation(computation: &Expr) -> bool {
        matches!(
            computation,
            Expr::NormalLogPdf
                | Expr::BetaLogPdf
                | Expr::GammaLogPdf
                | Expr::UniformLogPdf
                | Expr::ExponentialLogPdf
                | Expr::BernoulliLogPmf
                | Expr::BinomialLogPmf
                | Expr::CategoricalLogPmf
                | Expr::NormalBatchLogPdf
                | Expr::BetaBatchLogPdf
                | Expr::GammaBatchLogPdf
                | Expr::UniformBatchLogPdf
                | Expr::ExponentialBatchLogPdf
        )
    }

    /// Rewrite the graph to use canonical nodes.
    fn rewrite_graph(&self, graph: &mut Graph) {
        // First, update all operation inputs to use canonical nodes
        // We need to collect the updates first, then apply them
        let mut updates = Vec::new();
        let node_ids: Vec<_> = graph.nodes().map(|(id, _)| id).collect();
        for id in node_ids {
            // Update ALL nodes, including those marked for removal
            // This is critical: nodes marked for removal might still be referenced
            // by other nodes, so we must update their inputs to canonical IDs first
            let inputs = graph.get_inputs(id);
            if !inputs.is_empty() {
                let canonical_inputs: Vec<_> = inputs.iter().map(|&input| self.get_canonical_id(input)).collect();

                // Only update if inputs changed
                if canonical_inputs != inputs {
                    updates.push((id, canonical_inputs));
                }
            }
        }

        // Apply updates by recreating nodes with new inputs
        for (id, new_inputs) in updates {
            if let Some(expr) = graph.get_expr(id).cloned() {
                // Update the expression with new inputs
                graph.update_expr_in_place(id, expr, new_inputs);
            }
        }

        // Validate that we haven't created any broken references before removing nodes
        #[cfg(debug_assertions)]
        {
            for (id, _) in graph.nodes() {
                for &input_id in graph.get_inputs(id) {
                    // Check if this input is going to be removed
                    if self.replacements.contains_key(&input_id) {
                        let canonical_id = self.get_canonical_id(input_id);
                        panic!(
                            "CSE bug: Node {id:?} references {input_id:?} which will be removed (should reference {canonical_id:?} instead)"
                        );
                    }
                }
            }
        }

        // Update pattern outputs before removing nodes
        use crate::infrastructure::ir::ComputationPattern;
        match &mut graph.pattern {
            ComputationPattern::DirectOutput { output_node } => {
                *output_node = self.get_canonical_id(*output_node);
            }
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                for term in log_pdf_terms.iter_mut() {
                    *term = self.get_canonical_id(*term);
                }
                // Remove duplicate terms
                log_pdf_terms.retain(|&id| !self.replacements.contains_key(&id));
            }
        }

        // Now remove duplicate nodes
        for &duplicate_id in self.replacements.keys() {
            #[cfg(debug_assertions)]
            {
                let dup_name = graph.format_node_debug(duplicate_id);
                let replacement_id = self.replacements[&duplicate_id];
                let replacement_name = graph.format_node_debug(replacement_id);
                debug!(
                    "CSE: Removing duplicate node {}, replaced by {}",
                    dup_name, replacement_name
                );
            }
            #[cfg(not(debug_assertions))]
            debug!(
                "CSE: Removing duplicate node {:?}, replaced by {:?}",
                duplicate_id,
                self.replacements.get(&duplicate_id)
            );
            graph.remove_node(duplicate_id);
        }
    }
}

impl Default for CommonSubexpressionEliminator {
    fn default() -> Self {
        Self::new()
    }
}

/// Wrapper to expose CSE as an `OptimizationPass`.
pub struct CommonSubexpressionElimination;

impl CommonSubexpressionElimination {
    pub fn new() -> Self {
        Self
    }
}

impl OptimizationPass for CommonSubexpressionElimination {
    fn name(&self) -> &'static str {
        "common-subexpression-elimination"
    }

    fn apply(&self, graph: &mut Graph) -> bool {
        let mut eliminator = CommonSubexpressionEliminator::new();
        eliminator.optimize(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, GraphBuilder};

    #[test]
    fn test_cse_simple_duplicate() {
        let mut builder = GraphBuilder::new();

        // Create: y = (x + 1) + (x + 1)
        let x = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let one = builder.add_expression(Expr::Constant(1.0), vec![]);

        // First x + 1
        let expr1 = builder.add_expression(Expr::Add, vec![x, one]);

        // Second x + 1 (duplicate)
        let expr2 = builder.add_expression(Expr::Add, vec![x, one]);

        // Add them together
        let _y = builder.add_expression(Expr::Add, vec![expr1, expr2]);

        let mut graph = builder.build().unwrap();
        let initial_nodes = graph.nodes().count();

        // Apply CSE
        let mut cse = CommonSubexpressionEliminator::new();
        let optimized = cse.optimize(&mut graph);

        assert!(optimized);
        assert_eq!(cse.eliminated_count, 1);
        assert!(graph.nodes().count() < initial_nodes);
    }

    #[test]
    fn test_cse_commutative() {
        let mut builder = GraphBuilder::new();

        // Create: y = (a + b) + (b + a)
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

        // a + b
        let expr1 = builder.add_expression(Expr::Add, vec![a, b]);

        // b + a (should be recognized as duplicate due to commutativity)
        let expr2 = builder.add_expression(Expr::Add, vec![b, a]);

        let _y = builder.add_expression(Expr::Add, vec![expr1, expr2]);

        let mut graph = builder.build().unwrap();

        // Apply CSE
        let mut cse = CommonSubexpressionEliminator::new();
        let optimized = cse.optimize(&mut graph);

        assert!(optimized);
        assert_eq!(cse.eliminated_count, 1);
    }

    #[test]
    fn test_cse_no_duplicates() {
        let mut builder = GraphBuilder::new();

        // Create: y = (x + 1) + (x + 1)
        let x = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let one = builder.add_expression(Expr::Constant(1.0), vec![]);

        let x_plus_1 = builder.add_expression(Expr::Add, vec![x, one]);
        let x_minus_1 = builder.add_expression(Expr::Sub, vec![x, one]);
        let _y = builder.add_expression(Expr::Mul, vec![x_plus_1, x_minus_1]);

        let mut graph = builder.build().unwrap();
        let initial_nodes = graph.nodes().count();

        // Apply CSE
        let mut cse = CommonSubexpressionEliminator::new();
        let optimized = cse.optimize(&mut graph);

        assert!(!optimized);
        assert_eq!(cse.eliminated_count, 0);
        assert_eq!(graph.nodes().count(), initial_nodes);
    }
}
