//! Graph optimization orchestrator.
//!
//! This module coordinates multiple optimization passes to transform
//! computation graphs into more efficient forms.

use crate::infrastructure::ir::{Graph, invariants::GraphInvariants};
use tracing::{debug, error, info};

// Use the passes module from the parent directory
use super::passes;
use passes::OptimizationPass;

/// Graph optimizer that applies multiple transformation passes.
///
/// This is a deep module that hides the complexity of:
/// - Pass ordering and priorities
/// - Fixed-point iteration
/// - Invariant validation
/// - Performance tracking
pub struct GraphOptimizer {
    /// Optimization passes to apply, sorted by priority.
    passes: Vec<Box<dyn OptimizationPass>>,
    /// Maximum iterations before giving up.
    max_iterations: usize,
    /// Whether to validate invariants after each pass.
    validate_invariants: bool,
}

impl GraphOptimizer {
    /// Create a new optimizer with default passes.
    pub fn new() -> Self {
        let mut passes: Vec<Box<dyn OptimizationPass>> = vec![
            Box::new(passes::ConjugateCollapsePass),
            Box::new(passes::NormalChainCollapsePass),
            Box::new(passes::SufficientStatisticsPass),
            Box::new(passes::ConstantFoldingPass),
            Box::new(passes::DeadNodeEliminationPass),
            Box::new(passes::AlgebraicSimplificationPass),
            Box::new(passes::MarginalizationPass::new(false)), // Disabled by default
        ];

        // Sort by priority (higher priority runs first)
        passes.sort_by_key(|p| -p.priority());

        Self {
            passes,
            max_iterations: 10,
            validate_invariants: true,
        }
    }

    /// Create an optimizer with custom passes.
    pub fn with_passes(passes: Vec<Box<dyn OptimizationPass>>) -> Self {
        let mut passes = passes;
        passes.sort_by_key(|p| -p.priority());

        Self {
            passes,
            max_iterations: 10,
            validate_invariants: true,
        }
    }

    /// Set the maximum number of iterations.
    pub fn max_iterations(mut self, max: usize) -> Self {
        self.max_iterations = max;
        self
    }

    /// Enable or disable invariant validation.
    pub fn validate_invariants(mut self, validate: bool) -> Self {
        self.validate_invariants = validate;
        self
    }

    /// Optimize a graph by applying transformation passes.
    ///
    /// Runs passes in priority order until a fixed point is reached
    /// or the maximum iteration count is exceeded.
    pub fn optimize(&self, mut graph: Graph) -> Graph {
        // Validate input
        if self.validate_invariants
            && let Err(e) = GraphInvariants::check_all(&graph)
        {
            error!("Input graph violates invariants: {}", e);
            return graph;
        }

        let initial_node_count = graph.node_count();
        debug!("Starting optimization with {} nodes", initial_node_count);

        for iteration in 0..self.max_iterations {
            let mut changed = false;

            for pass in &self.passes {
                let old_count = graph.node_count();
                if pass.apply(&mut graph) {
                    // Validate transformed graph
                    if self.validate_invariants
                        && let Err(e) = GraphInvariants::check_all(&graph)
                    {
                        error!("Pass {} violated invariants: {}", pass.name(), e);
                        // TODO: Should we rollback here? For now, continue with violated graph
                    }

                    let new_count = graph.node_count();
                    debug!(
                        "Pass {} modified graph: {} -> {} nodes",
                        pass.name(),
                        old_count,
                        new_count
                    );

                    changed = true;
                    break; // Restart from first pass
                }
            }

            if !changed {
                info!(
                    "Optimization reached fixed point after {} iterations ({} -> {} nodes)",
                    iteration + 1,
                    initial_node_count,
                    graph.node_count()
                );
                break;
            }
        }

        if graph.node_count() < initial_node_count {
            info!(
                "Optimization reduced graph size by {:.1}% ({} -> {} nodes)",
                100.0 * (1.0 - graph.node_count() as f64 / initial_node_count as f64),
                initial_node_count,
                graph.node_count()
            );
        }

        graph
    }

    /// Check if a graph can be fully analytically solved.
    ///
    /// A graph is analytical if it contains only:
    /// - Constants
    /// - Parameters
    /// - Posterior distributions
    /// - Simple arithmetic operations
    pub fn is_analytical(&self, graph: &Graph) -> bool {
        use crate::infrastructure::ir::Node;

        for (_, node) in graph.nodes() {
            match node {
                Node::Parameter { .. } | Node::Constant(_) => {}
                Node::Computation { expression, .. } => {
                    // Only basic arithmetic is analytical
                    use crate::infrastructure::ir::{Expr, MathOp};
                    match expression {
                        Expr::Math(math_op) => match math_op {
                            MathOp::Add
                            | MathOp::Sub
                            | MathOp::Mul
                            | MathOp::Div
                            | MathOp::Neg
                            | MathOp::Inv
                            | MathOp::Sqrt => continue,
                            _ => return false,
                        },
                        // Non-math operations are not analytical
                        _ => return false,
                    }
                }
                Node::RandomVariable { is_observed, .. } => {
                    // Observed random variables are not analytical (they contribute to likelihood)
                    if *is_observed {
                        return false;
                    }
                    // Unobserved random variables can be analytical after optimization
                }
            }
        }

        true
    }
}

impl Default for GraphOptimizer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::distributions::DistributionKind;
    use crate::infrastructure::ir::{Constraint, GraphBuilder};

    #[test]
    fn test_optimizer_preserves_valid_graph() {
        let mut builder = GraphBuilder::new();

        // Simple graph: param -> op -> output
        let p = builder.add_parameter(0, Constraint::Unconstrained);
        let squared = builder.add_expression(crate::infrastructure::ir::OpType::Mul, vec![p, p]);
        builder.mark_as_log_pdf_term(squared);

        let graph = builder.build().unwrap();
        let optimizer = GraphOptimizer::new();
        let optimized = optimizer.optimize(graph.clone());

        // Should preserve the graph structure
        assert_eq!(optimized.node_count(), graph.node_count());
    }

    #[test]
    fn test_analytical_detection() {
        let mut builder = GraphBuilder::new();

        // Analytical graph: just parameters and arithmetic
        let p1 = builder.add_parameter(0, Constraint::Unconstrained);
        let p2 = builder.add_parameter(1, Constraint::Unconstrained);
        let sum = builder.add_expression(crate::infrastructure::ir::OpType::Add, vec![p1, p2]);
        builder.mark_as_direct_output(sum);

        let graph = builder.build().unwrap();
        let optimizer = GraphOptimizer::new();

        assert!(optimizer.is_analytical(&graph));
    }

    #[test]
    fn test_non_analytical_detection() {
        let mut builder = GraphBuilder::new();

        // Non-analytical: contains distributions
        let mean = builder.add_constant(0.0);
        let std = builder.add_constant(1.0);
        let rv = builder.add_random_variable(
            DistributionKind::Normal,
            vec![mean, std],
            true, // observed
            Some(2.5),
        );
        builder.mark_as_log_pdf_term(rv);

        let graph = builder.build().unwrap();
        let optimizer = GraphOptimizer::new();

        assert!(!optimizer.is_analytical(&graph));
    }
}
