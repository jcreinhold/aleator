//! Everything about algebraic expression simplification.
//!
//! This module contains all logic for simplifying algebraic expressions,
//! including common subexpression elimination and algebraic rewrites.

pub mod cse;
mod patterns;
mod rewriter;

pub use cse::CommonSubexpressionElimination;

use super::OptimizationPass;
use crate::infrastructure::ir::Graph;

/// Pass that simplifies algebraic expressions.
///
/// This is the main public interface for algebraic simplification.
/// All simplification logic lives in this module.
pub struct AlgebraicSimplificationPass;

impl OptimizationPass for AlgebraicSimplificationPass {
    fn name(&self) -> &'static str {
        "algebraic-simplification"
    }

    fn apply(&self, graph: &mut Graph) -> bool {
        let mut changed = false;

        // Apply pattern-based simplifications
        changed |= patterns::simplify_patterns(graph);

        // Apply CSE after pattern simplification
        let cse = CommonSubexpressionElimination::new();
        changed |= cse.apply(graph);

        changed
    }
}
