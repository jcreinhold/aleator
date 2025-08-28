//! Graph optimization passes.
//!
//! Each pass is self-contained in its own module with all related logic.
//! The directory structure makes it screamingly obvious where to find things:
//! - `marginalization/` - I marginalize discrete variables
//! - `conjugate_collapse/` - I collapse conjugate prior-posterior pairs  
//! - `sufficient_statistics/` - I compress IID observations
//! - `algebraic_simplification/` - I simplify algebraic expressions

use crate::infrastructure::ir::Graph;

// Self-contained optimization modules
pub mod algebraic_simplification;
pub mod conjugate_collapse;
pub mod marginalization;
pub mod sufficient_statistics;

// Simple single-file passes
pub mod constant_folding_pass;
pub mod dead_code_elimination;
pub mod normal_chain_collapse;
pub mod tree_balancing;

// Re-export all passes for convenience
pub use algebraic_simplification::AlgebraicSimplificationPass;
pub use conjugate_collapse::ConjugateCollapsePass;
pub use constant_folding_pass::ConstantFoldingPass;
pub use dead_code_elimination::DeadNodeEliminationPass;
pub use marginalization::MarginalizationPass;
pub use normal_chain_collapse::NormalChainCollapsePass;
pub use sufficient_statistics::SufficientStatisticsPass;
pub use tree_balancing::TreeBalancingPass;

/// A graph optimization pass.
///
/// This is a deep module - complex transformation logic is hidden
/// behind this minimal interface.
///
/// Design rationale: We chose mutable transformation over functional
/// purity because optimization passes typically make localized changes
/// to large graphs. Cloning thousands of nodes to modify five would
/// create unnecessary allocation pressure during fixed-point iteration.
pub trait OptimizationPass: Send + Sync {
    /// Unique name for debugging and logging.
    fn name(&self) -> &'static str;

    /// Apply transformations to the graph in-place.
    ///
    /// Returns true if any changes were made.
    fn apply(&self, graph: &mut Graph) -> bool;

    /// Priority for pass ordering (higher = earlier).
    fn priority(&self) -> i32 {
        0
    }
}
