//! Graph optimization passes.
//!
//! Each pass is a pure function that transforms graphs while
//! preserving probabilistic semantics.

use crate::infrastructure::ir::Graph;

pub mod conjugate;
pub mod constant_folding;
pub mod dead_code;
pub mod normal_chain;
pub mod sufficient_stats;

/// A graph optimization pass.
///
/// This is a deep module - the complexity of graph transformation
/// is hidden behind this simple interface.
pub trait OptimizationPass: Send + Sync {
    /// Unique name for debugging and logging.
    fn name(&self) -> &'static str;

    /// Apply the transformation, returning a transformed graph.
    /// Returns None if no transformation was applicable.
    ///
    /// The implementation should:
    /// 1. Analyze the graph to find applicable patterns
    /// 2. If found, create a new transformed graph
    /// 3. Otherwise return None
    ///
    /// Invariants are checked by the orchestrator after each pass.
    fn apply(&self, graph: &Graph) -> Option<Graph>;

    /// Priority for pass ordering (higher = earlier).
    /// Default is 0.
    fn priority(&self) -> i32 {
        0
    }
}
