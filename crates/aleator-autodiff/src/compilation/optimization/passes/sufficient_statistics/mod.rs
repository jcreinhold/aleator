//! Everything about IID observation compression to sufficient statistics.
//!
//! This module contains all logic for detecting and compressing groups
//! of IID observations into sufficient statistics for efficient computation.

mod compressor;
mod detector;

use super::OptimizationPass;
use crate::infrastructure::ir::Graph;

/// Pass that compresses IID observations to sufficient statistics.
///
/// This is the ONLY public interface for sufficient statistics compression.
/// All compression logic lives in this module.
pub struct SufficientStatisticsPass;

impl OptimizationPass for SufficientStatisticsPass {
    fn name(&self) -> &'static str {
        "compress-sufficient-statistics"
    }

    fn apply(&self, graph: &mut Graph) -> bool {
        // Delegate to the detector module's existing implementation
        let pass = detector::SufficientStatsPass;
        pass.apply(graph)
    }
}
