//! Pass that marginalizes discrete variables to enable HMC/NUTS.
//!
//! This module contains all logic related to marginalizing discrete variables
//! from probabilistic models. Everything you need for marginalization is here.

mod analyzer;
mod integration_tests;
mod marginalization_tests;
mod patterns;
mod transforms;

pub use analyzer::{DiscreteVariableAnalyzer, MarginalizationComplexity};
pub use transforms::MarginalizationCompiler;

use crate::infrastructure::ir::Graph;

use super::OptimizationPass;

/// Pass that marginalizes discrete variables to enable HMC/NUTS.
///
/// This is the ONLY public interface for marginalization. All marginalization
/// logic lives in this module - no hunting required.
#[derive(Default)]
pub struct MarginalizationPass {
    /// Whether to attempt marginalization of discrete variables
    enabled: bool,
}

impl MarginalizationPass {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }
}

impl OptimizationPass for MarginalizationPass {
    fn name(&self) -> &'static str {
        "marginalize-discrete-variables"
    }

    fn apply(&self, graph: &mut Graph) -> bool {
        if !self.enabled {
            tracing::debug!("Marginalization pass is disabled");
            return false;
        }

        // All logic is in this module - no hunting required
        let mut analyzer = DiscreteVariableAnalyzer::new();
        let has_discrete = analyzer.analyze(graph);

        if !has_discrete {
            tracing::debug!("No discrete variables found in graph");
            return false;
        }

        let opportunities = analyzer.opportunities();
        tracing::info!("Found {} discrete marginalization opportunities", opportunities.len());

        // Report non-marginalizable cases for user awareness
        for opportunity in opportunities {
            if opportunity.complexity == MarginalizationComplexity::Intractable {
                tracing::warn!(
                    "Cannot marginalize discrete node {:?}: intractable complexity (support too large)",
                    opportunity.discrete_node
                );
            } else if opportunity.complexity == MarginalizationComplexity::Expensive && opportunity.pattern.is_none() {
                tracing::info!(
                    "Skipping expensive marginalization of node {:?}: no conjugate pattern detected",
                    opportunity.discrete_node
                );
            }
        }

        let mut compiler = MarginalizationCompiler::new();
        let transformed = compiler.marginalize_discrete_variables(graph, &analyzer);

        if transformed {
            let stats = compiler.stats();
            tracing::info!(
                "Marginalization complete: {} transformed, {} cached, {} failed",
                stats.transformed_nodes,
                stats.cached_transformations,
                stats.failed_transformations
            );
        }

        transformed
    }
}
