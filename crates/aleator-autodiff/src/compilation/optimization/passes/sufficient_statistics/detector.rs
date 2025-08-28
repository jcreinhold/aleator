//! Detection of IID observation groups for compression.
//!
//! This module identifies groups of IID observations that can be
//! compressed into sufficient statistics.

use super::super::OptimizationPass;
use super::compressor;
use crate::infrastructure::distributions::DistributionKind;
use crate::infrastructure::ir::{Expr, ExprId, Graph};
use fxhash::FxHashMap;

/// Optimization pass that replaces IID observations with sufficient statistics.
///
/// Mathematical correctness (Factorization Theorem):
/// For X₁,...,Xₙ ~ N(μ, σ²) IID:
/// p(x₁,...,xₙ|μ,σ) = (2πσ²)^(-n/2) exp(-Σ(xᵢ-μ)²/2σ²)
///                  = (2πσ²)^(-n/2) exp(-nS²/2σ² - n(X̄-μ)²/2σ²)
/// where X̄ = sample mean, S² = sample variance
///
/// The sufficient statistics are (n, X̄, S²) or equivalently (n, `ΣXᵢ`, `ΣXᵢ²`)
pub struct SufficientStatsPass;

impl OptimizationPass for SufficientStatsPass {
    fn name(&self) -> &'static str {
        "sufficient-statistics"
    }

    fn priority(&self) -> i32 {
        5 // Run after structural optimizations
    }

    #[allow(clippy::match_same_arms)] // Arms have different semantic meanings despite same values
    fn apply(&self, graph: &mut Graph) -> bool {
        // Find groups of IID observations
        let iid_groups = self.find_iid_groups(graph);

        if iid_groups.is_empty() {
            tracing::debug!("No IID observation groups found");
            return false;
        }

        // Report detected groups
        let total_observations: usize = iid_groups.iter().map(|(_, obs)| obs.len()).sum();
        tracing::info!(
            "Found {} IID groups with {} total observations",
            iid_groups.len(),
            total_observations
        );

        // Only compress if we have substantial groups
        // Lower threshold for more aggressive compression
        let compression_threshold = 5; // Reduced from 10 for better optimization
        let worth_compressing: Vec<_> = iid_groups
            .into_iter()
            .filter(|(params, obs)| {
                let should_compress = obs.len() >= compression_threshold;
                if !should_compress {
                    tracing::debug!(
                        "Skipping {} group with {} observations (below threshold {})",
                        params.distribution_type,
                        obs.len(),
                        compression_threshold
                    );
                }
                should_compress
            })
            .collect();

        if worth_compressing.is_empty() {
            tracing::info!("No groups large enough for compression");
            return false;
        }

        // Track compression efficiency
        let mut nodes_before = 0;
        let mut nodes_after = 0;

        // Apply compression to all groups
        for (param_info, observations) in worth_compressing {
            let obs_count = observations.len();
            nodes_before += obs_count;

            let dist_type = param_info.distribution_type;

            tracing::debug!(
                "Compressing {} {} observations to sufficient statistics",
                obs_count,
                dist_type
            );

            self.compress_to_sufficient_stats(graph, &param_info, &observations);

            // Each compression typically creates 1-3 new nodes
            nodes_after += match dist_type {
                "normal" => 3,                  // sqrt_n, new_std, summary
                "exponential" | "poisson" => 2, // n, summary
                _ => 2,                         // default: n, summary
            };
        }

        let compression_ratio = 1.0 - (f64::from(nodes_after) / nodes_before as f64);
        tracing::info!(
            "Compressed {} observations to {} nodes ({:.1}% reduction)",
            nodes_before,
            nodes_after,
            compression_ratio * 100.0
        );

        true
    }
}

/// Information about a distribution's parameters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DistributionParams {
    distribution_type: &'static str,
    param_nodes: Vec<ExprId>,
}

impl SufficientStatsPass {
    /// Find groups of IID observations from the same distribution.
    fn find_iid_groups(&self, graph: &Graph) -> Vec<(DistributionParams, Vec<(ExprId, f64)>)> {
        let mut groups: FxHashMap<DistributionParams, Vec<(ExprId, f64)>> = FxHashMap::default();

        // Look for observed random variables
        for (node_id, node) in graph.nodes() {
            if let Expr::RandomVariable {
                distribution,
                parameters,
                is_observed: true,
                observed_value: Some(value),
                ..
            } = node
            {
                // Extract distribution parameters using the new unified system
                if let Some(params) = self.extract_distribution_params(*distribution, parameters) {
                    groups.entry(params).or_default().push((node_id, *value));
                }
            }
        }

        groups.into_iter().collect()
    }

    /// Extract parameters from a distribution for grouping.
    /// Uses the unified `DistributionKind` system instead of the old Distribution enum.
    fn extract_distribution_params(
        &self,
        dist_kind: DistributionKind,
        param_nodes: &[ExprId],
    ) -> Option<DistributionParams> {
        // Map DistributionKind to string name for compatibility
        // This could be refactored later to use DistributionKind directly
        let distribution_type = match dist_kind {
            DistributionKind::Normal => "normal",
            DistributionKind::Exponential => "exponential",
            DistributionKind::Poisson => "poisson",
            DistributionKind::Gamma => "gamma",
            DistributionKind::Beta => "beta",
            DistributionKind::Bernoulli => "bernoulli",
            DistributionKind::Binomial => "binomial",
            DistributionKind::Uniform => "uniform",
            _ => {
                // Log unsupported distributions for visibility
                tracing::trace!("Distribution type not supported for sufficient statistics compression");
                return None;
            }
        };

        Some(DistributionParams {
            distribution_type,
            param_nodes: param_nodes.to_vec(),
        })
    }

    /// Compress observations to sufficient statistics.
    fn compress_to_sufficient_stats(
        &self,
        graph: &mut Graph,
        params: &DistributionParams,
        observations: &[(ExprId, f64)],
    ) {
        match params.distribution_type {
            "normal" => compressor::compress_normal_observations(graph, &params.param_nodes, observations),
            "exponential" => compressor::compress_exponential_observations(graph, &params.param_nodes, observations),
            "poisson" => compressor::compress_poisson_observations(graph, &params.param_nodes, observations),
            "gamma" => compressor::compress_gamma_observations(graph, &params.param_nodes, observations),
            "beta" => compressor::compress_beta_observations(graph, &params.param_nodes, observations),
            "bernoulli" => compressor::compress_bernoulli_observations(graph, &params.param_nodes, observations),
            "binomial" => compressor::compress_binomial_observations(graph, &params.param_nodes, observations),
            "uniform" => compressor::compress_uniform_observations(graph, &params.param_nodes, observations),
            _ => {
                tracing::warn!(
                    "No compression implementation for {} distribution",
                    params.distribution_type
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::distributions::DistributionKind;
    use crate::infrastructure::ir::{Constraint, GraphBuilder};

    #[test]
    fn test_normal_sufficient_statistics() {
        let mut builder = GraphBuilder::new();

        // Create parameter and 20 IID Normal observations
        let mu = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let sigma = builder.add_expression(Expr::Constant(1.0), vec![]);

        let observations = vec![
            1.2, 0.8, 1.5, 0.9, 1.1, 1.3, 0.7, 1.4, 1.0, 1.2, 0.9, 1.1, 1.3, 0.8, 1.2, 1.0, 1.4, 0.9, 1.1, 1.2,
        ];

        let mut obs_nodes = Vec::new();
        for &value in &observations {
            let obs = builder.add_expression(
                Expr::RandomVariable {
                    distribution: DistributionKind::Normal,
                    parameters: vec![mu, sigma],
                    is_observed: true,
                    observed_value: Some(value),
                },
                vec![mu, sigma],
            );
            builder.mark_as_log_pdf_term(obs);
            obs_nodes.push(obs);
        }

        let graph = builder.build().unwrap();
        let initial_count = graph.node_count();

        // Apply optimization
        let pass = SufficientStatsPass;
        let mut graph_copy = graph;
        let applied = pass.apply(&mut graph_copy);

        assert!(applied, "Should compress sufficient statistics");

        // Check that the graph was compressed
        assert!(graph_copy.node_count() < initial_count);

        // Verify that original observations were removed
        for obs_id in obs_nodes {
            assert!(!graph_copy.contains_node(obs_id));
        }
    }

    #[test]
    fn test_poisson_sufficient_statistics() {
        let mut builder = GraphBuilder::new();

        // Create parameter and 15 IID Poisson observations
        let rate = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Positive,
            },
            vec![],
        );

        let observations = vec![
            2.0, 3.0, 1.0, 4.0, 2.0, 3.0, 2.0, 1.0, 3.0, 2.0, 4.0, 1.0, 2.0, 3.0, 2.0,
        ];

        let mut obs_nodes = Vec::new();
        for &value in &observations {
            let obs = builder.add_expression(
                Expr::RandomVariable {
                    distribution: DistributionKind::Poisson,
                    parameters: vec![rate],
                    is_observed: true,
                    observed_value: Some(value),
                },
                vec![rate],
            );
            builder.mark_as_log_pdf_term(obs);
            obs_nodes.push(obs);
        }

        let graph = builder.build().unwrap();
        let initial_count = graph.node_count();

        // Apply optimization
        let pass = SufficientStatsPass;
        let mut graph_copy = graph;
        let applied = pass.apply(&mut graph_copy);

        assert!(applied, "Should compress sufficient statistics");

        // Check that the graph was compressed
        assert!(graph_copy.node_count() < initial_count);

        // Verify that original observations were removed
        for obs_id in obs_nodes {
            assert!(!graph_copy.contains_node(obs_id));
        }
    }
}
