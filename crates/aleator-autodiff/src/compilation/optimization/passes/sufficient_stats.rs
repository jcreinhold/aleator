//! Sufficient statistics optimization.
//!
//! This pass compresses multiple IID observations into sufficient statistics.

use super::OptimizationPass;
use crate::infrastructure::ir::{ComputationPattern, Distribution, Graph, Node, NodeId, OpType};
use fxhash::{FxHashMap, FxHashSet};

/// Optimization pass that replaces IID observations with sufficient statistics.
///
/// Mathematical correctness (Factorization Theorem):
/// For X₁,...,Xₙ ~ N(μ, σ²) IID:
/// p(x₁,...,xₙ|μ,σ) = (2πσ²)^(-n/2) exp(-Σ(xᵢ-μ)²/2σ²)
///                  = (2πσ²)^(-n/2) exp(-nS²/2σ² - n(X̄-μ)²/2σ²)
/// where X̄ = sample mean, S² = sample variance
///
/// The sufficient statistics are (n, X̄, S²) or equivalently (n, `ΣXᵢ`, `ΣXᵢ²`)
pub struct SufficientStatisticsPass;

impl OptimizationPass for SufficientStatisticsPass {
    fn name(&self) -> &'static str {
        "sufficient-statistics"
    }

    fn priority(&self) -> i32 {
        5 // Run after structural optimizations
    }

    fn apply(&self, graph: &Graph) -> Option<Graph> {
        // Find groups of IID observations
        let iid_groups = self.find_iid_groups(graph);

        // Only compress if we have substantial groups
        let worth_compressing: Vec<_> = iid_groups
            .into_iter()
            .filter(|(_, obs)| obs.len() >= 10) // Threshold for compression
            .collect();

        if worth_compressing.is_empty() {
            return None;
        }

        // Apply compression to all groups
        let mut new_graph = graph.clone();
        for (param_info, observations) in worth_compressing {
            self.compress_to_sufficient_stats(&mut new_graph, param_info, &observations);
        }

        Some(new_graph)
    }
}

/// Information about a distribution's parameters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DistributionParams {
    distribution_type: &'static str,
    param_nodes: Vec<NodeId>,
}

impl SufficientStatisticsPass {
    /// Find groups of IID observations from the same distribution.
    fn find_iid_groups(&self, graph: &Graph) -> Vec<(DistributionParams, Vec<(NodeId, f64)>)> {
        let mut groups: FxHashMap<DistributionParams, Vec<(NodeId, f64)>> = FxHashMap::default();

        // Look for observed random variables
        for (node_id, node) in graph.nodes() {
            if let Node::RandomVariable {
                distribution,
                is_observed: true,
                observed_value: Some(value),
                ..
            } = node
            {
                // Extract distribution parameters
                if let Some(params) = self.extract_distribution_params(distribution) {
                    groups.entry(params).or_default().push((node_id, *value));
                }
            }
        }

        groups.into_iter().collect()
    }

    /// Extract parameters from a distribution for grouping.
    fn extract_distribution_params(&self, dist: &Distribution) -> Option<DistributionParams> {
        match dist {
            Distribution::Normal { mean, std } => Some(DistributionParams {
                distribution_type: "normal",
                param_nodes: vec![*mean, *std],
            }),
            Distribution::Exponential { rate } => Some(DistributionParams {
                distribution_type: "exponential",
                param_nodes: vec![*rate],
            }),
            Distribution::Poisson { rate } => Some(DistributionParams {
                distribution_type: "poisson",
                param_nodes: vec![*rate],
            }),
            Distribution::Gamma { shape, rate } => Some(DistributionParams {
                distribution_type: "gamma",
                param_nodes: vec![*shape, *rate],
            }),
            Distribution::Beta { alpha, beta } => Some(DistributionParams {
                distribution_type: "beta",
                param_nodes: vec![*alpha, *beta],
            }),
            _ => None, // Other distributions not yet supported
        }
    }

    /// Compress observations to sufficient statistics.
    fn compress_to_sufficient_stats(
        &self,
        graph: &mut Graph,
        params: DistributionParams,
        observations: &[(NodeId, f64)],
    ) {
        match params.distribution_type {
            "normal" => self.compress_normal_observations(graph, &params.param_nodes, observations),
            "exponential" => self.compress_exponential_observations(graph, &params.param_nodes, observations),
            "poisson" => self.compress_poisson_observations(graph, &params.param_nodes, observations),
            "gamma" => self.compress_gamma_observations(graph, &params.param_nodes, observations),
            "beta" => self.compress_beta_observations(graph, &params.param_nodes, observations),
            _ => {}
        }
    }

    /// Compress Normal observations using sample mean.
    fn compress_normal_observations(&self, graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
        if params.len() != 2 {
            return;
        }

        let mean_param = params[0];
        let std_param = params[1];

        // Compute sufficient statistics
        let n = observations.len() as f64;
        let sum: f64 = observations.iter().map(|(_, v)| v).sum();
        let sample_mean = sum / n;

        // Create new std for sample mean: σ/√n
        let sqrt_n_id = graph.next_node_id();
        graph.add_node(sqrt_n_id, Node::Constant(n.sqrt()));

        let new_std = graph.next_node_id();
        graph.add_node(
            new_std,
            Node::Operation {
                op: OpType::Div,
                inputs: vec![std_param, sqrt_n_id],
            },
        );

        // Create single observation of sample mean
        let summary_id = graph.next_node_id();
        graph.add_node(
            summary_id,
            Node::RandomVariable {
                distribution: Distribution::Normal {
                    mean: mean_param,
                    std: new_std,
                },
                is_observed: true,
                observed_value: Some(sample_mean),
            },
        );

        // Remove original observations and update pattern
        self.replace_observations_with_summary(graph, observations, summary_id);
    }

    /// Compress Exponential observations using sum.
    fn compress_exponential_observations(&self, graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
        if params.len() != 1 {
            return;
        }

        let rate_param = params[0];

        // For exponential, the sum follows Gamma(n, rate)
        let n = observations.len() as f64;
        let sum: f64 = observations.iter().map(|(_, v)| v).sum();

        let n_id = graph.next_node_id();
        graph.add_node(n_id, Node::Constant(n));

        // Create Gamma observation
        let summary_id = graph.next_node_id();
        graph.add_node(
            summary_id,
            Node::RandomVariable {
                distribution: Distribution::Gamma {
                    shape: n_id,
                    rate: rate_param,
                },
                is_observed: true,
                observed_value: Some(sum),
            },
        );

        self.replace_observations_with_summary(graph, observations, summary_id);
    }

    /// Compress Poisson observations using sum.
    fn compress_poisson_observations(&self, graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
        if params.len() != 1 {
            return;
        }

        let rate_param = params[0];

        // Sum of Poisson(λ) is Poisson(nλ)
        let n = observations.len() as f64;
        let sum: f64 = observations.iter().map(|(_, v)| v).sum();

        let n_id = graph.next_node_id();
        graph.add_node(n_id, Node::Constant(n));

        let n_rate = graph.next_node_id();
        graph.add_node(
            n_rate,
            Node::Operation {
                op: OpType::Mul,
                inputs: vec![n_id, rate_param],
            },
        );

        // Create summary Poisson observation
        let summary_id = graph.next_node_id();
        graph.add_node(
            summary_id,
            Node::RandomVariable {
                distribution: Distribution::Poisson { rate: n_rate },
                is_observed: true,
                observed_value: Some(sum),
            },
        );

        self.replace_observations_with_summary(graph, observations, summary_id);
    }

    /// Compress Gamma observations using product (for shape parameter inference).
    fn compress_gamma_observations(&self, graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
        if params.len() != 2 {}

        // For Gamma, sufficient statistics are (n, Σxᵢ, Σlog(xᵢ))
        // This is complex to represent in our current framework
        // For now, we'll skip Gamma compression
        // TODO: Implement when we have better support for log operations
    }

    /// Compress Beta observations using products.
    fn compress_beta_observations(&self, graph: &mut Graph, params: &[NodeId], observations: &[(NodeId, f64)]) {
        if params.len() != 2 {}

        // For Beta, sufficient statistics are (n, Σlog(xᵢ), Σlog(1-xᵢ))
        // This is complex to represent in our current framework
        // For now, we'll skip Beta compression
        // TODO: Implement when we have better support for log operations
    }

    /// Replace original observations with the summary statistic.
    fn replace_observations_with_summary(&self, graph: &mut Graph, observations: &[(NodeId, f64)], summary_id: NodeId) {
        // Collect observation IDs
        let obs_ids: FxHashSet<_> = observations.iter().map(|(id, _)| *id).collect();

        // Remove original observations
        for &obs_id in &obs_ids {
            graph.remove_node(obs_id);
        }

        // Update log_pdf_terms in the computation pattern
        if let ComputationPattern::LogProbAccumulation { ref mut log_pdf_terms } = graph.pattern {
            // Remove old observations
            log_pdf_terms.retain(|id| !obs_ids.contains(id));
            // Add summary
            if !log_pdf_terms.contains(&summary_id) {
                log_pdf_terms.push(summary_id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, GraphBuilder};

    #[test]
    fn test_normal_sufficient_statistics() {
        let mut builder = GraphBuilder::new();

        // Create parameter and 20 IID Normal observations
        let mu = builder.add_parameter(0, Constraint::Unconstrained);
        let sigma = builder.add_constant(1.0);

        let observations = vec![
            1.2, 0.8, 1.5, 0.9, 1.1, 1.3, 0.7, 1.4, 1.0, 1.2, 0.9, 1.1, 1.3, 0.8, 1.2, 1.0, 1.4, 0.9, 1.1, 1.2,
        ];

        let mut obs_nodes = Vec::new();
        for &value in &observations {
            let obs = builder.add_random_variable(Distribution::Normal { mean: mu, std: sigma }, true, Some(value));
            builder.mark_as_log_pdf_term(obs);
            obs_nodes.push(obs);
        }

        let graph = builder.build().unwrap();
        let initial_count = graph.node_count();

        // Apply optimization
        let pass = SufficientStatisticsPass;
        let optimized = pass.apply(&graph).expect("Should compress observations");

        // Should have fewer nodes after compression
        assert!(optimized.node_count() < initial_count);

        // Original observations should be removed
        for obs_id in obs_nodes {
            assert!(!optimized.contains_node(obs_id));
        }

        // Should have a new summary statistic
        let has_summary = optimized.nodes().any(|(_, node)| {
            matches!(
                node,
                Node::RandomVariable {
                    distribution: Distribution::Normal { .. },
                    is_observed: true,
                    ..
                }
            )
        });
        assert!(has_summary, "Should have summary statistic");
    }

    #[test]
    fn test_exponential_sufficient_statistics() {
        let mut builder = GraphBuilder::new();

        // Create rate parameter and 15 IID Exponential observations
        let rate = builder.add_parameter(0, Constraint::Positive);

        let observations = vec![
            0.5, 1.2, 0.8, 2.1, 0.3, 1.5, 0.7, 1.9, 0.4, 1.1, 0.9, 1.3, 0.6, 1.8, 1.0,
        ];

        let mut obs_nodes = Vec::new();
        for &value in &observations {
            let obs = builder.add_random_variable(Distribution::Exponential { rate }, true, Some(value));
            builder.mark_as_log_pdf_term(obs);
            obs_nodes.push(obs);
        }

        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = SufficientStatisticsPass;
        let optimized = pass.apply(&graph).expect("Should compress observations");

        // Should have created a Gamma summary
        let has_gamma_summary = optimized.nodes().any(|(_, node)| {
            matches!(
                node,
                Node::RandomVariable {
                    distribution: Distribution::Gamma { .. },
                    is_observed: true,
                    ..
                }
            )
        });
        assert!(has_gamma_summary, "Should have Gamma summary for exponential sum");
    }

    #[test]
    fn test_threshold_for_compression() {
        let mut builder = GraphBuilder::new();

        // Create only 5 observations (below threshold of 10)
        let mu = builder.add_parameter(0, Constraint::Unconstrained);
        let sigma = builder.add_constant(1.0);

        for i in 0..5 {
            let obs =
                builder.add_random_variable(Distribution::Normal { mean: mu, std: sigma }, true, Some(f64::from(i)));
            builder.mark_as_log_pdf_term(obs);
        }

        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = SufficientStatisticsPass;
        let result = pass.apply(&graph);

        // Should not compress (below threshold)
        assert!(result.is_none());
    }
}
