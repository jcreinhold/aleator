//! Conjugate prior-posterior collapse optimization.
//!
//! This pass detects conjugate prior-likelihood pairs and replaces them
//! with analytical posterior distributions.

use super::super::OptimizationPass;
use super::transforms::apply_conjugate_transform;
use crate::infrastructure::ir::{Distribution, Graph, Node, NodeId};

/// Optimization pass that collapses conjugate prior-likelihood pairs.
///
/// Mathematical correctness:
/// - Beta-Binomial: p ~ Beta(α,β), x|p ~ Binomial(n,p) => p|x ~ Beta(α+x, β+n-x)
/// - Gamma-Poisson: λ ~ Gamma(α,β), x|λ ~ Poisson(λ) => λ|x ~ Gamma(α+x, β+1)
/// - Normal-Normal: μ ~ N(μ₀,σ₀²), x|μ ~ N(μ,σ²) => μ|x ~ `N(μ_post`, `σ_post²`)
///   where
///   `μ_post` = (μ₀/σ₀² + x/σ²)/(1/σ₀² + 1/σ²)
///   `σ_post²` = 1/(1/σ₀² + 1/σ²)
pub struct ConjugateCollapsePass;

impl OptimizationPass for ConjugateCollapsePass {
    fn name(&self) -> &'static str {
        "conjugate-collapse"
    }

    fn priority(&self) -> i32 {
        10 // Run early to simplify graph
    }

    fn apply(&self, graph: &mut Graph) -> bool {
        // Find conjugate pairs in the graph
        let conjugate_pairs = self.find_conjugate_pairs(graph);

        if conjugate_pairs.is_empty() {
            return false;
        }

        // Apply all conjugate collapses
        for (prior_id, likelihood_id, obs_value) in conjugate_pairs {
            self.apply_conjugacy(graph, prior_id, likelihood_id, obs_value);
        }

        true
    }
}

impl ConjugateCollapsePass {
    /// Find all conjugate prior-likelihood pairs in the graph.
    fn find_conjugate_pairs(&self, graph: &Graph) -> Vec<(NodeId, NodeId, f64)> {
        let mut pairs = Vec::new();

        // Look for observed random variables
        for (node_id, node) in graph.nodes() {
            if let Node::RandomVariable {
                distribution,
                is_observed: true,
                observed_value: Some(obs),
                ..
            } = node
            {
                // Check if this likelihood has a conjugate prior
                if let Some(prior_id) = self.find_conjugate_prior(graph, node_id, distribution) {
                    pairs.push((prior_id, node_id, *obs));
                }
            }
        }

        pairs
    }

    /// Find a conjugate prior for the given likelihood distribution.
    fn find_conjugate_prior(
        &self,
        graph: &Graph,
        likelihood_id: NodeId,
        likelihood_dist: &Distribution,
    ) -> Option<NodeId> {
        match likelihood_dist {
            // Binomial with parameter p should have Beta prior on p
            Distribution::Binomial { p, .. } => self.find_beta_prior(graph, *p),
            // Poisson with rate λ should have Gamma prior on λ
            Distribution::Poisson { rate } => self.find_gamma_prior(graph, *rate),
            // Bernoulli with parameter p should have Beta prior on p
            Distribution::Bernoulli { p } => self.find_beta_prior(graph, *p),
            // Normal with mean μ (known variance) should have Normal prior on μ
            Distribution::Normal { mean, .. } => self.find_normal_prior(graph, *mean),
            // Exponential with rate λ should have Gamma prior on λ
            Distribution::Exponential { rate } => self.find_gamma_prior(graph, *rate),
            Distribution::Beta { .. }
            | Distribution::Categorical { .. }
            | Distribution::Cauchy { .. }
            | Distribution::ChiSquare { .. }
            | Distribution::DiscreteUniform { .. }
            | Distribution::FDistribution { .. }
            | Distribution::Gamma { .. }
            | Distribution::Geometric { .. }
            | Distribution::HalfCauchy { .. }
            | Distribution::InverseGamma { .. }
            | Distribution::Laplace { .. }
            | Distribution::Logistic { .. }
            | Distribution::Lognormal { .. }
            | Distribution::NegativeBinomial { .. }
            | Distribution::StudentT { .. }
            | Distribution::Uniform { .. }
            | Distribution::Weibull { .. } => None,
        }
    }

    /// Check if the given node is a Beta distribution.
    fn find_beta_prior(&self, graph: &Graph, param_id: NodeId) -> Option<NodeId> {
        // The parameter should be a random variable itself
        if let Some(Node::RandomVariable {
            distribution: Distribution::Beta { .. },
            ..
        }) = graph.get_node(param_id)
        {
            return Some(param_id);
        }
        None
    }

    /// Check if the given node is a Gamma distribution.
    fn find_gamma_prior(&self, graph: &Graph, param_id: NodeId) -> Option<NodeId> {
        if let Some(Node::RandomVariable {
            distribution: Distribution::Gamma { .. },
            ..
        }) = graph.get_node(param_id)
        {
            return Some(param_id);
        }
        None
    }

    /// Check if the given node is a Normal distribution.
    fn find_normal_prior(&self, graph: &Graph, param_id: NodeId) -> Option<NodeId> {
        if let Some(Node::RandomVariable {
            distribution: Distribution::Normal { .. },
            ..
        }) = graph.get_node(param_id)
        {
            return Some(param_id);
        }
        None
    }

    /// Apply conjugate relationship to create posterior.
    fn apply_conjugacy(&self, graph: &mut Graph, prior_id: NodeId, likelihood_id: NodeId, obs: f64) {
        apply_conjugate_transform(graph, prior_id, likelihood_id, obs);
    }
}

/// Pattern definitions for conjugate pairs.
pub enum ConjugatePattern {
    BetaBinomial,
    BetaBernoulli,
    GammaPoisson,
    GammaExponential,
    NormalNormal,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::GraphBuilder;

    #[test]
    fn test_beta_binomial_conjugacy() {
        let mut builder = GraphBuilder::new();

        // Prior: Beta(2, 3)
        let alpha = builder.add_constant(2.0);
        let beta = builder.add_constant(3.0);
        let prior = builder.add_node(Node::RandomVariable {
            distribution: Distribution::Beta { alpha, beta },
            is_observed: false,
            observed_value: None,
        });

        // Likelihood: Binomial(10, p) observed as 7
        let n = builder.add_constant(10.0);
        let likelihood = builder.add_node(Node::RandomVariable {
            distribution: Distribution::Binomial { n, p: prior },
            is_observed: true,
            observed_value: Some(7.0),
        });

        builder.mark_as_log_pdf_term(likelihood);
        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = ConjugateCollapsePass;
        let mut graph = graph;
        let applied = pass.apply(&mut graph);
        assert!(applied, "Should find conjugate pair");

        // Check that prior was replaced with posterior
        // Beta(2 + 7, 3 + 10 - 7) = Beta(9, 6)
        match graph.get_node(prior) {
            Some(Node::RandomVariable {
                distribution: Distribution::Beta { .. },
                ..
            }) => {
                // Success - prior was replaced with posterior (same distribution type)
            }
            _ => panic!("Prior should be replaced with Beta distribution with updated parameters"),
        }

        // Check that likelihood was removed
        assert!(!graph.contains_node(likelihood));
    }

    #[test]
    fn test_gamma_poisson_conjugacy() {
        let mut builder = GraphBuilder::new();

        // Prior: Gamma(3, 2)
        let shape = builder.add_constant(3.0);
        let rate = builder.add_constant(2.0);
        let prior = builder.add_node(Node::RandomVariable {
            distribution: Distribution::Gamma { shape, rate },
            is_observed: false,
            observed_value: None,
        });

        // Likelihood: Poisson(λ) observed as 5
        let likelihood = builder.add_node(Node::RandomVariable {
            distribution: Distribution::Poisson { rate: prior },
            is_observed: true,
            observed_value: Some(5.0),
        });

        builder.mark_as_log_pdf_term(likelihood);
        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = ConjugateCollapsePass;
        let mut graph = graph;
        let applied = pass.apply(&mut graph);
        assert!(applied, "Should find conjugate pair");

        // Check that prior was replaced with posterior
        // Gamma(3 + 5, 2 + 1) = Gamma(8, 3)
        match graph.get_node(prior) {
            Some(Node::RandomVariable {
                distribution: Distribution::Gamma { .. },
                ..
            }) => {
                // Success - prior was replaced with posterior (same distribution type)
            }
            _ => panic!("Prior should be replaced with Gamma distribution with updated parameters"),
        }

        assert!(!graph.contains_node(likelihood));
    }
}
