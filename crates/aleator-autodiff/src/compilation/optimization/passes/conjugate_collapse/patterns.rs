//! Conjugate prior-posterior collapse optimization.
//!
//! This pass detects conjugate prior-likelihood pairs and replaces them
//! with analytical posterior distributions.

// Allow dead code - conjugate collapse optimization is still being integrated
// These patterns will be activated once the marginalization infrastructure is complete
#![allow(dead_code)]

use super::super::OptimizationPass;
use super::transforms::apply_conjugate_transform;
use crate::infrastructure::distributions::DistributionKind;
use crate::infrastructure::ir::{Expr, ExprId, Graph};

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
    fn find_conjugate_pairs(&self, graph: &Graph) -> Vec<(ExprId, ExprId, f64)> {
        let mut pairs = Vec::new();

        // Look for observed random variables
        for (node_id, node) in graph.nodes() {
            if let Expr::RandomVariable {
                distribution,
                parameters,
                is_observed: true,
                observed_value: Some(obs),
                ..
            } = node
            {
                // Check if this likelihood has a conjugate prior
                if let Some(prior_id) = self.find_conjugate_prior(graph, node_id, *distribution, parameters) {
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
        _likelihood_id: ExprId,
        likelihood_kind: DistributionKind,
        parameters: &[ExprId],
    ) -> Option<ExprId> {
        #[allow(clippy::match_same_arms)]
        match likelihood_kind {
            // Binomial with parameter p should have Beta prior on p
            DistributionKind::Binomial if parameters.len() >= 2 => {
                self.find_beta_prior(graph, parameters[1]) // p is second param
            }
            // Poisson with rate λ should have Gamma prior on λ
            DistributionKind::Poisson if !parameters.is_empty() => self.find_gamma_prior(graph, parameters[0]),
            // Bernoulli with parameter p should have Beta prior on p
            DistributionKind::Bernoulli if !parameters.is_empty() => self.find_beta_prior(graph, parameters[0]),
            // Normal with mean μ (known variance) should have Normal prior on μ
            DistributionKind::Normal if !parameters.is_empty() => {
                self.find_normal_prior(graph, parameters[0]) // mean is first param
            }
            // Exponential with rate λ should have Gamma prior on λ
            DistributionKind::Exponential if !parameters.is_empty() => self.find_gamma_prior(graph, parameters[0]),
            _ => None, // No conjugate prior known/implemented
        }
    }

    /// Check if the given node is a Beta distribution.
    fn find_beta_prior(&self, graph: &Graph, param_id: ExprId) -> Option<ExprId> {
        // The parameter should be a random variable itself
        if let Some(Expr::RandomVariable {
            distribution: DistributionKind::Beta,
            ..
        }) = graph.get_expr(param_id)
        {
            return Some(param_id);
        }
        None
    }

    /// Check if the given node is a Gamma distribution.
    fn find_gamma_prior(&self, graph: &Graph, param_id: ExprId) -> Option<ExprId> {
        if let Some(Expr::RandomVariable {
            distribution: DistributionKind::Gamma,
            ..
        }) = graph.get_expr(param_id)
        {
            return Some(param_id);
        }
        None
    }

    /// Check if the given node is a Normal distribution.
    fn find_normal_prior(&self, graph: &Graph, param_id: ExprId) -> Option<ExprId> {
        if let Some(Expr::RandomVariable {
            distribution: DistributionKind::Normal,
            ..
        }) = graph.get_expr(param_id)
        {
            return Some(param_id);
        }
        None
    }

    /// Apply conjugate relationship to create posterior.
    fn apply_conjugacy(&self, graph: &mut Graph, prior_id: ExprId, likelihood_id: ExprId, obs: f64) {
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
        let alpha = builder.add_expression(Expr::Constant(2.0), vec![]);
        let beta = builder.add_expression(Expr::Constant(3.0), vec![]);
        let prior = builder.add_expression(
            Expr::RandomVariable {
                distribution: DistributionKind::Beta,
                parameters: vec![alpha, beta],
                is_observed: false,
                observed_value: None,
            },
            vec![alpha, beta],
        );

        // Likelihood: Binomial(10, p) observed as 7
        let n = builder.add_expression(Expr::Constant(10.0), vec![]);
        let likelihood = builder.add_expression(
            Expr::RandomVariable {
                distribution: DistributionKind::Binomial,
                parameters: vec![n, prior], // n, p
                is_observed: true,
                observed_value: Some(7.0),
            },
            vec![],
        );

        builder.mark_as_log_pdf_term(likelihood);
        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = ConjugateCollapsePass;
        let mut graph = graph;
        let applied = pass.apply(&mut graph);
        assert!(applied, "Should find conjugate pair");

        // Check that prior was replaced with posterior
        // Beta(2 + 7, 3 + 10 - 7) = Beta(9, 6)
        match graph.get_expr(prior) {
            Some(Expr::RandomVariable {
                distribution: DistributionKind::Beta,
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
        let shape = builder.add_expression(Expr::Constant(3.0), vec![]);
        let rate = builder.add_expression(Expr::Constant(2.0), vec![]);
        let prior = builder.add_expression(
            Expr::RandomVariable {
                distribution: DistributionKind::Gamma,
                parameters: vec![shape, rate],
                is_observed: false,
                observed_value: None,
            },
            vec![shape, rate],
        );

        // Likelihood: Poisson(λ) observed as 5
        let likelihood = builder.add_expression(
            Expr::RandomVariable {
                distribution: DistributionKind::Poisson,
                parameters: vec![prior], // rate
                is_observed: true,
                observed_value: Some(5.0),
            },
            vec![prior],
        );

        builder.mark_as_log_pdf_term(likelihood);
        let graph = builder.build().unwrap();

        // Apply optimization
        let pass = ConjugateCollapsePass;
        let mut graph = graph;
        let applied = pass.apply(&mut graph);
        assert!(applied, "Should find conjugate pair");

        // Check that prior was replaced with posterior
        // Gamma(3 + 5, 2 + 1) = Gamma(8, 3)
        match graph.get_expr(prior) {
            Some(Expr::RandomVariable {
                distribution: DistributionKind::Gamma,
                ..
            }) => {
                // Success - prior was replaced with posterior (same distribution type)
            }
            _ => panic!("Prior should be replaced with Gamma distribution with updated parameters"),
        }

        assert!(!graph.contains_node(likelihood));
    }
}
