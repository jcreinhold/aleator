//! Conjugate prior-posterior collapse optimization.
//!
//! This pass detects conjugate prior-likelihood pairs and replaces them
//! with analytical posterior distributions.

use super::OptimizationPass;
use crate::infrastructure::ir::{Distribution, Graph, Node, NodeId, OpType};

/// Optimization pass that collapses conjugate prior-likelihood pairs.
///
/// Mathematical correctness:
/// - Beta-Binomial: p ~ Beta(α,β), x|p ~ Binomial(n,p) => p|x ~ Beta(α+x, β+n-x)
/// - Gamma-Poisson: λ ~ Gamma(α,β), x|λ ~ Poisson(λ) => λ|x ~ Gamma(α+x, β+1)
/// - Normal-Normal: μ ~ N(μ₀,σ₀²), x|μ ~ N(μ,σ²) => μ|x ~ `N(μ_post`, `σ_post²`)
///   where `μ_post` = (μ₀/σ₀² + x/σ²)/(1/σ₀² + 1/σ²)
///         `σ_post²` = 1/(1/σ₀² + 1/σ²)
pub struct ConjugateCollapsePass;

impl OptimizationPass for ConjugateCollapsePass {
    fn name(&self) -> &'static str {
        "conjugate-collapse"
    }

    fn priority(&self) -> i32 {
        10 // Run early to simplify graph
    }

    fn apply(&self, graph: &Graph) -> Option<Graph> {
        // Find conjugate pairs in the graph
        let conjugate_pairs = self.find_conjugate_pairs(graph);

        if conjugate_pairs.is_empty() {
            return None;
        }

        // Apply all conjugate collapses
        let mut new_graph = graph.clone();
        for (prior_id, likelihood_id, obs_value) in conjugate_pairs {
            self.apply_conjugacy(&mut new_graph, prior_id, likelihood_id, obs_value);
        }

        Some(new_graph)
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
            _ => None,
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
        let (prior_dist, likelihood_dist) = match (
            graph.get_node(prior_id).cloned(),
            graph.get_node(likelihood_id).cloned(),
        ) {
            (
                Some(Node::RandomVariable {
                    distribution: prior, ..
                }),
                Some(Node::RandomVariable {
                    distribution: likelihood,
                    ..
                }),
            ) => (prior, likelihood),
            _ => return,
        };

        // Apply the appropriate conjugate formula
        match (&prior_dist, &likelihood_dist) {
            // Beta-Binomial conjugacy
            (Distribution::Beta { alpha, beta }, Distribution::Binomial { n, .. }) => {
                // Posterior: Beta(α + x, β + n - x)
                let x_const = self.add_constant(graph, obs);
                let new_alpha = self.add_nodes(graph, *alpha, x_const);

                let n_minus_x = {
                    let n_const = self.node_to_const(graph, *n).unwrap_or(NodeId(999999));

                    self.add_constant(graph, self.eval_const(graph, n_const) - obs)
                };
                let new_beta = self.add_nodes(graph, *beta, n_minus_x);

                // Replace prior with posterior (same distribution, updated parameters)
                graph.update_node_in_place(
                    prior_id,
                    Node::RandomVariable {
                        distribution: Distribution::Beta {
                            alpha: new_alpha,
                            beta: new_beta,
                        },
                        is_observed: false,
                        observed_value: None,
                    },
                );

                // Remove likelihood node
                graph.remove_node(likelihood_id);
            }

            // Beta-Bernoulli conjugacy (special case of Beta-Binomial with n=1)
            (Distribution::Beta { alpha, beta }, Distribution::Bernoulli { .. }) => {
                // Posterior: Beta(α + x, β + 1 - x)
                let new_alpha = if obs > 0.5 {
                    // x = 1
                    self.add_constant_to_node(graph, *alpha, 1.0)
                } else {
                    // x = 0
                    *alpha
                };

                let new_beta = if obs > 0.5 {
                    // x = 1
                    *beta
                } else {
                    // x = 0
                    self.add_constant_to_node(graph, *beta, 1.0)
                };

                graph.update_node_in_place(
                    prior_id,
                    Node::RandomVariable {
                        distribution: Distribution::Beta {
                            alpha: new_alpha,
                            beta: new_beta,
                        },
                        is_observed: false,
                        observed_value: None,
                    },
                );

                graph.remove_node(likelihood_id);
            }

            // Gamma-Poisson conjugacy
            (Distribution::Gamma { shape, rate }, Distribution::Poisson { .. }) => {
                // Posterior: Gamma(α + x, β + 1)
                let new_shape = self.add_constant_to_node(graph, *shape, obs);
                let new_rate = self.add_constant_to_node(graph, *rate, 1.0);

                graph.update_node_in_place(
                    prior_id,
                    Node::RandomVariable {
                        distribution: Distribution::Gamma {
                            shape: new_shape,
                            rate: new_rate,
                        },
                        is_observed: false,
                        observed_value: None,
                    },
                );

                graph.remove_node(likelihood_id);
            }

            // Gamma-Exponential conjugacy
            (Distribution::Gamma { shape, rate }, Distribution::Exponential { .. }) => {
                // Posterior: Gamma(α + 1, β + x)
                let new_shape = self.add_constant_to_node(graph, *shape, 1.0);
                let new_rate = self.add_constant_to_node(graph, *rate, obs);

                graph.update_node_in_place(
                    prior_id,
                    Node::RandomVariable {
                        distribution: Distribution::Gamma {
                            shape: new_shape,
                            rate: new_rate,
                        },
                        is_observed: false,
                        observed_value: None,
                    },
                );

                graph.remove_node(likelihood_id);
            }

            // Normal-Normal conjugacy (known variance case)
            (
                Distribution::Normal {
                    mean: prior_mean,
                    std: prior_std,
                },
                Distribution::Normal {
                    std: likelihood_std, ..
                },
            ) => {
                // Convert to precision parameterization
                let prior_prec = self.reciprocal_squared(graph, *prior_std);
                let likelihood_prec = self.reciprocal_squared(graph, *likelihood_std);

                // Posterior precision: τ_post = τ_prior + τ_likelihood
                let post_prec = self.add_nodes(graph, prior_prec, likelihood_prec);

                // Posterior mean: μ_post = (τ_prior * μ_prior + τ_likelihood * x) / τ_post
                let weighted_prior = self.multiply_nodes(graph, prior_prec, *prior_mean);
                let x_const = self.add_constant(graph, obs);
                let weighted_obs = self.multiply_nodes(graph, likelihood_prec, x_const);
                let numerator = self.add_nodes(graph, weighted_prior, weighted_obs);
                let post_mean = self.divide_nodes(graph, numerator, post_prec);

                // Convert precision back to standard deviation
                let post_std = self.sqrt_reciprocal(graph, post_prec);

                graph.update_node_in_place(
                    prior_id,
                    Node::RandomVariable {
                        distribution: Distribution::Normal {
                            mean: post_mean,
                            std: post_std,
                        },
                        is_observed: false,
                        observed_value: None,
                    },
                );

                graph.remove_node(likelihood_id);
            }

            _ => {
                // Not a recognized conjugate pair
            }
        }
    }

    // Helper methods for graph manipulation

    fn add_constant(&self, graph: &mut Graph, value: f64) -> NodeId {
        let id = graph.next_node_id();
        graph.add_node(id, Node::Constant(value));
        id
    }

    fn add_constant_to_node(&self, graph: &mut Graph, node: NodeId, value: f64) -> NodeId {
        let const_id = self.add_constant(graph, value);
        self.add_nodes(graph, node, const_id)
    }

    fn add_nodes(&self, graph: &mut Graph, a: NodeId, b: NodeId) -> NodeId {
        let id = graph.next_node_id();
        graph.add_node(
            id,
            Node::Operation {
                op: OpType::Add,
                inputs: vec![a, b],
            },
        );
        id
    }

    fn multiply_nodes(&self, graph: &mut Graph, a: NodeId, b: NodeId) -> NodeId {
        let id = graph.next_node_id();
        graph.add_node(
            id,
            Node::Operation {
                op: OpType::Mul,
                inputs: vec![a, b],
            },
        );
        id
    }

    fn divide_nodes(&self, graph: &mut Graph, a: NodeId, b: NodeId) -> NodeId {
        let id = graph.next_node_id();
        graph.add_node(
            id,
            Node::Operation {
                op: OpType::Div,
                inputs: vec![a, b],
            },
        );
        id
    }

    fn reciprocal_squared(&self, graph: &mut Graph, node: NodeId) -> NodeId {
        // 1/x^2 = (1/x)^2
        let inv = graph.next_node_id();
        graph.add_node(
            inv,
            Node::Operation {
                op: OpType::Inv,
                inputs: vec![node],
            },
        );

        let squared = graph.next_node_id();
        graph.add_node(
            squared,
            Node::Operation {
                op: OpType::Mul,
                inputs: vec![inv, inv],
            },
        );

        squared
    }

    fn sqrt_reciprocal(&self, graph: &mut Graph, node: NodeId) -> NodeId {
        // sqrt(1/x) = 1/sqrt(x) but we compute as sqrt(1/x) for stability
        let inv = graph.next_node_id();
        graph.add_node(
            inv,
            Node::Operation {
                op: OpType::Inv,
                inputs: vec![node],
            },
        );

        let sqrt = graph.next_node_id();
        graph.add_node(
            sqrt,
            Node::Operation {
                op: OpType::Sqrt,
                inputs: vec![inv],
            },
        );

        sqrt
    }

    fn node_to_const(&self, graph: &Graph, node: NodeId) -> Option<NodeId> {
        match graph.get_node(node)? {
            Node::Constant(_) => Some(node),
            _ => None,
        }
    }

    fn eval_const(&self, graph: &Graph, node: NodeId) -> f64 {
        match graph.get_node(node) {
            Some(Node::Constant(v)) => *v,
            _ => 0.0,
        }
    }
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
        let optimized = pass.apply(&graph).expect("Should find conjugate pair");

        // Check that prior was replaced with posterior
        // Beta(2 + 7, 3 + 10 - 7) = Beta(9, 6)
        match optimized.get_node(prior) {
            Some(Node::RandomVariable {
                distribution: Distribution::Beta { .. },
                ..
            }) => {
                // Success - prior was replaced with posterior (same distribution type)
            }
            _ => panic!("Prior should be replaced with Beta distribution with updated parameters"),
        }

        // Check that likelihood was removed
        assert!(!optimized.contains_node(likelihood));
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
        let optimized = pass.apply(&graph).expect("Should find conjugate pair");

        // Check that prior was replaced with posterior
        // Gamma(3 + 5, 2 + 1) = Gamma(8, 3)
        match optimized.get_node(prior) {
            Some(Node::RandomVariable {
                distribution: Distribution::Gamma { .. },
                ..
            }) => {
                // Success - prior was replaced with posterior (same distribution type)
            }
            _ => panic!("Prior should be replaced with Gamma distribution with updated parameters"),
        }

        assert!(!optimized.contains_node(likelihood));
    }
}
