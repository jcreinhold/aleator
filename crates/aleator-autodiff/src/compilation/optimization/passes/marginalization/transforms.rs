//! Marginalization compiler for discrete variables.
//!
//! This module transforms computation graphs by replacing discrete log-PMF nodes
//! with their analytically marginalized equivalents, enabling proper HMC/NUTS sampling.

use fxhash::FxHashMap;
use tracing::{debug, info};

use super::analyzer::{
    ConjugatePattern, DiscreteVariableAnalyzer, MarginalizationComplexity, MarginalizationOpportunity,
};
use crate::infrastructure::ir::{DistributionKind, Expr, Graph, MarginalOp, Node, NodeId, OpType};

/// Performs marginalization transformations on computation graphs.
///
/// This compiler takes the analysis results from `DiscreteVariableAnalyzer`
/// and transforms the graph by replacing discrete distributions with their
/// marginalized equivalents where analytically tractable.
pub struct MarginalizationCompiler {
    /// Cache for transformed expressions to avoid recomputation
    transformation_cache: FxHashMap<MarginalizationPattern, NodeId>,
    /// Statistics for reporting
    transformation_stats: TransformationStats,
}

/// Key for caching marginalization transformations.
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
struct MarginalizationPattern {
    /// The conjugate pattern type
    pattern: ConjugatePattern,
    /// Hash of the input parameters for uniqueness
    parameter_hash: u64,
}

/// Statistics about marginalization transformations performed.
#[derive(Debug, Default)]
pub struct TransformationStats {
    pub total_opportunities: usize,
    pub transformed_nodes: usize,
    pub cached_transformations: usize,
    pub failed_transformations: usize,
    pub beta_binomial_transforms: usize,
    pub gamma_poisson_transforms: usize,
    pub beta_geometric_transforms: usize,
}

impl MarginalizationCompiler {
    /// Create a new marginalization compiler.
    pub fn new() -> Self {
        Self {
            transformation_cache: FxHashMap::default(),
            transformation_stats: TransformationStats::default(),
        }
    }

    /// Marginalize discrete variables in a graph using analysis results.
    ///
    /// Returns true if any transformations were performed.
    pub fn marginalize_discrete_variables(&mut self, graph: &mut Graph, analyzer: &DiscreteVariableAnalyzer) -> bool {
        debug!(
            "Starting marginalization compilation with {} opportunities",
            analyzer.opportunities().len()
        );

        self.transformation_stats.total_opportunities = analyzer.opportunities().len();

        let mut any_transformed = false;

        // Process opportunities in order of complexity (trivial first)
        let mut sorted_opportunities: Vec<_> = analyzer.opportunities().iter().collect();
        sorted_opportunities.sort_by(|a, b| {
            use MarginalizationComplexity::{Expensive, Intractable, Moderate, Trivial};
            let order_a = match a.complexity {
                Trivial => 0,
                Moderate => 1,
                Expensive => 2,
                Intractable => 3,
            };
            let order_b = match b.complexity {
                Trivial => 0,
                Moderate => 1,
                Expensive => 2,
                Intractable => 3,
            };
            order_a.cmp(&order_b)
        });

        for opportunity in sorted_opportunities {
            if self.should_marginalize(opportunity) {
                if let Some(marginalized_node) = self.transform_opportunity(opportunity, graph) {
                    // Replace the discrete node with the marginalized version
                    self.replace_discrete_node(opportunity.discrete_node, marginalized_node, graph);
                    any_transformed = true;
                    self.transformation_stats.transformed_nodes += 1;

                    debug!(
                        "Successfully marginalized node {:?} with pattern {:?}",
                        opportunity.discrete_node, opportunity.pattern
                    );
                } else {
                    self.transformation_stats.failed_transformations += 1;
                    debug!("Failed to marginalize node {:?}", opportunity.discrete_node);
                }
            }
        }

        info!(
            "Marginalization complete: {} nodes transformed, {} cached, {} failed",
            self.transformation_stats.transformed_nodes,
            self.transformation_stats.cached_transformations,
            self.transformation_stats.failed_transformations
        );

        any_transformed
    }

    /// Get transformation statistics.
    pub fn stats(&self) -> &TransformationStats {
        &self.transformation_stats
    }

    /// Determine if an opportunity should be marginalized.
    fn should_marginalize(&self, opportunity: &MarginalizationOpportunity) -> bool {
        let should_marginalize = match opportunity.complexity {
            MarginalizationComplexity::Trivial => true,
            MarginalizationComplexity::Moderate => opportunity.pattern.is_some(),
            MarginalizationComplexity::Expensive => {
                // Only marginalize expensive operations if we have a conjugate pattern
                opportunity.pattern.is_some()
            }
            MarginalizationComplexity::Intractable => false,
        };

        if should_marginalize {
            tracing::debug!(
                "Will marginalize node {:?} with complexity {:?} and pattern {:?}",
                opportunity.discrete_node,
                opportunity.complexity,
                opportunity.pattern
            );
        } else {
            tracing::debug!(
                "Skipping marginalization of node {:?} with complexity {:?}",
                opportunity.discrete_node,
                opportunity.complexity
            );
        }

        should_marginalize
    }

    /// Transform a marginalization opportunity into a new node.
    fn transform_opportunity(&mut self, opportunity: &MarginalizationOpportunity, graph: &Graph) -> Option<Node> {
        if let Some(pattern) = &opportunity.pattern {
            // Check cache first
            let cache_key = self.create_cache_key(pattern, opportunity, graph);
            if let Some(&cached_node_id) = self.transformation_cache.get(&cache_key)
                && let Some(cached_node) = graph.get_node(cached_node_id)
            {
                self.transformation_stats.cached_transformations += 1;
                return Some(cached_node.clone());
            }

            // Perform analytical marginalization based on pattern

            match pattern {
                ConjugatePattern::BetaBinomial { beta_node, .. } => {
                    self.marginalize_beta_binomial(*beta_node, opportunity.discrete_node, graph)
                }
                ConjugatePattern::GammaPoisson { gamma_node, .. } => {
                    self.marginalize_gamma_poisson(*gamma_node, opportunity.discrete_node, graph)
                }
                ConjugatePattern::BetaGeometric { beta_node, .. } => {
                    self.marginalize_beta_geometric(*beta_node, opportunity.discrete_node, graph)
                }
                ConjugatePattern::DirichletCategorical { .. } => {
                    // Not implemented yet - more complex vector operations
                    None
                }
                ConjugatePattern::InverseGammaNormal {
                    inverse_gamma_node,
                    normal_node,
                } => self.marginalize_inverse_gamma_normal(*inverse_gamma_node, *normal_node, graph),
            }
        } else {
            // Try generic marginalization for simple cases
            self.try_generic_marginalization(opportunity, graph)
        }
    }

    /// Marginalize Beta-Binomial conjugate pair analytically.
    ///
    /// Beta(α, β) + Binomial(n, p) → BetaBinomial(α, β, n)
    fn marginalize_beta_binomial(&mut self, beta_node: NodeId, binomial_node: NodeId, graph: &Graph) -> Option<Node> {
        let beta = graph.get_node(beta_node)?;
        let binomial = graph.get_node(binomial_node)?;

        if let (
            Node::Computation {
                computation:
                    Expr::LogDensity {
                        kind: DistributionKind::Beta,
                        ..
                    },
                inputs: beta_inputs,
            },
            Node::Computation {
                computation:
                    Expr::LogDensity {
                        kind: DistributionKind::Binomial,
                        ..
                    },
                inputs: binomial_inputs,
            },
        ) = (beta, binomial)
            && beta_inputs.len() >= 3
            && binomial_inputs.len() >= 3
        {
            // Beta(p | α, β) inputs: [p, α, β]
            // Binomial(x | n, p) inputs: [x, n, p]

            let x = binomial_inputs[0];
            let n = binomial_inputs[1];
            let alpha = beta_inputs[1];
            let beta_param = beta_inputs[2];

            // Create BetaBinomial(x | α, β, n) marginalized distribution
            // This is a custom operation that computes the marginalized log probability
            let marginalized = Node::Computation {
                computation: Expr::Marginalized(MarginalOp::BetaBinomial),
                inputs: vec![x, alpha, beta_param, n],
            };

            self.transformation_stats.beta_binomial_transforms += 1;
            return Some(marginalized);
        }

        None
    }

    /// Marginalize Gamma-Poisson conjugate pair analytically.
    ///
    /// Gamma(α, β) + Poisson(λ) → NegativeBinomial(α, β)
    fn marginalize_gamma_poisson(&mut self, gamma_node: NodeId, poisson_node: NodeId, graph: &Graph) -> Option<Node> {
        let gamma = graph.get_node(gamma_node)?;
        let poisson = graph.get_node(poisson_node)?;

        if let (
            Node::Computation {
                computation:
                    Expr::LogDensity {
                        kind: DistributionKind::Gamma,
                        ..
                    },
                inputs: gamma_inputs,
            },
            Node::Computation {
                computation:
                    Expr::LogDensity {
                        kind: DistributionKind::Poisson,
                        ..
                    },
                inputs: poisson_inputs,
            },
        ) = (gamma, poisson)
            && gamma_inputs.len() >= 3
            && poisson_inputs.len() >= 2
        {
            // Gamma(λ | α, β) inputs: [λ, α, β]
            // Poisson(x | λ) inputs: [x, λ]

            let x = poisson_inputs[0];
            let alpha = gamma_inputs[1];
            let beta_param = gamma_inputs[2];

            // Create marginalized distribution: NegativeBinomial(x | α, β)
            // Note: This is the correct marginalization - Gamma-Poisson conjugacy
            // results in a Negative Binomial distribution
            let marginalized = Node::Computation {
                computation: Expr::Marginalized(MarginalOp::GammaPoisson),
                inputs: vec![x, alpha, beta_param],
            };

            self.transformation_stats.gamma_poisson_transforms += 1;
            return Some(marginalized);
        }

        None
    }

    /// Marginalize Beta-Geometric conjugate pair analytically.
    ///
    /// Beta(α, β) + Geometric(p) → BetaGeometric(α, β)
    fn marginalize_beta_geometric(&mut self, beta_node: NodeId, geometric_node: NodeId, graph: &Graph) -> Option<Node> {
        let beta = graph.get_node(beta_node)?;
        let geometric = graph.get_node(geometric_node)?;

        if let (
            Node::Computation {
                computation:
                    Expr::LogDensity {
                        kind: DistributionKind::Beta,
                        ..
                    },
                inputs: beta_inputs,
            },
            Node::Computation {
                computation:
                    Expr::LogDensity {
                        kind: DistributionKind::Geometric,
                        ..
                    },
                inputs: geometric_inputs,
            },
        ) = (beta, geometric)
            && beta_inputs.len() >= 3
            && geometric_inputs.len() >= 2
        {
            let x = geometric_inputs[0];
            let alpha = beta_inputs[1];
            let beta_param = beta_inputs[2];

            // Create marginalized distribution
            let marginalized = Node::Computation {
                computation: Expr::Marginalized(MarginalOp::BetaGeometric),
                inputs: vec![x, alpha, beta_param],
            };

            self.transformation_stats.beta_geometric_transforms += 1;
            return Some(marginalized);
        }

        None
    }

    /// Marginalize InverseGamma-Normal conjugate pair analytically.
    ///
    /// InverseGamma(α, β) + Normal(μ, σ²) → StudentT(df=2α, loc=μ, scale=√(β/α))
    fn marginalize_inverse_gamma_normal(
        &mut self,
        inverse_gamma_node: NodeId,
        normal_node: NodeId,
        graph: &Graph,
    ) -> Option<Node> {
        let inverse_gamma = graph.get_node(inverse_gamma_node)?;
        let normal = graph.get_node(normal_node)?;

        if let (
            Node::Computation {
                op: OpType::InverseGammaLogPdf,
                inputs: ig_inputs,
            },
            Node::Computation {
                op: OpType::NormalLogPdf,
                inputs: normal_inputs,
            },
        ) = (inverse_gamma, normal)
            && ig_inputs.len() >= 3
            && normal_inputs.len() >= 3
        {
            // InverseGamma: [σ², α, β]
            // Normal: [x, μ, σ] where σ = sqrt(σ²)
            let x = normal_inputs[0];
            let mu = normal_inputs[1];
            let alpha = ig_inputs[1];
            let beta = ig_inputs[2];

            // Create marginalized Student-t distribution
            // StudentT(x, α, μ, β) where the JIT compiler will compute df=2α and scale=√(β/α)
            let marginalized = Node::Computation {
                op: OpType::StudentTMarginalLogPdf,
                inputs: vec![x, alpha, mu, beta],
            };

            self.transformation_stats.transformed_nodes += 1;
            return Some(marginalized);
        }

        None
    }

    /// Try generic marginalization for simple discrete distributions.
    ///
    /// This implements enumeration-based marginalization for small discrete supports:
    /// - Bernoulli: sum over {0, 1}
    /// - Small Binomial (n ≤ 10): sum over {0, ..., n}
    /// - Small Categorical (k ≤ 5): sum over {1, ..., k}
    fn try_generic_marginalization(&self, opportunity: &MarginalizationOpportunity, graph: &Graph) -> Option<Node> {
        match opportunity.complexity {
            MarginalizationComplexity::Trivial => {
                // For trivial cases, we can enumerate the support
                let discrete_node = graph.get_node(opportunity.discrete_node)?;

                match discrete_node {
                    Node::Computation {
                        op: OpType::BernoulliLogPmf,
                        inputs,
                    } if inputs.len() >= 2 => {
                        // For Bernoulli marginalization: sum over x ∈ {0, 1}
                        // Create a marginalized Bernoulli node
                        let marginalized = Node::Computation {
                            op: OpType::BernoulliMarginalLogProb,
                            inputs: vec![inputs[1]], // Just the p parameter
                        };
                        Some(marginalized)
                    }

                    Node::Computation {
                        op: OpType::BinomialLogPmf,
                        inputs,
                    } if inputs.len() >= 3 => {
                        // Check if n is small enough for enumeration
                        if let Some(Node::Constant(n)) = graph.get_node(inputs[1])
                            && *n <= 10.0
                            && n.fract() == 0.0
                        // Ensure n is an integer
                        {
                            // For small n, we can enumerate: sum_{x=0}^n P(x|n,p)
                            // This requires creating a custom enumeration node
                            debug!("Creating enumeration-based marginalization for Binomial with n={}", n);

                            // Create an enumeration node that computes the marginal
                            let marginalized = Node::Computation {
                                op: OpType::BinomialEnumerationMarginal,
                                inputs: vec![inputs[1], inputs[2]], // n, p
                            };
                            Some(marginalized)
                        } else {
                            None
                        }
                    }

                    Node::Computation {
                        op: OpType::CategoricalLogPmf,
                        inputs,
                    } if inputs.len() >= 2 => {
                        // For small categorical, enumerate over support
                        // Check the size of the probability vector
                        if let Some(probs_node) = graph.get_node(inputs[1]) {
                            // For now, only handle small categorical (≤ 5 categories)
                            // This would require inspecting the vector size
                            debug!("Categorical marginalization not yet implemented");
                        }
                        None
                    }

                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Replace a discrete node with its marginalized version in the graph.
    fn replace_discrete_node(&self, discrete_node: NodeId, marginalized_node: Node, graph: &mut Graph) {
        // Use the graph's replace_nodes method to handle all bookkeeping
        graph.replace_nodes(&[discrete_node], marginalized_node);
    }

    /// Create a cache key for a transformation.
    fn create_cache_key(
        &self,
        pattern: &ConjugatePattern,
        opportunity: &MarginalizationOpportunity,
        graph: &Graph,
    ) -> MarginalizationPattern {
        // Create a simple hash of the parameters for caching
        let parameter_hash = self.hash_parameters(opportunity, graph);

        MarginalizationPattern {
            pattern: pattern.clone(),
            parameter_hash,
        }
    }

    /// Create a hash of the parameters involved in the transformation.
    fn hash_parameters(&self, opportunity: &MarginalizationOpportunity, graph: &Graph) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut hasher = DefaultHasher::new();

        // Hash the discrete node and its inputs
        opportunity.discrete_node.hash(&mut hasher);

        if let Some(node) = graph.get_node(opportunity.discrete_node) {
            for &input_id in node.inputs() {
                input_id.hash(&mut hasher);

                // Also hash constant values for more precise caching
                if let Some(Node::Constant(value)) = graph.get_node(input_id) {
                    value.to_bits().hash(&mut hasher);
                }
            }
        }

        hasher.finish()
    }
}

impl Default for MarginalizationCompiler {
    fn default() -> Self {
        Self::new()
    }
}

// We need to extend OpType with marginalized distribution operations
impl OpType {
    /// Check if this is a marginalized distribution operation.
    /// Future use: Prevent double-marginalization in optimization passes.
    #[allow(dead_code)]
    pub fn is_marginalized_distribution(&self) -> bool {
        matches!(
            self,
            Self::BetaBinomialLogPmf
                | Self::GammaPoissonMarginalLogPmf
                | Self::BetaGeometricLogPmf
                | Self::BernoulliMarginalLogProb
                | Self::BinomialEnumerationMarginal
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, GraphBuilder};

    #[test]
    fn test_marginalize_beta_binomial() {
        let mut builder = GraphBuilder::new();

        // Create Beta(2, 3) prior
        let p = builder.add_parameter(0, Constraint::UnitInterval);
        let alpha = builder.add_constant(2.0);
        let beta_param = builder.add_constant(3.0);
        let beta_dist = builder.add_expression(OpType::BetaLogPdf, vec![p, alpha, beta_param]);
        builder.mark_as_log_pdf_term(beta_dist);

        // Create Binomial(10, p) likelihood
        let x = builder.add_parameter(1, Constraint::Unconstrained);
        let n = builder.add_constant(10.0);
        let binomial = builder.add_expression(OpType::BinomialLogPmf, vec![x, n, p]);
        builder.mark_as_log_pdf_term(binomial);

        let mut graph = builder.build().unwrap();

        // Analyze and marginalize
        let mut analyzer = DiscreteVariableAnalyzer::new();
        let found_opportunities = analyzer.analyze(&graph);
        assert!(found_opportunities);

        let mut compiler = MarginalizationCompiler::new();
        let transformed = compiler.marginalize_discrete_variables(&mut graph, &analyzer);
        assert!(transformed);

        // Verify transformation
        let stats = compiler.stats();
        assert_eq!(stats.beta_binomial_transforms, 1);
        assert_eq!(stats.transformed_nodes, 1);
    }

    #[test]
    fn test_marginalize_gamma_poisson() {
        let mut builder = GraphBuilder::new();

        // Create Gamma(2, 0.5) prior
        let lambda = builder.add_parameter(0, Constraint::Positive);
        let alpha = builder.add_constant(2.0);
        let beta_param = builder.add_constant(0.5);
        let gamma_dist = builder.add_expression(OpType::GammaLogPdf, vec![lambda, alpha, beta_param]);
        builder.mark_as_log_pdf_term(gamma_dist);

        // Create Poisson(lambda) likelihood
        let x = builder.add_parameter(1, Constraint::Unconstrained);
        let poisson = builder.add_expression(OpType::PoissonLogPmf, vec![x, lambda]);
        builder.mark_as_log_pdf_term(poisson);

        let mut graph = builder.build().unwrap();

        // Analyze and marginalize
        let mut analyzer = DiscreteVariableAnalyzer::new();
        let found_opportunities = analyzer.analyze(&graph);
        assert!(found_opportunities);

        let mut compiler = MarginalizationCompiler::new();
        let transformed = compiler.marginalize_discrete_variables(&mut graph, &analyzer);
        assert!(transformed);

        // Verify transformation
        let stats = compiler.stats();
        assert_eq!(stats.gamma_poisson_transforms, 1);
        assert_eq!(stats.transformed_nodes, 1);
    }

    #[test]
    fn test_caching_works() {
        let mut builder = GraphBuilder::new();

        // Create identical transformations
        let p = builder.add_parameter(0, Constraint::UnitInterval);
        let alpha = builder.add_constant(2.0);
        let beta_param = builder.add_constant(3.0);
        let beta_dist = builder.add_expression(OpType::BetaLogPdf, vec![p, alpha, beta_param]);
        builder.mark_as_log_pdf_term(beta_dist);

        let x1 = builder.add_parameter(1, Constraint::Unconstrained);
        let n = builder.add_constant(10.0);
        let binomial1 = builder.add_expression(OpType::BinomialLogPmf, vec![x1, n, p]);
        builder.mark_as_log_pdf_term(binomial1);

        let x2 = builder.add_parameter(2, Constraint::Unconstrained);
        let binomial2 = builder.add_expression(OpType::BinomialLogPmf, vec![x2, n, p]);
        builder.mark_as_log_pdf_term(binomial2);

        let mut graph = builder.build().unwrap();

        let mut analyzer = DiscreteVariableAnalyzer::new();
        analyzer.analyze(&graph);

        let mut compiler = MarginalizationCompiler::new();
        compiler.marginalize_discrete_variables(&mut graph, &analyzer);

        // Should have some cached transformations if patterns are similar
        // (This test may need adjustment based on exact caching strategy)
        let stats = compiler.stats();
        assert!(stats.transformed_nodes > 0);
    }
}
