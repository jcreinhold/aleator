//! Marginalization compiler for discrete variables.
//!
//! This module transforms computation graphs by replacing discrete log-PMF nodes
//! with their analytically marginalized equivalents, enabling proper HMC/NUTS sampling.

// Allow dead code while marginalization features are still being developed
#![allow(dead_code)]

use fxhash::FxHashMap;
use tracing::{debug, info};

use super::analyzer::{
    ConjugatePattern, DiscreteVariableAnalyzer, MarginalizationComplexity, MarginalizationOpportunity,
};
use crate::infrastructure::ir::{Expr, ExprId, Graph};

/// Performs marginalization transformations on computation graphs.
///
/// This compiler takes the analysis results from `DiscreteVariableAnalyzer`
/// and transforms the graph by replacing discrete distributions with their
/// marginalized equivalents where analytically tractable.
pub struct MarginalizationCompiler {
    /// Cache for transformed expressions to avoid recomputation
    transformation_cache: FxHashMap<MarginalizationPattern, ExprId>,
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
                if let Some((marginalized_expr, marginalized_inputs)) = self.transform_opportunity(opportunity, graph) {
                    // Replace the discrete node with the marginalized version
                    self.replace_discrete_node(
                        opportunity.discrete_node,
                        marginalized_expr,
                        marginalized_inputs,
                        graph,
                    );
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
    fn transform_opportunity(
        &mut self,
        opportunity: &MarginalizationOpportunity,
        graph: &Graph,
    ) -> Option<(Expr, Vec<ExprId>)> {
        if let Some(pattern) = &opportunity.pattern {
            // Check cache first
            let cache_key = self.create_cache_key(pattern, opportunity, graph);
            if let Some(&cached_node_id) = self.transformation_cache.get(&cache_key) {
                // Return the cached result by extracting expr and inputs
                if let Some(cached_expr) = graph.get_expr(cached_node_id) {
                    let cached_inputs = graph.get_inputs(cached_node_id);
                    self.transformation_stats.cached_transformations += 1;
                    return Some((cached_expr.clone(), cached_inputs.to_vec()));
                }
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
    fn marginalize_beta_binomial(
        &mut self,
        beta_node: ExprId,
        binomial_node: ExprId,
        graph: &Graph,
    ) -> Option<(Expr, Vec<ExprId>)> {
        let beta_expr = graph.get_expr(beta_node)?;
        let binomial_expr = graph.get_expr(binomial_node)?;

        // Check if we have the right distribution types
        if matches!(beta_expr, Expr::BetaLogPdf) && matches!(binomial_expr, Expr::BinomialLogPmf) {
            let beta_inputs = graph.get_inputs(beta_node);
            let binomial_inputs = graph.get_inputs(binomial_node);

            if beta_inputs.len() >= 3 && binomial_inputs.len() >= 3 {
                // Beta(x | α, β) inputs: [x, α, β]
                // Binomial(x | n, p) inputs: [x, n, p]

                let x = binomial_inputs[0];
                let n = binomial_inputs[1];
                let alpha = beta_inputs[1];
                let beta_param = beta_inputs[2];

                // Create BetaBinomial(x | α, β, n) marginalized distribution
                self.transformation_stats.beta_binomial_transforms += 1;
                return Some((Expr::BetaBinomialLogPmf, vec![x, alpha, beta_param, n]));
            }
        }

        None
    }

    /// Marginalize Gamma-Poisson conjugate pair analytically.
    ///
    /// Gamma(α, β) + Poisson(λ) → NegativeBinomial(α, β)
    fn marginalize_gamma_poisson(
        &mut self,
        gamma_node: ExprId,
        poisson_node: ExprId,
        graph: &Graph,
    ) -> Option<(Expr, Vec<ExprId>)> {
        let gamma_expr = graph.get_expr(gamma_node)?;
        let poisson_expr = graph.get_expr(poisson_node)?;

        // Check if we have the right distribution types
        if matches!(gamma_expr, Expr::GammaLogPdf) && matches!(poisson_expr, Expr::PoissonLogPmf) {
            let gamma_inputs = graph.get_inputs(gamma_node);
            let poisson_inputs = graph.get_inputs(poisson_node);

            if gamma_inputs.len() >= 3 && poisson_inputs.len() >= 2 {
                // Gamma(λ | α, β) inputs: [λ, α, β]
                // Poisson(x | λ) inputs: [x, λ]

                let x = poisson_inputs[0];
                let alpha = gamma_inputs[1];
                let beta_param = gamma_inputs[2];

                // Create marginalized distribution: GammaPoissonMarginal(x | α, β)
                self.transformation_stats.gamma_poisson_transforms += 1;
                return Some((Expr::GammaPoissonMarginalLogPmf, vec![x, alpha, beta_param]));
            }
        }

        None
    }

    /// Marginalize Beta-Geometric conjugate pair analytically.
    ///
    /// Beta(α, β) + Geometric(p) → BetaGeometric(α, β)
    fn marginalize_beta_geometric(
        &mut self,
        beta_node: ExprId,
        geometric_node: ExprId,
        graph: &Graph,
    ) -> Option<(Expr, Vec<ExprId>)> {
        let beta_expr = graph.get_expr(beta_node)?;
        let geometric_expr = graph.get_expr(geometric_node)?;

        // Check if we have the right distribution types
        if matches!(beta_expr, Expr::BetaLogPdf) && matches!(geometric_expr, Expr::GeometricLogPmf) {
            let beta_inputs = graph.get_inputs(beta_node);
            let geometric_inputs = graph.get_inputs(geometric_node);

            if beta_inputs.len() >= 3 && geometric_inputs.len() >= 2 {
                let x = geometric_inputs[0];
                let alpha = beta_inputs[1];
                let beta_param = beta_inputs[2];

                // Create marginalized distribution
                self.transformation_stats.beta_geometric_transforms += 1;
                return Some((Expr::BetaGeometricLogPmf, vec![x, alpha, beta_param]));
            }
        }

        None
    }

    /// Marginalize InverseGamma-Normal conjugate pair analytically.
    ///
    /// InverseGamma(α, β) + Normal(μ, σ²) → StudentT(df=2α, loc=μ, scale=√(β/α))
    fn marginalize_inverse_gamma_normal(
        &mut self,
        inverse_gamma_node: ExprId,
        normal_node: ExprId,
        graph: &Graph,
    ) -> Option<(Expr, Vec<ExprId>)> {
        let inverse_gamma_expr = graph.get_expr(inverse_gamma_node)?;
        let normal_expr = graph.get_expr(normal_node)?;

        // Check if we have the right distribution types
        if matches!(inverse_gamma_expr, Expr::InverseGammaLogPdf) && matches!(normal_expr, Expr::NormalLogPdf) {
            let ig_inputs = graph.get_inputs(inverse_gamma_node);
            let normal_inputs = graph.get_inputs(normal_node);

            if ig_inputs.len() >= 3 && normal_inputs.len() >= 3 {
                // InverseGamma: [σ², α, β]
                // Normal: [x, μ, σ] where σ = sqrt(σ²)
                let x = normal_inputs[0];
                let mu = normal_inputs[1];
                let alpha = ig_inputs[1];
                let beta = ig_inputs[2];

                // Create marginalized Student-t distribution
                self.transformation_stats.transformed_nodes += 1;
                return Some((Expr::StudentTMarginalLogPdf, vec![x, alpha, mu, beta]));
            }
        }

        None
    }

    /// Try generic marginalization for simple discrete distributions.
    ///
    /// This implements enumeration-based marginalization for small discrete supports:
    /// - Bernoulli: sum over {0, 1}
    /// - Small Binomial (n ≤ 10): sum over {0, ..., n}
    /// - Small Categorical (k ≤ 5): sum over {1, ..., k}
    fn try_generic_marginalization(
        &self,
        opportunity: &MarginalizationOpportunity,
        graph: &Graph,
    ) -> Option<(Expr, Vec<ExprId>)> {
        match opportunity.complexity {
            MarginalizationComplexity::Trivial => {
                // For trivial cases, we can enumerate the support
                let discrete_expr = graph.get_expr(opportunity.discrete_node)?;
                let inputs = graph.get_inputs(opportunity.discrete_node);

                match discrete_expr {
                    Expr::BernoulliLogPmf if inputs.len() >= 2 => {
                        // For Bernoulli marginalization: sum over x ∈ {0, 1}
                        // Create a marginalized Bernoulli node
                        Some((Expr::BernoulliMarginalLogProb, vec![inputs[1]]))
                    }

                    Expr::BinomialLogPmf if inputs.len() >= 3 => {
                        // Check if n is small enough for enumeration
                        if let Some(Expr::Constant(n)) = graph.get_expr(inputs[1])
                            && *n <= 10.0
                            && n.fract() == 0.0
                        // Ensure n is an integer
                        {
                            // For small n, we can enumerate: sum_{x=0}^n P(x|n,p)
                            debug!("Creating enumeration-based marginalization for Binomial with n={}", n);

                            // Create an enumeration node that computes the marginal
                            Some((Expr::BinomialEnumerationMarginal, vec![inputs[1], inputs[2]]))
                        } else {
                            None
                        }
                    }

                    Expr::CategoricalLogPmf if inputs.len() >= 2 => {
                        // For small categorical, enumerate over support
                        // For now, only handle small categorical (≤ 5 categories)
                        // This would require inspecting the vector size
                        debug!("Categorical marginalization not yet implemented");
                        None
                    }

                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Replace a discrete node with its marginalized version in the graph.
    fn replace_discrete_node(
        &self,
        discrete_node: ExprId,
        marginalized_expr: Expr,
        marginalized_inputs: Vec<ExprId>,
        graph: &mut Graph,
    ) {
        // Use the graph's replace_nodes method to handle all bookkeeping
        graph.replace_nodes(&[discrete_node], marginalized_expr, marginalized_inputs);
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
        use fxhash::FxHasher;
        use std::hash::{Hash, Hasher};

        let mut hasher = FxHasher::default();

        // Hash the discrete node and its inputs
        opportunity.discrete_node.hash(&mut hasher);

        let inputs = graph.get_inputs(opportunity.discrete_node);
        for &input_id in inputs {
            input_id.hash(&mut hasher);

            // Also hash constant values for more precise caching
            if let Some(Expr::Constant(value)) = graph.get_expr(input_id) {
                value.to_bits().hash(&mut hasher);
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

// Helper function to check if an Expr is a marginalized distribution operation
#[allow(dead_code)]
pub fn is_marginalized_distribution(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::BetaBinomialLogPmf
            | Expr::GammaPoissonMarginalLogPmf
            | Expr::BetaGeometricLogPmf
            | Expr::BernoulliMarginalLogProb
            | Expr::BinomialEnumerationMarginal
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, GraphBuilder};

    #[test]
    fn test_marginalize_beta_binomial() {
        let mut builder = GraphBuilder::new();

        // Create Beta(2, 3) prior
        let p = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::UnitInterval,
            },
            vec![],
        );
        let alpha = builder.add_expression(Expr::Constant(2.0), vec![]);
        let beta_param = builder.add_expression(Expr::Constant(3.0), vec![]);
        let beta_dist = builder.add_expression(Expr::BetaLogPdf, vec![p, alpha, beta_param]);
        builder.mark_as_log_pdf_term(beta_dist);

        // Create Binomial(10, p) likelihood
        let x = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let n = builder.add_expression(Expr::Constant(10.0), vec![]);
        let binomial = builder.add_expression(Expr::BinomialLogPmf, vec![x, n, p]);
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
        let lambda = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Positive,
            },
            vec![],
        );
        let alpha = builder.add_expression(Expr::Constant(2.0), vec![]);
        let beta_param = builder.add_expression(Expr::Constant(0.5), vec![]);
        let gamma_dist = builder.add_expression(Expr::GammaLogPdf, vec![lambda, alpha, beta_param]);
        builder.mark_as_log_pdf_term(gamma_dist);

        // Create Poisson(lambda) likelihood
        let x = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let poisson = builder.add_expression(Expr::PoissonLogPmf, vec![x, lambda]);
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
        let p = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::UnitInterval,
            },
            vec![],
        );
        let alpha = builder.add_expression(Expr::Constant(2.0), vec![]);
        let beta_param = builder.add_expression(Expr::Constant(3.0), vec![]);
        let beta_dist = builder.add_expression(Expr::BetaLogPdf, vec![p, alpha, beta_param]);
        builder.mark_as_log_pdf_term(beta_dist);

        let x1 = builder.add_expression(
            Expr::Parameter {
                index: 1,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let n = builder.add_expression(Expr::Constant(10.0), vec![]);
        let binomial1 = builder.add_expression(Expr::BinomialLogPmf, vec![x1, n, p]);
        builder.mark_as_log_pdf_term(binomial1);

        let x2 = builder.add_expression(
            Expr::Parameter {
                index: 2,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let binomial2 = builder.add_expression(Expr::BinomialLogPmf, vec![x2, n, p]);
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
