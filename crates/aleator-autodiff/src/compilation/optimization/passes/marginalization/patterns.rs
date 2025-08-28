//! Conjugacy database for analytical marginalization.
//!
//! This module provides pre-computed analytical marginalizations for common
//! conjugate prior-likelihood pairs in probabilistic programming.

use fxhash::FxHashMap;
use std::sync::OnceLock;

use super::analyzer::ConjugatePattern;
use crate::infrastructure::ir::{DistributionKind, Expr, MarginalOp, Node, NodeId, OpType};

/// Database of conjugate patterns and their analytical marginalization rules.
pub struct ConjugacyDatabase {
    /// Map from conjugate patterns to their marginalization rules
    patterns: FxHashMap<ConjugatePatternKey, MarginalizationRule>,
}

/// Key for identifying conjugate patterns in the database.
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub enum ConjugatePatternKey {
    BetaBinomial,
    GammaPoisson,
    BetaGeometric,
    DirichletCategorical,
    InverseGammaNormal,
    /// Future: Normal likelihood with Gamma precision.
    /// This pattern arises in hierarchical models with unknown variance.
    #[allow(dead_code)]
    GammaNormal,
    /// Future: `NegativeBinomial` with Beta success probability.
    /// Useful for overdispersed count data with uncertainty in the success probability.
    #[allow(dead_code)]
    BetaNegativeBinomial,
}

/// Rule for performing analytical marginalization.
#[derive(Debug, Clone)]
pub struct MarginalizationRule {
    /// Function that creates the marginalized node.
    /// Will be used when JIT compiler integration is complete.
    #[allow(dead_code)]
    pub transformation: MarginalizationTransform,
    /// Expected computational cost (relative scale)
    pub computational_cost: usize,
    /// Numerical stability properties
    pub numerical_stability: NumericalStability,
    /// Mathematical description for documentation
    pub description: String,
}

/// Transformation function type for creating marginalized distributions.
pub type MarginalizationTransform = fn(&MarginalizationContext) -> Option<Node>;

/// Context passed to marginalization transformation functions.
pub struct MarginalizationContext {
    /// Parameters from the prior distribution
    pub prior_params: Vec<NodeId>,
    /// Parameters from the likelihood distribution
    pub likelihood_params: Vec<NodeId>,
    /// The observation variable
    pub observation: NodeId,
}

/// Numerical stability classification for marginalization rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumericalStability {
    /// Very stable across all parameter ranges.
    /// Will be used when implementing actual marginalized distributions.
    #[allow(dead_code)]
    Excellent,
    /// Stable for typical parameter ranges
    Good,
    /// May have issues with extreme parameters.
    /// Will be used for distributions with numerical challenges.
    #[allow(dead_code)]
    Moderate,
    /// Requires careful numerical handling.
    /// Will be used for distributions prone to overflow/underflow.
    #[allow(dead_code)]
    Poor,
}

impl ConjugacyDatabase {
    /// Get the global conjugacy database instance.
    pub fn instance() -> &'static Self {
        static DATABASE: OnceLock<ConjugacyDatabase> = OnceLock::new();
        DATABASE.get_or_init(|| {
            let mut db = Self::new();
            db.populate_standard_patterns();
            db
        })
    }

    /// Create a new empty conjugacy database.
    fn new() -> Self {
        Self {
            patterns: FxHashMap::default(),
        }
    }

    /// Get the marginalization rule for a conjugate pattern.
    pub fn get_rule(&self, pattern: &ConjugatePattern) -> Option<&MarginalizationRule> {
        let key = Self::pattern_to_key(pattern);
        self.patterns.get(&key)
    }

    /// Check if a conjugate pattern is supported.
    /// Future use: Query supported patterns before attempting marginalization.
    #[allow(dead_code)]
    pub fn is_supported(&self, pattern: &ConjugatePattern) -> bool {
        let key = Self::pattern_to_key(pattern);
        self.patterns.contains_key(&key)
    }

    /// Get all supported conjugate patterns.
    pub fn supported_patterns(&self) -> Vec<ConjugatePatternKey> {
        self.patterns.keys().cloned().collect()
    }

    /// Get computational cost estimate for a pattern.
    pub fn get_cost(&self, pattern: &ConjugatePattern) -> Option<usize> {
        self.get_rule(pattern).map(|rule| rule.computational_cost)
    }

    /// Get numerical stability rating for a pattern.
    pub fn get_stability(&self, pattern: &ConjugatePattern) -> Option<NumericalStability> {
        self.get_rule(pattern).map(|rule| rule.numerical_stability)
    }

    /// Populate the database with standard conjugate patterns.
    fn populate_standard_patterns(&mut self) {
        // Beta-Binomial conjugacy
        self.patterns.insert(
            ConjugatePatternKey::BetaBinomial,
            MarginalizationRule {
                transformation: create_beta_binomial_marginalization,
                computational_cost: 10, // Relatively fast
                numerical_stability: NumericalStability::Good,
                description: "Beta(α,β) + Binomial(n,p) → BetaBinomial(α,β,n)".to_string(),
            },
        );

        // Gamma-Poisson conjugacy
        self.patterns.insert(
            ConjugatePatternKey::GammaPoisson,
            MarginalizationRule {
                transformation: create_gamma_poisson_marginalization,
                computational_cost: 15, // Requires gamma function computations
                numerical_stability: NumericalStability::Good,
                description: "Gamma(α,β) + Poisson(λ) → NegativeBinomial(α,β/(1+β))".to_string(),
            },
        );

        // Beta-Geometric conjugacy
        self.patterns.insert(
            ConjugatePatternKey::BetaGeometric,
            MarginalizationRule {
                transformation: create_beta_geometric_marginalization,
                computational_cost: 12, // Similar to Beta-Binomial
                numerical_stability: NumericalStability::Good,
                description: "Beta(α,β) + Geometric(p) → BetaGeometric(α,β)".to_string(),
            },
        );

        // InverseGamma-Normal conjugacy
        self.patterns.insert(
            ConjugatePatternKey::InverseGammaNormal,
            MarginalizationRule {
                transformation: create_inverse_gamma_normal_marginalization,
                computational_cost: 20, // Requires Student-t computation
                numerical_stability: NumericalStability::Good,
                description: "InverseGamma(α,β) + Normal(μ,σ²) → StudentT(df=2α, loc=μ, scale=√(β/α))".to_string(),
            },
        );

        // Future patterns can be added here:
        // - Dirichlet-Categorical
        // - Gamma-Normal (precision)
        // - Wishart-MultivariateNormal
    }

    /// Convert a `ConjugatePattern` to a database key.
    fn pattern_to_key(pattern: &ConjugatePattern) -> ConjugatePatternKey {
        match pattern {
            ConjugatePattern::BetaBinomial { .. } => ConjugatePatternKey::BetaBinomial,
            ConjugatePattern::GammaPoisson { .. } => ConjugatePatternKey::GammaPoisson,
            ConjugatePattern::BetaGeometric { .. } => ConjugatePatternKey::BetaGeometric,
            ConjugatePattern::DirichletCategorical { .. } => ConjugatePatternKey::DirichletCategorical,
            ConjugatePattern::InverseGammaNormal { .. } => ConjugatePatternKey::InverseGammaNormal,
        }
    }
}

/// Create a Beta-Binomial marginalized distribution.
///
/// Mathematical formula:
/// P(x | α, β, n) = C(n,x) * B(x+α, n-x+β) / B(α,β)
/// where B(a,b) is the Beta function and C(n,x) is the binomial coefficient.
fn create_beta_binomial_marginalization(ctx: &MarginalizationContext) -> Option<Node> {
    if ctx.prior_params.len() >= 2 && ctx.likelihood_params.len() >= 2 {
        // prior_params: [α, β] from Beta(α, β)
        // likelihood_params: [n, p] from Binomial(x | n, p)
        // observation: x

        let alpha = ctx.prior_params[0];
        let beta = ctx.prior_params[1];
        let n = ctx.likelihood_params[0];
        let x = ctx.observation;

        Some(Node::Computation {
            computation: Expr::Marginalized(MarginalOp::BetaBinomial),
            inputs: vec![x, alpha, beta, n],
        })
    } else {
        None
    }
}

/// Create a Gamma-Poisson marginalized distribution.
///
/// Mathematical formula:
/// The marginalization of λ ~ Gamma(α, β) and x | λ ~ Poisson(λ)
/// results in x ~ NegativeBinomial(r=α, p=β/(1+β))
///
/// P(x | α, β) = Γ(x+α) / (Γ(α) * x!) * (β/(1+β))^α * (1/(1+β))^x
fn create_gamma_poisson_marginalization(ctx: &MarginalizationContext) -> Option<Node> {
    if ctx.prior_params.len() >= 2 && !ctx.likelihood_params.is_empty() {
        // prior_params: [α, β] from Gamma(α, β)
        // observation: x from Poisson(x | λ)

        let alpha = ctx.prior_params[0];
        let beta = ctx.prior_params[1];
        let x = ctx.observation;

        Some(Node::Computation {
            computation: Expr::Marginalized(MarginalOp::GammaPoisson),
            inputs: vec![x, alpha, beta],
        })
    } else {
        None
    }
}

/// Create a Beta-Geometric marginalized distribution.
///
/// Mathematical formula:
/// The marginalization of p ~ Beta(α, β) and x | p ~ Geometric(p)
/// results in x ~ BetaGeometric(α, β)
///
/// P(x | α, β) = B(x+α-1, β+1) / B(α, β) * (x-1)! / Γ(x+α+β)
fn create_beta_geometric_marginalization(ctx: &MarginalizationContext) -> Option<Node> {
    if ctx.prior_params.len() >= 2 && !ctx.likelihood_params.is_empty() {
        // prior_params: [α, β] from Beta(α, β)
        // observation: x from Geometric(x | p)

        let alpha = ctx.prior_params[0];
        let beta = ctx.prior_params[1];
        let x = ctx.observation;

        Some(Node::Computation {
            computation: Expr::Marginalized(MarginalOp::BetaGeometric),
            inputs: vec![x, alpha, beta],
        })
    } else {
        None
    }
}

/// Create an InverseGamma-Normal marginalized distribution (Student-t).
///
/// Mathematical formula:
/// The marginalization of σ² ~ InverseGamma(α, β) and x | σ² ~ Normal(μ, σ²)
/// results in x ~ StudentT(df=2α, loc=μ, scale=√(β/α))
fn create_inverse_gamma_normal_marginalization(ctx: &MarginalizationContext) -> Option<Node> {
    if ctx.prior_params.len() >= 2 && !ctx.likelihood_params.is_empty() {
        // prior_params: [α, β] from InverseGamma(α, β)
        // likelihood_params: [μ] from Normal(x | μ, σ²)
        // observation: x

        let alpha = ctx.prior_params[0];
        let beta = ctx.prior_params[1];
        let mu = ctx.likelihood_params[0];
        let x = ctx.observation;

        // Student-t parameters: df = 2α, loc = μ, scale² = β/α
        // Note: We pass the parameters directly - the JIT compiler will handle the computation
        Some(Node::Computation {
            computation: Expr::Marginalized(MarginalOp::StudentT),
            inputs: vec![x, alpha, mu, beta], // x, α (for df=2α), μ, β (for scale²=β/α)
        })
    } else {
        None
    }
}

/// Helper function to extract parameters from a conjugate pattern and create marginalization context.
pub fn create_marginalization_context(
    pattern: &ConjugatePattern,
    prior_node: &Node,
    likelihood_node: &Node,
) -> Option<MarginalizationContext> {
    match pattern {
        ConjugatePattern::BetaBinomial { .. } => {
            if let (
                Node::Computation {
                    inputs: prior_inputs, ..
                },
                Node::Computation {
                    inputs: likelihood_inputs,
                    ..
                },
            ) = (prior_node, likelihood_node)
            {
                if prior_inputs.len() >= 3 && likelihood_inputs.len() >= 3 {
                    // Beta: [p, α, β], Binomial: [x, n, p]
                    Some(MarginalizationContext {
                        prior_params: vec![prior_inputs[1], prior_inputs[2]], // α, β
                        likelihood_params: vec![likelihood_inputs[1]],        // n
                        observation: likelihood_inputs[0],                    // x
                    })
                } else {
                    None
                }
            } else {
                None
            }
        }

        ConjugatePattern::GammaPoisson { .. } => {
            if let (
                Node::Computation {
                    inputs: prior_inputs, ..
                },
                Node::Computation {
                    inputs: likelihood_inputs,
                    ..
                },
            ) = (prior_node, likelihood_node)
            {
                if prior_inputs.len() >= 3 && likelihood_inputs.len() >= 2 {
                    // Gamma: [λ, α, β], Poisson: [x, λ]
                    Some(MarginalizationContext {
                        prior_params: vec![prior_inputs[1], prior_inputs[2]], // α, β
                        likelihood_params: vec![],                            // λ is marginalized out
                        observation: likelihood_inputs[0],                    // x
                    })
                } else {
                    None
                }
            } else {
                None
            }
        }

        ConjugatePattern::BetaGeometric { .. } => {
            if let (
                Node::Computation {
                    inputs: prior_inputs, ..
                },
                Node::Computation {
                    inputs: likelihood_inputs,
                    ..
                },
            ) = (prior_node, likelihood_node)
            {
                if prior_inputs.len() >= 3 && likelihood_inputs.len() >= 2 {
                    // Beta: [p, α, β], Geometric: [x, p]
                    Some(MarginalizationContext {
                        prior_params: vec![prior_inputs[1], prior_inputs[2]], // α, β
                        likelihood_params: vec![],                            // p is marginalized out
                        observation: likelihood_inputs[0],                    // x
                    })
                } else {
                    None
                }
            } else {
                None
            }
        }

        ConjugatePattern::DirichletCategorical { .. } => {
            // More complex vector case - not implemented yet
            None
        }

        ConjugatePattern::InverseGammaNormal { .. } => {
            if let (
                Node::Computation {
                    inputs: prior_inputs, ..
                },
                Node::Computation {
                    inputs: likelihood_inputs,
                    ..
                },
            ) = (prior_node, likelihood_node)
            {
                if prior_inputs.len() >= 3 && likelihood_inputs.len() >= 3 {
                    // InverseGamma: [σ², α, β], Normal: [x, μ, σ]
                    // Note: The σ in Normal comes from sqrt(σ²) where σ² ~ InverseGamma
                    Some(MarginalizationContext {
                        prior_params: vec![prior_inputs[1], prior_inputs[2]], // α, β
                        likelihood_params: vec![likelihood_inputs[1]],        // μ
                        observation: likelihood_inputs[0],                    // x
                    })
                } else {
                    None
                }
            } else {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_database_initialization() {
        let db = ConjugacyDatabase::instance();

        // Check that standard patterns are loaded
        assert!(db.patterns.contains_key(&ConjugatePatternKey::BetaBinomial));
        assert!(db.patterns.contains_key(&ConjugatePatternKey::GammaPoisson));
        assert!(db.patterns.contains_key(&ConjugatePatternKey::BetaGeometric));
    }

    #[test]
    fn test_pattern_lookup() {
        let db = ConjugacyDatabase::instance();

        let pattern = ConjugatePattern::BetaBinomial {
            beta_node: NodeId(0),
            binomial_node: NodeId(1),
        };

        let rule = db.get_rule(&pattern);
        assert!(rule.is_some());

        let rule = rule.unwrap();
        assert_eq!(rule.computational_cost, 10);
        assert_eq!(rule.numerical_stability, NumericalStability::Good);
        assert!(rule.description.contains("Beta"));
        assert!(rule.description.contains("Binomial"));
    }

    #[test]
    fn test_cost_and_stability_queries() {
        let db = ConjugacyDatabase::instance();

        let pattern = ConjugatePattern::GammaPoisson {
            gamma_node: NodeId(0),
            poisson_node: NodeId(1),
        };

        assert_eq!(db.get_cost(&pattern), Some(15));
        assert_eq!(db.get_stability(&pattern), Some(NumericalStability::Good));
    }

    #[test]
    fn test_supported_patterns() {
        let db = ConjugacyDatabase::instance();

        let patterns = db.supported_patterns();
        assert!(patterns.len() >= 3); // At least Beta-Binomial, Gamma-Poisson, Beta-Geometric

        assert!(patterns.contains(&ConjugatePatternKey::BetaBinomial));
        assert!(patterns.contains(&ConjugatePatternKey::GammaPoisson));
        assert!(patterns.contains(&ConjugatePatternKey::BetaGeometric));
    }

    #[test]
    fn test_unsupported_pattern_returns_none() {
        let db = ConjugacyDatabase::instance();

        // DirichletCategorical is not fully implemented yet
        let pattern = ConjugatePattern::DirichletCategorical {
            dirichlet_node: NodeId(0),
            categorical_node: NodeId(1),
        };

        // Should return None since it's not in the database yet
        let rule = db.get_rule(&pattern);
        assert!(rule.is_none());
    }

    #[test]
    fn test_marginalization_context_creation() {
        use crate::infrastructure::ir::NodeId;

        // Test Beta-Binomial context creation
        let pattern = ConjugatePattern::BetaBinomial {
            beta_node: NodeId(0),
            binomial_node: NodeId(1),
        };

        let beta_node = Node::Computation {
            computation: Expr::LogDensity {
                kind: DistributionKind::Beta,
                value: NodeId(10),
                params: vec![NodeId(2), NodeId(3)], // α, β
            },
            inputs: vec![NodeId(10), NodeId(2), NodeId(3)], // p, α, β
        };

        let binomial_node = Node::Computation {
            computation: Expr::LogDensity {
                kind: DistributionKind::Binomial,
                value: NodeId(0),
                params: vec![NodeId(4), NodeId(10)], // n, p
            },
            inputs: vec![NodeId(0), NodeId(4), NodeId(10)], // x, n, p
        };

        let ctx = create_marginalization_context(&pattern, &beta_node, &binomial_node);
        assert!(ctx.is_some());

        let ctx = ctx.unwrap();
        assert_eq!(ctx.prior_params, vec![NodeId(2), NodeId(3)]); // α, β
        assert_eq!(ctx.likelihood_params, vec![NodeId(4)]); // n
        assert_eq!(ctx.observation, NodeId(0)); // x
    }
}
