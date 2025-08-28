//! Model signature computation for compilation identification.
//!
//! This module provides the `ModelSignature` type that uniquely identifies
//! a model's structure for compilation purposes.

// Allow dead code for helper functions used in signature computation
#![allow(dead_code)]

use fxhash::FxHasher;
use std::hash::{Hash, Hasher};

use crate::api::config::OptLevel;
use crate::infrastructure::distributions::DistributionKind;
use crate::infrastructure::ir::{Constraint, Expr, Graph};

// Note: DistributionType enum has been removed and replaced with DistributionKind
// from the unified distribution system. This ensures a single source of truth
// for all distribution types across the codebase.

/// A unique signature identifying a model's structure.
///
/// # Why This Design
///
/// The signature must capture everything that affects code generation:
/// - Graph topology (which nodes connect to which)
/// - Operation types (what computations are performed)
/// - Parameter constraints (affect transformations)
/// - Distribution types (affect likelihood calculations)
/// - Optimization level (affects generated code)
///
/// We use hashing rather than storing the full graph to keep signatures small.
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct ModelSignature {
    /// Hash of the graph structure (topology + operations).
    pub structure_hash: u64,
    /// Parameter constraints in order.
    pub constraints: Vec<Constraint>,
    /// Distribution types used in the model.
    /// Stored as strings for debugging and metadata purposes.
    pub distributions: Vec<String>,
    /// Optimization level used for compilation.
    pub opt_level: OptLevel,
    /// Number of parameters.
    pub num_parameters: usize,
}

impl ModelSignature {
    /// Compute a signature from a computation graph.
    ///
    /// # Why This Algorithm
    ///
    /// We hash the graph structure by traversing in topological order and
    /// hashing each node's operation type and connections. This ensures:
    /// - Same graph structure produces same hash
    /// - Different structures produce different hashes (with high probability)
    /// - Order independence for commutative operations
    pub fn from_graph(graph: &Graph, opt_level: OptLevel) -> Self {
        let mut hasher = FxHasher::default();
        let mut constraints = Vec::new();
        let mut distributions = Vec::new();

        // Get topological order for consistent hashing
        let order = graph.topological_order().unwrap_or_default();

        // Hash each node in order
        for node_id in order {
            if let Some(node) = graph.get_node(node_id) {
                // Hash the node ID to capture position
                node_id.0.hash(&mut hasher);

                match node {
                    Expr::Parameter { index, constraint } => {
                        // Track parameter constraints
                        if *index >= constraints.len() {
                            constraints.resize(index + 1, Constraint::Unconstrained);
                        }
                        constraints[*index] = *constraint;

                        // Hash parameter info
                        "param".hash(&mut hasher);
                        index.hash(&mut hasher);
                        constraint.hash(&mut hasher);
                    }
                    Expr::Constant(value) => {
                        // Hash constant values
                        "const".hash(&mut hasher);
                        value.to_bits().hash(&mut hasher);
                    }
                    Expr::RandomVariable {
                        distribution,
                        parameters,
                        ..
                    } => {
                        // Hash random variable
                        "rv".hash(&mut hasher);
                        std::mem::discriminant(distribution).hash(&mut hasher);

                        // Track distributions
                        distributions.push(format!("{distribution:?}"));

                        // Hash parameters
                        for param in parameters {
                            param.0.hash(&mut hasher);
                        }
                    }
                    expr => {
                        // Hash operation type
                        "op".hash(&mut hasher);

                        // Hash the expression discriminant
                        std::mem::discriminant(expr).hash(&mut hasher);

                        // Track distribution operations
                        if expr.is_log_prob() {
                            distributions.push(format!("{expr:?}"));
                        }

                        // Hash input connections
                        let inputs = graph.get_inputs(node_id);
                        let mut sorted_inputs = inputs.to_vec();
                        if expr.is_commutative() {
                            sorted_inputs.sort_unstable_by_key(|id| id.0);
                        }
                        for input in sorted_inputs {
                            input.0.hash(&mut hasher);
                        }
                    }
                }
            }
        }

        // Hash output nodes based on pattern
        match &graph.pattern {
            crate::infrastructure::ir::ComputationPattern::DirectOutput { output_node } => {
                output_node.0.hash(&mut hasher);
            }
            crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                for term in log_pdf_terms {
                    term.0.hash(&mut hasher);
                }
            }
        }

        Self {
            structure_hash: hasher.finish(),
            constraints,
            distributions,
            opt_level,
            num_parameters: graph.num_parameters(),
        }
    }
}

/// Hash an operation type for signature computation.
fn hash_expr(expr: &Expr, hasher: &mut impl Hasher) {
    match expr {
        Expr::Constant(_) => "constant".hash(hasher),
        Expr::Parameter { .. } => "parameter".hash(hasher),
        Expr::RandomVariable { .. } => "random_variable".hash(hasher),

        // Unary operations
        Expr::Neg => "neg".hash(hasher),
        Expr::Exp => "exp".hash(hasher),
        Expr::Log => "log".hash(hasher),
        Expr::Sqrt => "sqrt".hash(hasher),
        Expr::Inv => "inv".hash(hasher),
        Expr::Sigmoid => "sigmoid".hash(hasher),
        Expr::Sin => "sin".hash(hasher),
        Expr::Cos => "cos".hash(hasher),
        Expr::Tan => "tan".hash(hasher),
        Expr::Sinh => "sinh".hash(hasher),
        Expr::Cosh => "cosh".hash(hasher),
        Expr::Tanh => "tanh".hash(hasher),
        Expr::LogGamma => "loggamma".hash(hasher),
        Expr::Digamma => "digamma".hash(hasher),
        Expr::Abs => "abs".hash(hasher),
        Expr::Signum => "signum".hash(hasher),
        Expr::Floor => "floor".hash(hasher),
        Expr::Ceil => "ceil".hash(hasher),
        Expr::Round => "round".hash(hasher),
        Expr::Trunc => "trunc".hash(hasher),
        Expr::Fract => "fract".hash(hasher),
        Expr::Exp2 => "exp2".hash(hasher),
        Expr::ExpM1 => "expm1".hash(hasher),
        Expr::Log2 => "log2".hash(hasher),
        Expr::Log10 => "log10".hash(hasher),
        Expr::Ln1p => "ln1p".hash(hasher),
        Expr::Cbrt => "cbrt".hash(hasher),

        // Binary operations
        Expr::Add => "add".hash(hasher),
        Expr::Sub => "sub".hash(hasher),
        Expr::Mul => "mul".hash(hasher),
        Expr::Div => "div".hash(hasher),
        Expr::Pow => "pow".hash(hasher),
        Expr::Max => "max".hash(hasher),
        Expr::Min => "min".hash(hasher),
        Expr::Atan2 => "atan2".hash(hasher),
        Expr::Copysign => "copysign".hash(hasher),

        // Ternary operations
        Expr::MulAdd => "muladd".hash(hasher),

        // Continuous distribution operations
        Expr::NormalLogPdf => "normal_pdf".hash(hasher),
        Expr::GammaLogPdf => "gamma_pdf".hash(hasher),
        Expr::BetaLogPdf => "beta_pdf".hash(hasher),
        Expr::UniformLogPdf => "uniform_pdf".hash(hasher),
        Expr::ExponentialLogPdf => "exponential_pdf".hash(hasher),
        Expr::LognormalLogPdf => "lognormal_pdf".hash(hasher),
        Expr::LaplaceLogPdf => "laplace_pdf".hash(hasher),
        Expr::CauchyLogPdf => "cauchy_pdf".hash(hasher),
        Expr::StudentTLogPdf => "studentt_pdf".hash(hasher),
        Expr::InverseGammaLogPdf => "inverse_gamma_pdf".hash(hasher),
        Expr::HalfCauchyLogPdf => "half_cauchy_pdf".hash(hasher),
        Expr::ChiSquareLogPdf => "chi_square_pdf".hash(hasher),
        Expr::LogisticLogPdf => "logistic_pdf".hash(hasher),
        Expr::WeibullLogPdf => "weibull_pdf".hash(hasher),
        Expr::FDistributionLogPdf => "f_distribution_pdf".hash(hasher),

        // Discrete distribution operations
        Expr::BernoulliLogPmf => "bernoulli_pmf".hash(hasher),
        Expr::BinomialLogPmf => "binomial_pmf".hash(hasher),
        Expr::CategoricalLogPmf => "categorical_pmf".hash(hasher),
        Expr::DiscreteUniformLogPmf => "discrete_uniform_pmf".hash(hasher),
        Expr::GeometricLogPmf => "geometric_pmf".hash(hasher),
        Expr::NegativeBinomialLogPmf => "negative_binomial_pmf".hash(hasher),
        Expr::PoissonLogPmf => "poisson_pmf".hash(hasher),
        Expr::MultinomialLogPmf => "multinomial_pmf".hash(hasher),

        // Batch operations
        Expr::NormalBatchLogPdf => "normal_batch_pdf".hash(hasher),
        Expr::GammaBatchLogPdf => "gamma_batch_pdf".hash(hasher),
        Expr::BetaBatchLogPdf => "beta_batch_pdf".hash(hasher),
        Expr::UniformBatchLogPdf => "uniform_batch_pdf".hash(hasher),
        Expr::ExponentialBatchLogPdf => "exponential_batch_pdf".hash(hasher),

        // Marginalized discrete distributions
        Expr::BetaBinomialLogPmf => "beta_binomial_pmf".hash(hasher),
        Expr::GammaPoissonMarginalLogPmf => "gamma_poisson_marginal_pmf".hash(hasher),
        Expr::BetaGeometricLogPmf => "beta_geometric_pmf".hash(hasher),
        Expr::BernoulliMarginalLogProb => "bernoulli_marginal_prob".hash(hasher),
        Expr::BinomialEnumerationMarginal => "binomial_enumeration_marginal".hash(hasher),

        // Marginalized continuous distributions
        Expr::StudentTMarginalLogPdf => "student_t_marginal_pdf".hash(hasher),

        // Special operations
        Expr::Factor => "factor".hash(hasher),

        // Batch operations
        Expr::Sum => "sum".hash(hasher),
        Expr::Product => "product".hash(hasher),
    }
}

/// Convert an operation type to a distribution kind if applicable.
/// This maps log-pdf/pmf operations to their distribution families.
fn op_to_distribution(op: &Expr) -> Option<DistributionKind> {
    match op {
        Expr::NormalLogPdf => Some(DistributionKind::Normal),
        Expr::GammaLogPdf => Some(DistributionKind::Gamma),
        Expr::BetaLogPdf => Some(DistributionKind::Beta),
        Expr::BernoulliLogPmf => Some(DistributionKind::Bernoulli),
        Expr::UniformLogPdf => Some(DistributionKind::Uniform),
        Expr::ExponentialLogPdf => Some(DistributionKind::Exponential),
        Expr::LognormalLogPdf => Some(DistributionKind::Lognormal),
        Expr::LaplaceLogPdf => Some(DistributionKind::Laplace),
        Expr::CauchyLogPdf => Some(DistributionKind::Cauchy),
        Expr::StudentTLogPdf => Some(DistributionKind::StudentT),
        Expr::InverseGammaLogPdf => Some(DistributionKind::InverseGamma),
        Expr::HalfCauchyLogPdf => Some(DistributionKind::HalfCauchy),
        Expr::ChiSquareLogPdf => Some(DistributionKind::ChiSquare),
        Expr::LogisticLogPdf => Some(DistributionKind::Logistic),
        Expr::WeibullLogPdf => Some(DistributionKind::Weibull),
        Expr::FDistributionLogPdf => Some(DistributionKind::FDistribution),
        Expr::CategoricalLogPmf => Some(DistributionKind::Categorical),
        Expr::BinomialLogPmf => Some(DistributionKind::Binomial),
        Expr::GeometricLogPmf => Some(DistributionKind::Geometric),
        Expr::DiscreteUniformLogPmf => Some(DistributionKind::DiscreteUniform),
        Expr::NegativeBinomialLogPmf => Some(DistributionKind::NegativeBinomial),
        Expr::PoissonLogPmf => Some(DistributionKind::Poisson),
        Expr::MultinomialLogPmf => Some(DistributionKind::Multinomial),
        _ => None,
    }
}

// Implement Hash for Constraint if not already done
impl Hash for Constraint {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Unconstrained => 0u8.hash(state),
            Self::Positive => 1u8.hash(state),
            Self::UnitInterval => 2u8.hash(state),
        }
    }
}

// Implement Hash for OptLevel if not already done
impl Hash for OptLevel {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Debug => 0u8.hash(state),
            Self::Balanced => 1u8.hash(state),
            Self::Maximum => 2u8.hash(state),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]

    use super::*;
    use crate::infrastructure::ir::GraphBuilder;

    #[test]
    fn test_signature_computation() {
        let mut builder = GraphBuilder::new();

        // Build a simple graph: y = x * 2
        let x = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Positive,
            },
            vec![],
        );
        let c = builder.add_expression(Expr::Constant(2.0), vec![]);
        let y = builder.add_expression(Expr::Mul, vec![x, c]);
        builder.mark_as_direct_output(y);

        let graph = builder.build().unwrap();
        let sig = ModelSignature::from_graph(&graph, OptLevel::Maximum);

        assert_eq!(sig.num_parameters, 1);
        assert_eq!(sig.constraints.len(), 1);
        assert_eq!(sig.constraints[0], Constraint::Positive);
        assert!(sig.structure_hash != 0);
    }

    #[test]
    fn test_signature_equality() {
        let mut builder1 = GraphBuilder::new();
        let x1 = builder1.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let c1 = builder1.add_expression(Expr::Constant(2.0), vec![]);
        let y1 = builder1.add_expression(Expr::Add, vec![x1, c1]);
        builder1.mark_as_direct_output(y1);
        let graph1 = builder1.build().unwrap();

        let mut builder2 = GraphBuilder::new();
        let x2 = builder2.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let c2 = builder2.add_expression(Expr::Constant(2.0), vec![]);
        let y2 = builder2.add_expression(Expr::Add, vec![x2, c2]);
        builder2.mark_as_direct_output(y2);
        let graph2 = builder2.build().unwrap();

        let sig1 = ModelSignature::from_graph(&graph1, OptLevel::Maximum);
        let sig2 = ModelSignature::from_graph(&graph2, OptLevel::Maximum);

        assert_eq!(sig1, sig2);
    }

    #[test]
    fn test_signature_inequality() {
        let mut builder1 = GraphBuilder::new();
        let x1 = builder1.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let c1 = builder1.add_expression(Expr::Constant(2.0), vec![]);
        let y1 = builder1.add_expression(Expr::Add, vec![x1, c1]);
        builder1.mark_as_direct_output(y1);
        let graph1 = builder1.build().unwrap();

        let mut builder2 = GraphBuilder::new();
        let x2 = builder2.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let c2 = builder2.add_expression(Expr::Constant(2.0), vec![]);
        let y2 = builder2.add_expression(Expr::Mul, vec![x2, c2]); // Different operation
        builder2.mark_as_direct_output(y2);
        let graph2 = builder2.build().unwrap();

        let sig1 = ModelSignature::from_graph(&graph1, OptLevel::Maximum);
        let sig2 = ModelSignature::from_graph(&graph2, OptLevel::Maximum);

        assert_ne!(sig1, sig2);
    }
}
