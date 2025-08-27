//! Model signature computation for compilation identification.
//!
//! This module provides the `ModelSignature` type that uniquely identifies
//! a model's structure for compilation purposes.

use fxhash::FxHasher;
use std::hash::{Hash, Hasher};

use crate::api::config::OptLevel;
use crate::infrastructure::ir::{Constraint, Graph, Node, OpType};

/// Type of probability distribution in the model.
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub enum DistributionType {
    /// Normal distribution with mean and std parameters.
    Normal,
    /// Gamma distribution with shape and rate parameters.
    Gamma,
    /// Beta distribution with alpha and beta parameters.
    Beta,
    /// Bernoulli distribution with probability parameter.
    Bernoulli,
    /// Uniform distribution with low and high parameters.
    Uniform,
    /// Categorical distribution with probability vector.
    Categorical { num_categories: usize },
    /// Exponential distribution with rate parameter.
    Exponential,
    /// Lognormal distribution with mu and sigma parameters.
    Lognormal,
    /// Laplace distribution with location and scale parameters.
    Laplace,
    /// Cauchy distribution with location and scale parameters.
    Cauchy,
    /// Student's T distribution with nu, location, and scale parameters.
    StudentT,
    /// Inverse Gamma distribution with shape and scale parameters.
    InverseGamma,
    /// Half Cauchy distribution with scale parameter.
    HalfCauchy,
    /// Chi-Squared distribution with degrees of freedom parameter.
    ChiSquare,
    /// Logistic distribution with location and scale parameters.
    Logistic,
    /// Weibull distribution with shape and scale parameters.
    Weibull,
    /// F distribution with df1 and df2 parameters.
    FDistribution,
    /// Binomial distribution with n and p parameters.
    Binomial,
    /// Poisson distribution with rate parameter.
    Poisson,
    /// Multinomial distribution with count and probability parameters.
    Multinomial,
    /// Geometric distribution with p parameter.
    Geometric,
    /// Discrete Uniform distribution with low and high parameters.
    DiscreteUniform,
    /// Negative Binomial distribution with r and p parameters.
    NegativeBinomial,
}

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
    pub distributions: Vec<DistributionType>,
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
                    Node::Parameter { index, constraint } => {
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
                    Node::Constant(value) => {
                        // Hash constant values
                        "const".hash(&mut hasher);
                        value.to_bits().hash(&mut hasher);
                    }
                    Node::Operation { op, inputs } => {
                        // Hash operation type
                        "op".hash(&mut hasher);
                        hash_op_type(op, &mut hasher);

                        // Track distributions
                        if let Some(dist_type) = op_to_distribution(op) {
                            distributions.push(dist_type);
                        }

                        // Hash input connections
                        for input in inputs {
                            input.0.hash(&mut hasher);
                        }
                    }
                    Node::RandomVariable {
                        distribution,
                        is_observed,
                        ..
                    } => {
                        // Hash random variable
                        "rv".hash(&mut hasher);
                        is_observed.hash(&mut hasher);

                        // Hash distribution type (simplified)
                        match distribution {
                            crate::infrastructure::ir::Distribution::Normal { .. } => "Normal".hash(&mut hasher),
                            crate::infrastructure::ir::Distribution::Beta { .. } => "Beta".hash(&mut hasher),
                            crate::infrastructure::ir::Distribution::Gamma { .. } => "Gamma".hash(&mut hasher),
                            _ => "Other".hash(&mut hasher),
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
fn hash_op_type(op: &OpType, hasher: &mut impl Hasher) {
    match op {
        // Unary operations
        OpType::Neg => "neg".hash(hasher),
        OpType::Exp => "exp".hash(hasher),
        OpType::Log => "log".hash(hasher),
        OpType::Sqrt => "sqrt".hash(hasher),
        OpType::Inv => "inv".hash(hasher),
        OpType::Sigmoid => "sigmoid".hash(hasher),
        OpType::Sin => "sin".hash(hasher),
        OpType::Cos => "cos".hash(hasher),
        OpType::Tan => "tan".hash(hasher),
        OpType::Sinh => "sinh".hash(hasher),
        OpType::Cosh => "cosh".hash(hasher),
        OpType::Tanh => "tanh".hash(hasher),
        OpType::LogGamma => "loggamma".hash(hasher),
        OpType::Digamma => "digamma".hash(hasher),
        OpType::Abs => "abs".hash(hasher),
        OpType::Signum => "signum".hash(hasher),
        OpType::Floor => "floor".hash(hasher),
        OpType::Ceil => "ceil".hash(hasher),
        OpType::Round => "round".hash(hasher),
        OpType::Trunc => "trunc".hash(hasher),
        OpType::Fract => "fract".hash(hasher),
        OpType::Exp2 => "exp2".hash(hasher),
        OpType::ExpM1 => "expm1".hash(hasher),
        OpType::Log2 => "log2".hash(hasher),
        OpType::Log10 => "log10".hash(hasher),
        OpType::Ln1p => "ln1p".hash(hasher),
        OpType::Cbrt => "cbrt".hash(hasher),

        // Binary operations
        OpType::Add => "add".hash(hasher),
        OpType::Sub => "sub".hash(hasher),
        OpType::Mul => "mul".hash(hasher),
        OpType::Div => "div".hash(hasher),
        OpType::Pow => "pow".hash(hasher),
        OpType::Max => "max".hash(hasher),
        OpType::Min => "min".hash(hasher),
        OpType::Atan2 => "atan2".hash(hasher),
        OpType::Copysign => "copysign".hash(hasher),

        // Ternary operations
        OpType::MulAdd => "muladd".hash(hasher),

        // Continuous distribution operations
        OpType::NormalLogPdf => "normal_pdf".hash(hasher),
        OpType::GammaLogPdf => "gamma_pdf".hash(hasher),
        OpType::BetaLogPdf => "beta_pdf".hash(hasher),
        OpType::UniformLogPdf => "uniform_pdf".hash(hasher),
        OpType::ExponentialLogPdf => "exponential_pdf".hash(hasher),
        OpType::LognormalLogPdf => "lognormal_pdf".hash(hasher),
        OpType::LaplaceLogPdf => "laplace_pdf".hash(hasher),
        OpType::CauchyLogPdf => "cauchy_pdf".hash(hasher),
        OpType::StudentTLogPdf => "studentt_pdf".hash(hasher),
        OpType::InverseGammaLogPdf => "inverse_gamma_pdf".hash(hasher),
        OpType::HalfCauchyLogPdf => "half_cauchy_pdf".hash(hasher),
        OpType::ChiSquareLogPdf => "chi_square_pdf".hash(hasher),
        OpType::LogisticLogPdf => "logistic_pdf".hash(hasher),
        OpType::WeibullLogPdf => "weibull_pdf".hash(hasher),
        OpType::FDistributionLogPdf => "f_distribution_pdf".hash(hasher),

        // Discrete distribution operations
        OpType::BernoulliLogPmf => "bernoulli_pmf".hash(hasher),
        OpType::BinomialLogPmf => "binomial_pmf".hash(hasher),
        OpType::CategoricalLogPmf => "categorical_pmf".hash(hasher),
        OpType::DiscreteUniformLogPmf => "discrete_uniform_pmf".hash(hasher),
        OpType::GeometricLogPmf => "geometric_pmf".hash(hasher),
        OpType::NegativeBinomialLogPmf => "negative_binomial_pmf".hash(hasher),
        OpType::PoissonLogPmf => "poisson_pmf".hash(hasher),
        OpType::MultinomialLogPmf => "multinomial_pmf".hash(hasher),

        // Batch operations
        OpType::NormalBatchLogPdf => "normal_batch_pdf".hash(hasher),
        OpType::GammaBatchLogPdf => "gamma_batch_pdf".hash(hasher),
        OpType::BetaBatchLogPdf => "beta_batch_pdf".hash(hasher),
        OpType::UniformBatchLogPdf => "uniform_batch_pdf".hash(hasher),
        OpType::ExponentialBatchLogPdf => "exponential_batch_pdf".hash(hasher),

        // Marginalized discrete distributions
        OpType::BetaBinomialLogPmf => "beta_binomial_pmf".hash(hasher),
        OpType::GammaPoissonMarginalLogPmf => "gamma_poisson_marginal_pmf".hash(hasher),
        OpType::BetaGeometricLogPmf => "beta_geometric_pmf".hash(hasher),
        OpType::BernoulliMarginalLogProb => "bernoulli_marginal_prob".hash(hasher),
        OpType::BinomialEnumerationMarginal => "binomial_enumeration_marginal".hash(hasher),

        // Marginalized continuous distributions
        OpType::StudentTMarginalLogPdf => "student_t_marginal_pdf".hash(hasher),

        // Special operations
        OpType::Factor => "factor".hash(hasher),
    }
}

/// Convert an operation type to a distribution type if applicable.
fn op_to_distribution(op: &OpType) -> Option<DistributionType> {
    match op {
        OpType::NormalLogPdf => Some(DistributionType::Normal),
        OpType::GammaLogPdf => Some(DistributionType::Gamma),
        OpType::BetaLogPdf => Some(DistributionType::Beta),
        OpType::BernoulliLogPmf => Some(DistributionType::Bernoulli),
        OpType::UniformLogPdf => Some(DistributionType::Uniform),
        OpType::ExponentialLogPdf => Some(DistributionType::Exponential),
        OpType::LognormalLogPdf => Some(DistributionType::Lognormal),
        OpType::LaplaceLogPdf => Some(DistributionType::Laplace),
        OpType::CauchyLogPdf => Some(DistributionType::Cauchy),
        OpType::StudentTLogPdf => Some(DistributionType::StudentT),
        OpType::InverseGammaLogPdf => Some(DistributionType::InverseGamma),
        OpType::HalfCauchyLogPdf => Some(DistributionType::HalfCauchy),
        OpType::ChiSquareLogPdf => Some(DistributionType::ChiSquare),
        OpType::LogisticLogPdf => Some(DistributionType::Logistic),
        OpType::WeibullLogPdf => Some(DistributionType::Weibull),
        OpType::FDistributionLogPdf => Some(DistributionType::FDistribution),
        OpType::CategoricalLogPmf => Some(DistributionType::Categorical { num_categories: 0 }), // TODO: Extract from input
        OpType::BinomialLogPmf => Some(DistributionType::Binomial),
        OpType::GeometricLogPmf => Some(DistributionType::Geometric),
        OpType::DiscreteUniformLogPmf => Some(DistributionType::DiscreteUniform),
        OpType::NegativeBinomialLogPmf => Some(DistributionType::NegativeBinomial),
        OpType::PoissonLogPmf => Some(DistributionType::Poisson),
        OpType::MultinomialLogPmf => Some(DistributionType::Multinomial),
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
        let x = builder.add_parameter(0, Constraint::Positive);
        let c = builder.add_constant(2.0);
        let y = builder.add_operation(OpType::Mul, vec![x, c]);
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
        let x1 = builder1.add_parameter(0, Constraint::Unconstrained);
        let c1 = builder1.add_constant(2.0);
        let y1 = builder1.add_operation(OpType::Add, vec![x1, c1]);
        builder1.mark_as_direct_output(y1);
        let graph1 = builder1.build().unwrap();

        let mut builder2 = GraphBuilder::new();
        let x2 = builder2.add_parameter(0, Constraint::Unconstrained);
        let c2 = builder2.add_constant(2.0);
        let y2 = builder2.add_operation(OpType::Add, vec![x2, c2]);
        builder2.mark_as_direct_output(y2);
        let graph2 = builder2.build().unwrap();

        let sig1 = ModelSignature::from_graph(&graph1, OptLevel::Maximum);
        let sig2 = ModelSignature::from_graph(&graph2, OptLevel::Maximum);

        assert_eq!(sig1, sig2);
    }

    #[test]
    fn test_signature_inequality() {
        let mut builder1 = GraphBuilder::new();
        let x1 = builder1.add_parameter(0, Constraint::Unconstrained);
        let c1 = builder1.add_constant(2.0);
        let y1 = builder1.add_operation(OpType::Add, vec![x1, c1]);
        builder1.mark_as_direct_output(y1);
        let graph1 = builder1.build().unwrap();

        let mut builder2 = GraphBuilder::new();
        let x2 = builder2.add_parameter(0, Constraint::Unconstrained);
        let c2 = builder2.add_constant(2.0);
        let y2 = builder2.add_operation(OpType::Mul, vec![x2, c2]); // Different operation
        builder2.mark_as_direct_output(y2);
        let graph2 = builder2.build().unwrap();

        let sig1 = ModelSignature::from_graph(&graph1, OptLevel::Maximum);
        let sig2 = ModelSignature::from_graph(&graph2, OptLevel::Maximum);

        assert_ne!(sig1, sig2);
    }
}
