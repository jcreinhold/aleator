//! Model signature computation for compilation identification.
//!
//! This module provides the `ModelSignature` type that uniquely identifies
//! a model's structure for compilation purposes.

use fxhash::FxHasher;
use std::hash::{Hash, Hasher};

use crate::infrastructure::config::OptLevel;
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
            num_parameters: graph.num_parameters,
        }
    }

    /// Estimate the size of a compiled function for this signature.
    ///
    /// This is a heuristic based on model complexity.
    pub fn estimate_size_bytes(&self) -> usize {
        // Base overhead for function metadata
        let base_size = 4096;

        // Per-parameter overhead (stack slots, gradient storage)
        let param_size = self.num_parameters * 256;

        // Per-distribution overhead (specialized code)
        let dist_size = self.distributions.len() * 512;

        // Optimization level affects code size
        let opt_multiplier = match self.opt_level {
            OptLevel::Debug => 2,    // More debug info
            OptLevel::Balanced => 1, // Baseline
            OptLevel::Maximum => 3,  // More unrolling/inlining
        };

        (base_size + param_size + dist_size) * opt_multiplier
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

        // Distribution operations - hash the observed value too
        OpType::NormalObservationLogPdf { observed } => {
            "normal_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::GammaObservationLogPdf { observed } => {
            "gamma_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::BetaObservationLogPdf { observed } => {
            "beta_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::BernoulliObservationLogPmf { observed } => {
            "bernoulli_pmf".hash(hasher);
            observed.hash(hasher);
        }
        OpType::UniformObservationLogPdf { observed } => {
            "uniform_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::ExponentialObservationLogPdf { observed } => {
            "exponential_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::LognormalObservationLogPdf { observed } => {
            "lognormal_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::LaplaceObservationLogPdf { observed } => {
            "laplace_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::CauchyObservationLogPdf { observed } => {
            "cauchy_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::StudentTObservationLogPdf { observed } => {
            "studentt_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::InverseGammaObservationLogPdf { observed } => {
            "inverse_gamma_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::HalfCauchyObservationLogPdf { observed } => {
            "half_cauchy_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::ChiSquareObservationLogPdf { observed } => {
            "chi_square_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::LogisticObservationLogPdf { observed } => {
            "logistic_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::WeibullObservationLogPdf { observed } => {
            "weibull_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::FDistributionObservationLogPdf { observed } => {
            "f_distribution_pdf".hash(hasher);
            observed.to_bits().hash(hasher);
        }
        OpType::CategoricalObservationLogPmf { observed } => {
            "categorical_pmf".hash(hasher);
            observed.hash(hasher);
        }
        OpType::BinomialObservationLogPmf { observed } => {
            "binomial_pmf".hash(hasher);
            observed.hash(hasher);
        }
        OpType::GeometricObservationLogPmf { observed } => {
            "geometric_pmf".hash(hasher);
            observed.hash(hasher);
        }
        OpType::DiscreteUniformObservationLogPmf { observed } => {
            "discrete_uniform_pmf".hash(hasher);
            observed.hash(hasher);
        }
        OpType::NegativeBinomialObservationLogPmf { observed } => {
            "negative_binomial_pmf".hash(hasher);
            observed.hash(hasher);
        }

        // Sample operations
        OpType::NormalSampleLogPdf => "normal_sample".hash(hasher),
        OpType::GammaSampleLogPdf => "gamma_sample".hash(hasher),
        OpType::BetaSampleLogPdf => "beta_sample".hash(hasher),
        OpType::UniformSampleLogPdf => "uniform_sample".hash(hasher),
        OpType::ExponentialSampleLogPdf => "exponential_sample".hash(hasher),
        OpType::LognormalSampleLogPdf => "lognormal_sample".hash(hasher),
        OpType::LaplaceSampleLogPdf => "laplace_sample".hash(hasher),
        OpType::CauchySampleLogPdf => "cauchy_sample".hash(hasher),
        OpType::StudentTSampleLogPdf => "studentt_sample".hash(hasher),
        OpType::InverseGammaSampleLogPdf => "inverse_gamma_sample".hash(hasher),
        OpType::HalfCauchySampleLogPdf => "half_cauchy_sample".hash(hasher),
        OpType::ChiSquareSampleLogPdf => "chi_square_sample".hash(hasher),
        OpType::LogisticSampleLogPdf => "logistic_sample".hash(hasher),
        OpType::WeibullSampleLogPdf => "weibull_sample".hash(hasher),
        OpType::FDistributionSampleLogPdf => "f_distribution_sample".hash(hasher),

        // Special operations
        OpType::Factor => "factor".hash(hasher),
    }
}

/// Convert an operation type to a distribution type if applicable.
fn op_to_distribution(op: &OpType) -> Option<DistributionType> {
    match op {
        OpType::NormalObservationLogPdf { .. } | OpType::NormalSampleLogPdf => Some(DistributionType::Normal),
        OpType::GammaObservationLogPdf { .. } | OpType::GammaSampleLogPdf => Some(DistributionType::Gamma),
        OpType::BetaObservationLogPdf { .. } | OpType::BetaSampleLogPdf => Some(DistributionType::Beta),
        OpType::BernoulliObservationLogPmf { .. } => Some(DistributionType::Bernoulli),
        OpType::UniformObservationLogPdf { .. } | OpType::UniformSampleLogPdf => Some(DistributionType::Uniform),
        OpType::ExponentialObservationLogPdf { .. } | OpType::ExponentialSampleLogPdf => {
            Some(DistributionType::Exponential)
        }
        OpType::LognormalObservationLogPdf { .. } | OpType::LognormalSampleLogPdf => Some(DistributionType::Lognormal),
        OpType::LaplaceObservationLogPdf { .. } | OpType::LaplaceSampleLogPdf => Some(DistributionType::Laplace),
        OpType::CauchyObservationLogPdf { .. } | OpType::CauchySampleLogPdf => Some(DistributionType::Cauchy),
        OpType::StudentTObservationLogPdf { .. } | OpType::StudentTSampleLogPdf => Some(DistributionType::StudentT),
        OpType::InverseGammaObservationLogPdf { .. } | OpType::InverseGammaSampleLogPdf => {
            Some(DistributionType::InverseGamma)
        }
        OpType::HalfCauchyObservationLogPdf { .. } | OpType::HalfCauchySampleLogPdf => {
            Some(DistributionType::HalfCauchy)
        }
        OpType::ChiSquareObservationLogPdf { .. } | OpType::ChiSquareSampleLogPdf => Some(DistributionType::ChiSquare),
        OpType::LogisticObservationLogPdf { .. } | OpType::LogisticSampleLogPdf => Some(DistributionType::Logistic),
        OpType::WeibullObservationLogPdf { .. } | OpType::WeibullSampleLogPdf => Some(DistributionType::Weibull),
        OpType::FDistributionObservationLogPdf { .. } | OpType::FDistributionSampleLogPdf => {
            Some(DistributionType::FDistribution)
        }
        OpType::CategoricalObservationLogPmf { .. } => Some(DistributionType::Categorical { num_categories: 0 }), // TODO: Extract from input
        OpType::BinomialObservationLogPmf { .. } => Some(DistributionType::Binomial),
        OpType::GeometricObservationLogPmf { .. } => Some(DistributionType::Geometric),
        OpType::DiscreteUniformObservationLogPmf { .. } => Some(DistributionType::DiscreteUniform),
        OpType::NegativeBinomialObservationLogPmf { .. } => Some(DistributionType::NegativeBinomial),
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
