//! Unified expression type for the computation graph.
//!
//! This module provides a single, unified expression type that represents
//! all nodes in the computation graph. Following "Simple Made Easy", we've
//! eliminated the artificial distinction between nodes and expressions -
//! every node IS an expression that evaluates to a value.

use super::{Constraint, NodeId};
use crate::infrastructure::distributions::DistributionKind;

/// A computation graph expression.
///
/// This is the fundamental building block of the IR. Every node in the graph
/// is an expression that can be evaluated to produce a value. By unifying
/// Node and Expr into a single type, we achieve:
/// - Conceptual clarity: one concept = one type
/// - Exhaustive matching: compiler enforces handling all cases
/// - Better performance: direct enum matching without nesting
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    // ===== Leaf Expressions (no inputs) =====
    /// Constant value.
    Constant(f64),

    /// Model parameter.
    Parameter {
        /// Index in the parameter vector.
        index: usize,
        /// Constraint applied to this parameter.
        constraint: Constraint,
    },

    // ===== Unary Mathematical Operations =====
    /// Negation: -x
    Neg,
    /// Absolute value: |x|
    Abs,
    /// Sign function: signum(x) ∈ {-1, 0, 1}
    Signum,
    /// Reciprocal: 1/x
    Inv,

    // Exponential and logarithmic
    /// Natural exponential: e^x
    Exp,
    /// Base-2 exponential: 2^x
    Exp2,
    /// Exponential minus 1: e^x - 1 (stable for small x)
    ExpM1,
    /// Natural logarithm: ln(x)
    Log,
    /// Base-2 logarithm: log₂(x)
    Log2,
    /// Base-10 logarithm: log₁₀(x)
    Log10,
    /// Natural log of 1 plus x: ln(1 + x) (stable for small x)
    Ln1p,

    // Roots
    /// Square root: √x
    Sqrt,
    /// Cube root: ∛x
    Cbrt,

    // Trigonometric
    /// Sine: sin(x)
    Sin,
    /// Cosine: cos(x)
    Cos,
    /// Tangent: tan(x)
    Tan,

    // Hyperbolic
    /// Hyperbolic sine: sinh(x)
    Sinh,
    /// Hyperbolic cosine: cosh(x)
    Cosh,
    /// Hyperbolic tangent: tanh(x)
    Tanh,

    // Rounding
    /// Floor: ⌊x⌋
    Floor,
    /// Ceiling: ⌈x⌉
    Ceil,
    /// Round to nearest integer
    Round,
    /// Truncate toward zero
    Trunc,
    /// Fractional part: x - floor(x)
    Fract,

    // Special functions
    /// Log gamma: ln(Γ(x))
    LogGamma,
    /// Sigmoid: 1/(1 + e^(-x))
    Sigmoid,
    /// Digamma: ψ(x) = d/dx ln(Γ(x))
    Digamma,

    // ===== Binary Mathematical Operations =====
    /// Addition: x + y
    Add,
    /// Subtraction: x - y
    Sub,
    /// Multiplication: x * y
    Mul,
    /// Division: x / y
    Div,
    /// Power: x^y
    Pow,
    /// Maximum: max(x, y)
    Max,
    /// Minimum: min(x, y)
    Min,
    /// Two-argument arctangent: atan2(y, x)
    Atan2,
    /// Copy sign: copysign(x, y) returns |x| * sign(y)
    Copysign,

    // ===== Ternary Mathematical Operations =====
    /// Fused multiply-add: x * y + z
    MulAdd,

    // ===== Continuous Distribution Log-PDFs =====
    /// Normal distribution: inputs = [x, mean, std]
    NormalLogPdf,
    /// Gamma distribution: inputs = [x, shape, rate]
    GammaLogPdf,
    /// Beta distribution: inputs = [x, alpha, beta]
    BetaLogPdf,
    /// Exponential distribution: inputs = [x, rate]
    ExponentialLogPdf,
    /// Uniform distribution: inputs = [x, low, high]
    UniformLogPdf,
    /// Student's t-distribution: inputs = [x, df, location, scale]
    StudentTLogPdf,
    /// Log-normal distribution: inputs = [x, mu, sigma]
    LognormalLogPdf,
    /// Laplace distribution: inputs = [x, location, scale]
    LaplaceLogPdf,
    /// Cauchy distribution: inputs = [x, location, scale]
    CauchyLogPdf,
    /// Half-Cauchy distribution: inputs = [x, scale]
    HalfCauchyLogPdf,
    /// Chi-squared distribution: inputs = [x, df]
    ChiSquareLogPdf,
    /// F-distribution: inputs = [x, df1, df2]
    FDistributionLogPdf,
    /// Inverse Gamma distribution: inputs = [x, shape, scale]
    InverseGammaLogPdf,
    /// Logistic distribution: inputs = [x, location, scale]
    LogisticLogPdf,
    /// Weibull distribution: inputs = [x, shape, scale]
    WeibullLogPdf,

    // ===== Discrete Distribution Log-PMFs =====
    /// Bernoulli distribution: inputs = [x, p]
    BernoulliLogPmf,
    /// Binomial distribution: inputs = [x, n, p]
    BinomialLogPmf,
    /// Poisson distribution: inputs = [x, lambda]
    PoissonLogPmf,
    /// Categorical distribution: inputs = [x, p1, p2, ...]
    CategoricalLogPmf,
    /// Discrete uniform distribution: inputs = [x, low, high]
    DiscreteUniformLogPmf,
    /// Geometric distribution: inputs = [x, p]
    GeometricLogPmf,
    /// Multinomial distribution: inputs = [x1, x2, ..., n, p1, p2, ...]
    MultinomialLogPmf,
    /// Negative binomial distribution: inputs = [x, r, p]
    NegativeBinomialLogPmf,

    // ===== Batch Operations =====
    /// Batch Normal log-pdf: inputs = [values..., mean, std]
    NormalBatchLogPdf,
    /// Batch Gamma log-pdf: inputs = [values..., shape, rate]
    GammaBatchLogPdf,
    /// Batch Beta log-pdf: inputs = [values..., alpha, beta]
    BetaBatchLogPdf,
    /// Batch Uniform log-pdf: inputs = [values..., low, high]
    UniformBatchLogPdf,
    /// Batch Exponential log-pdf: inputs = [values..., rate]
    ExponentialBatchLogPdf,

    // ===== Marginalized Distributions =====
    /// Beta-Binomial: inputs = [x, alpha, beta, n]
    BetaBinomialLogPmf,
    /// Gamma-Poisson (Negative Binomial): inputs = [x, alpha, beta]
    GammaPoissonMarginalLogPmf,
    /// Beta-Geometric: inputs = [x, alpha, beta]
    BetaGeometricLogPmf,
    /// Marginalized Bernoulli: inputs = [p]
    BernoulliMarginalLogProb,
    /// Binomial enumeration: inputs = [n, p]
    BinomialEnumerationMarginal,
    /// Student-t from marginalized Normal: inputs = [x, df, loc, scale_squared]
    StudentTMarginalLogPdf,

    // ===== Special Operations =====
    /// Direct log probability contribution.
    /// Adds its input value directly to the total log probability.
    Factor,

    // ===== Random Variables =====
    /// Random variable with a probability distribution.
    RandomVariable {
        /// Distribution family.
        distribution: DistributionKind,
        /// Distribution parameters as node IDs.
        parameters: Vec<NodeId>,
        /// Whether this variable has observed data.
        is_observed: bool,
        /// The observed value, if any.
        observed_value: Option<f64>,
    },
}

impl Expr {
    /// Get the expected number of inputs for this expression.
    ///
    /// Returns 0 for leaf nodes (constants, parameters).
    /// Returns the expected arity for operations.
    /// Returns 0 for batch operations (variable arity).
    pub fn expected_inputs(&self) -> usize {
        use Expr::*;
        match self {
            // Leaf nodes
            Constant(_) | Parameter { .. } => 0,

            // Unary operations
            Neg | Abs | Signum | Inv | Exp | Exp2 | ExpM1 | Log | Log2 | Log10 | Ln1p | Sqrt | Cbrt | Sin | Cos
            | Tan | Sinh | Cosh | Tanh | Floor | Ceil | Round | Trunc | Fract | LogGamma | Sigmoid | Digamma => 1,

            // Binary operations
            Add | Sub | Mul | Div | Pow | Max | Min | Atan2 | Copysign => 2,

            // Ternary operations
            MulAdd => 3,

            // Continuous distributions
            NormalLogPdf | GammaLogPdf | BetaLogPdf | UniformLogPdf | LognormalLogPdf | LaplaceLogPdf
            | CauchyLogPdf | InverseGammaLogPdf | LogisticLogPdf | WeibullLogPdf | FDistributionLogPdf => 3,

            ExponentialLogPdf | HalfCauchyLogPdf | ChiSquareLogPdf => 2,
            StudentTLogPdf => 4,

            // Discrete distributions
            BernoulliLogPmf | GeometricLogPmf | PoissonLogPmf => 2,
            BinomialLogPmf | DiscreteUniformLogPmf | NegativeBinomialLogPmf => 3,
            CategoricalLogPmf | MultinomialLogPmf => 0, // Variable arity

            // Batch operations (variable arity)
            NormalBatchLogPdf | GammaBatchLogPdf | BetaBatchLogPdf | UniformBatchLogPdf | ExponentialBatchLogPdf => 0,

            // Marginalized distributions
            BetaBinomialLogPmf => 4,
            GammaPoissonMarginalLogPmf | BetaGeometricLogPmf => 3,
            BernoulliMarginalLogProb => 1,
            BinomialEnumerationMarginal => 2,
            StudentTMarginalLogPdf => 4,

            // Special operations
            Factor => 1,

            // Random variables handle inputs via parameters field
            RandomVariable { parameters, .. } => parameters.len(),
        }
    }

    /// Check if this is a leaf expression (no inputs).
    pub fn is_leaf(&self) -> bool {
        matches!(self, Expr::Constant(_) | Expr::Parameter { .. })
    }

    /// Check if this is a deterministic operation.
    pub fn is_deterministic(&self) -> bool {
        !matches!(self, Expr::RandomVariable { .. })
    }

    /// Check if this is a commutative binary operation.
    pub fn is_commutative(&self) -> bool {
        matches!(self, Expr::Add | Expr::Mul | Expr::Max | Expr::Min)
    }

    /// Check if this is an associative operation.
    pub fn is_associative(&self) -> bool {
        matches!(self, Expr::Add | Expr::Mul | Expr::Max | Expr::Min)
    }

    /// Check if this is a distribution log-density/mass operation.
    pub fn is_log_prob(&self) -> bool {
        use Expr::*;
        matches!(
            self,
            NormalLogPdf
                | GammaLogPdf
                | BetaLogPdf
                | ExponentialLogPdf
                | UniformLogPdf
                | StudentTLogPdf
                | LognormalLogPdf
                | LaplaceLogPdf
                | CauchyLogPdf
                | HalfCauchyLogPdf
                | ChiSquareLogPdf
                | FDistributionLogPdf
                | InverseGammaLogPdf
                | LogisticLogPdf
                | WeibullLogPdf
                | BernoulliLogPmf
                | BinomialLogPmf
                | PoissonLogPmf
                | CategoricalLogPmf
                | DiscreteUniformLogPmf
                | GeometricLogPmf
                | MultinomialLogPmf
                | NegativeBinomialLogPmf
                | NormalBatchLogPdf
                | GammaBatchLogPdf
                | BetaBatchLogPdf
                | UniformBatchLogPdf
                | ExponentialBatchLogPdf
                | BetaBinomialLogPmf
                | GammaPoissonMarginalLogPmf
                | BetaGeometricLogPmf
                | BernoulliMarginalLogProb
                | BinomialEnumerationMarginal
                | StudentTMarginalLogPdf
        )
    }

    /// Convert Expr to OpType for backward compatibility with domain checks.
    /// Returns None for expressions that don't have a direct OpType mapping.
    pub fn to_op_type(&self) -> Option<super::OpType> {
        use super::OpType;
        use Expr::*;

        Some(match self {
            // Unary operations
            Neg => OpType::Neg,
            Exp => OpType::Exp,
            Log => OpType::Log,
            Sqrt => OpType::Sqrt,
            Inv => OpType::Inv,
            Exp2 => OpType::Exp2,
            ExpM1 => OpType::ExpM1,
            Log2 => OpType::Log2,
            Log10 => OpType::Log10,
            Ln1p => OpType::Ln1p,
            Cbrt => OpType::Cbrt,
            Signum => OpType::Signum,
            Sin => OpType::Sin,
            Cos => OpType::Cos,
            Tan => OpType::Tan,
            Sinh => OpType::Sinh,
            Cosh => OpType::Cosh,
            Tanh => OpType::Tanh,
            Floor => OpType::Floor,
            Ceil => OpType::Ceil,
            Round => OpType::Round,
            Trunc => OpType::Trunc,
            Fract => OpType::Fract,
            LogGamma => OpType::LogGamma,
            Sigmoid => OpType::Sigmoid,
            Digamma => OpType::Digamma,
            Abs => OpType::Abs,

            // Binary operations
            Add => OpType::Add,
            Sub => OpType::Sub,
            Mul => OpType::Mul,
            Div => OpType::Div,
            Pow => OpType::Pow,
            Max => OpType::Max,
            Min => OpType::Min,
            Atan2 => OpType::Atan2,
            Copysign => OpType::Copysign,

            // Ternary operations
            MulAdd => OpType::MulAdd,

            // Distribution operations
            NormalLogPdf => OpType::NormalLogPdf,
            GammaLogPdf => OpType::GammaLogPdf,
            BetaLogPdf => OpType::BetaLogPdf,
            ExponentialLogPdf => OpType::ExponentialLogPdf,
            UniformLogPdf => OpType::UniformLogPdf,
            StudentTLogPdf => OpType::StudentTLogPdf,
            LognormalLogPdf => OpType::LognormalLogPdf,
            LaplaceLogPdf => OpType::LaplaceLogPdf,
            CauchyLogPdf => OpType::CauchyLogPdf,
            HalfCauchyLogPdf => OpType::HalfCauchyLogPdf,
            ChiSquareLogPdf => OpType::ChiSquareLogPdf,
            InverseGammaLogPdf => OpType::InverseGammaLogPdf,
            LogisticLogPdf => OpType::LogisticLogPdf,
            WeibullLogPdf => OpType::WeibullLogPdf,
            BernoulliLogPmf => OpType::BernoulliLogPmf,
            BinomialLogPmf => OpType::BinomialLogPmf,
            PoissonLogPmf => OpType::PoissonLogPmf,
            GeometricLogPmf => OpType::GeometricLogPmf,
            CategoricalLogPmf => OpType::CategoricalLogPmf,

            // No direct mapping for these
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exhaustive_expr_matching() {
        // This test ensures we handle ALL expression variants.
        // If we add a new variant, the compiler will force us to handle it!
        fn classify_expr(expr: &Expr) -> &'static str {
            use Expr::*;
            match expr {
                // Leaf nodes
                Constant(_) => "constant",
                Parameter { .. } => "parameter",

                // Unary math
                Neg => "negation",
                Abs => "absolute",
                Signum => "sign",
                Inv => "reciprocal",
                Exp => "exponential",
                Exp2 => "exp2",
                ExpM1 => "expm1",
                Log => "logarithm",
                Log2 => "log2",
                Log10 => "log10",
                Ln1p => "ln1p",
                Sqrt => "sqrt",
                Cbrt => "cbrt",
                Sin => "sine",
                Cos => "cosine",
                Tan => "tangent",
                Sinh => "sinh",
                Cosh => "cosh",
                Tanh => "tanh",
                Floor => "floor",
                Ceil => "ceil",
                Round => "round",
                Trunc => "truncate",
                Fract => "fractional",
                LogGamma => "log_gamma",
                Sigmoid => "sigmoid",
                Digamma => "digamma",

                // Binary math
                Add => "addition",
                Sub => "subtraction",
                Mul => "multiplication",
                Div => "division",
                Pow => "power",
                Max => "maximum",
                Min => "minimum",
                Atan2 => "atan2",
                Copysign => "copysign",

                // Ternary math
                MulAdd => "fma",

                // Continuous distributions
                NormalLogPdf => "normal_pdf",
                GammaLogPdf => "gamma_pdf",
                BetaLogPdf => "beta_pdf",
                ExponentialLogPdf => "exponential_pdf",
                UniformLogPdf => "uniform_pdf",
                StudentTLogPdf => "student_t_pdf",
                LognormalLogPdf => "lognormal_pdf",
                LaplaceLogPdf => "laplace_pdf",
                CauchyLogPdf => "cauchy_pdf",
                HalfCauchyLogPdf => "half_cauchy_pdf",
                ChiSquareLogPdf => "chi_square_pdf",
                FDistributionLogPdf => "f_distribution_pdf",
                InverseGammaLogPdf => "inverse_gamma_pdf",
                LogisticLogPdf => "logistic_pdf",
                WeibullLogPdf => "weibull_pdf",

                // Discrete distributions
                BernoulliLogPmf => "bernoulli_pmf",
                BinomialLogPmf => "binomial_pmf",
                PoissonLogPmf => "poisson_pmf",
                CategoricalLogPmf => "categorical_pmf",
                DiscreteUniformLogPmf => "discrete_uniform_pmf",
                GeometricLogPmf => "geometric_pmf",
                MultinomialLogPmf => "multinomial_pmf",
                NegativeBinomialLogPmf => "negative_binomial_pmf",

                // Batch operations
                NormalBatchLogPdf => "normal_batch",
                GammaBatchLogPdf => "gamma_batch",
                BetaBatchLogPdf => "beta_batch",
                UniformBatchLogPdf => "uniform_batch",
                ExponentialBatchLogPdf => "exponential_batch",

                // Marginalized
                BetaBinomialLogPmf => "beta_binomial",
                GammaPoissonMarginalLogPmf => "gamma_poisson",
                BetaGeometricLogPmf => "beta_geometric",
                BernoulliMarginalLogProb => "bernoulli_marginal",
                BinomialEnumerationMarginal => "binomial_enumeration",
                StudentTMarginalLogPdf => "student_t_marginal",

                // Special
                Factor => "factor",
                RandomVariable { .. } => "random_variable",
                // NO WILDCARD! Compiler enforces exhaustiveness.
            }
        }

        assert_eq!(classify_expr(&Expr::Add), "addition");
        assert_eq!(classify_expr(&Expr::Constant(1.0)), "constant");
    }

    #[test]
    fn test_expected_inputs() {
        assert_eq!(Expr::Constant(1.0).expected_inputs(), 0);
        assert_eq!(Expr::Add.expected_inputs(), 2);
        assert_eq!(Expr::Neg.expected_inputs(), 1);
        assert_eq!(Expr::MulAdd.expected_inputs(), 3);
        assert_eq!(Expr::NormalLogPdf.expected_inputs(), 3);
    }
}
