//! Core types for the intermediate representation.
//!
//! This module defines the fundamental types used throughout the IR,
//! including node identifiers, constraints, operations, and distributions.

use std::fmt;

/// Unique identifier for nodes in the computation graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Node({})", self.0)
    }
}

/// Constraint types for parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Constraint {
    /// No constraint - parameter lives in ℝ
    Unconstrained,
    /// Positive constraint - parameter lives in (0, ∞)
    /// Applied via exp transform: τ = exp(u)
    Positive,
    /// Unit interval constraint - parameter lives in (0, 1)
    /// Applied via sigmoid transform: p = 1/(1 + exp(-u))
    UnitInterval,
}

/// Operation types in the computation graph.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OpType {
    // Unary operations
    /// Negation: -x
    Neg,
    /// Exponential: exp(x)
    Exp,
    /// Natural logarithm: log(x)
    Log,
    /// Square root: sqrt(x)
    Sqrt,
    /// Reciprocal: 1/x
    Inv,
    /// Base-2 exponential: 2^x
    Exp2,
    /// Exponential minus 1: exp(x) - 1 (numerically stable for small x)
    ExpM1,
    /// Base-2 logarithm: log₂(x)
    Log2,
    /// Base-10 logarithm: log₁₀(x)
    Log10,
    /// Natural logarithm of 1 plus x: ln(1 + x) (numerically stable for small x)
    Ln1p,
    /// Cube root: ∛x
    Cbrt,
    /// Sign function: signum(x) = -1, 0, or 1
    Signum,
    /// Sine: sin(x)
    Sin,
    /// Cosine: cos(x)
    Cos,
    /// Tangent: tan(x)
    Tan,
    /// Hyperbolic sine: sinh(x)
    Sinh,
    /// Hyperbolic cosine: cosh(x)
    Cosh,
    /// Hyperbolic tangent: tanh(x)
    Tanh,
    /// Floor: ⌊x⌋
    Floor,
    /// Ceiling: ⌈x⌉
    Ceil,
    /// Round to nearest: round(x)
    Round,
    /// Truncate: trunc(x)
    Trunc,
    /// Fractional part: fract(x)
    Fract,
    /// Log gamma function: ln(Γ(x))
    LogGamma,
    /// Sigmoid: 1/(1 + exp(-x))
    Sigmoid,
    /// Digamma: ψ(x) = d/dx ln(Γ(x))
    Digamma,

    // Binary operations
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
    /// Arctangent of y/x: atan2(y, x)
    Atan2,
    /// Copy sign: copysign(x, y) returns x with sign of y
    Copysign,

    // Ternary operations
    /// Fused multiply-add: x * y + z
    MulAdd,

    // Additional operations
    /// Absolute value: |x|
    Abs,

    // Continuous distribution log-pdfs
    /// Beta distribution log-pdf: inputs = [x, alpha, beta]
    BetaLogPdf,
    /// Cauchy distribution log-pdf: inputs = [x, location, scale]
    CauchyLogPdf,
    /// Chi-Squared distribution log-pdf: inputs = [x, df]
    ChiSquareLogPdf,
    /// Exponential distribution log-pdf: inputs = [x, rate]
    ExponentialLogPdf,
    /// F distribution log-pdf: inputs = [x, df1, df2]
    FDistributionLogPdf,
    /// Gamma distribution log-pdf: inputs = [x, shape, rate]
    GammaLogPdf,
    /// Half Cauchy distribution log-pdf: inputs = [x, scale]
    HalfCauchyLogPdf,
    /// Inverse Gamma distribution log-pdf: inputs = [x, shape, scale]
    InverseGammaLogPdf,
    /// Laplace distribution log-pdf: inputs = [x, location, scale]
    LaplaceLogPdf,
    /// Logistic distribution log-pdf: inputs = [x, location, scale]
    LogisticLogPdf,
    /// Lognormal distribution log-pdf: inputs = [x, mu, sigma]
    LognormalLogPdf,
    /// Normal distribution log-pdf: inputs = [x, mean, std]
    NormalLogPdf,
    /// Student's T distribution log-pdf: inputs = [x, df, location, scale]
    StudentTLogPdf,
    /// Uniform distribution log-pdf: inputs = [x, low, high]
    UniformLogPdf,
    /// Weibull distribution log-pdf: inputs = [x, shape, scale]
    WeibullLogPdf,

    // Discrete distribution log-pmfs
    /// Bernoulli distribution log-pmf: inputs = [x, p]
    BernoulliLogPmf,
    /// Binomial distribution log-pmf: inputs = [x, n, p]
    BinomialLogPmf,
    /// Categorical distribution log-pmf: inputs = [x, p1, p2, ...]
    CategoricalLogPmf,
    /// Discrete Uniform distribution log-pmf: inputs = [x, low, high]
    DiscreteUniformLogPmf,
    /// Geometric distribution log-pmf: inputs = [x, p]
    GeometricLogPmf,
    /// Multinomial distribution log-pmf: inputs = [x1, x2, ..., n, p1, p2, ...]
    /// Note: simplified for now; full multinomial needs vector handling
    #[allow(dead_code)] // Needs additional data structures for vector handling
    MultinomialLogPmf,
    /// Negative Binomial distribution log-pmf: inputs = [x, r, p]
    NegativeBinomialLogPmf,
    /// Poisson distribution log-pmf: inputs = [x, lambda]
    PoissonLogPmf,

    // Batch operations using sufficient statistics
    /// Batch Normal distribution log-pdf: inputs = [x1, x2, ..., xn, mean, std]
    /// Uses sufficient statistics (n, Σx, Σx²) for O(1) computation
    NormalBatchLogPdf,
    /// Batch Gamma distribution log-pdf: inputs = [x1, x2, ..., xn, shape, rate]
    /// Uses sufficient statistics (n, Σx, Σlog(x)) for O(1) computation
    GammaBatchLogPdf,
    /// Batch Beta distribution log-pdf: inputs = [x1, x2, ..., xn, alpha, beta]
    /// Uses sufficient statistics (n, Σlog(x), Σlog(1-x)) for O(1) computation
    BetaBatchLogPdf,
    /// Batch Uniform distribution log-pdf: inputs = [x1, x2, ..., xn, low, high]
    /// Uses sufficient statistics (n, min, max) for O(1) computation
    UniformBatchLogPdf,
    /// Batch Exponential distribution log-pdf: inputs = [x1, x2, ..., xn, rate]
    /// Uses sufficient statistics (n, Σx) for O(1) computation
    ExponentialBatchLogPdf,

    // Marginalized discrete distributions (analytical conjugate pairs)
    /// Beta-Binomial marginalized distribution log-pmf: inputs = [x, alpha, beta, n]
    /// Result of marginalizing p ~ Beta(alpha, beta) from Binomial(x | n, p)
    BetaBinomialLogPmf,
    /// Gamma-Poisson marginalized distribution log-pmf: inputs = [x, alpha, beta]
    /// Result of marginalizing λ ~ Gamma(alpha, beta) from Poisson(x | λ)
    /// Mathematically equivalent to NegativeBinomial(x | alpha, beta/(1+beta))
    GammaPoissonMarginalLogPmf,
    /// Beta-Geometric marginalized distribution log-pmf: inputs = [x, alpha, beta]
    /// Result of marginalizing p ~ Beta(alpha, beta) from Geometric(x | p)
    BetaGeometricLogPmf,
    /// Bernoulli marginalized log probability: inputs = [p]
    /// Result of marginalizing x ~ Bernoulli(p) - returns log(1) = 0
    /// Used as placeholder for marginalized Bernoulli terms
    BernoulliMarginalLogProb,
    /// Binomial enumeration-based marginalization: inputs = [n, p]
    /// Result of marginalizing x ~ Binomial(n, p) via enumeration for small n
    /// Computes log(sum_{x=0}^n P(x|n,p)) = log(1) = 0 since probabilities sum to 1
    BinomialEnumerationMarginal,

    // Marginalized continuous distributions (analytical conjugate pairs)
    /// Student-t marginalized distribution log-pdf: inputs = [x, df, loc, `scale_squared`]
    /// Result of marginalizing σ² ~ InverseGamma(α, β) from Normal(x | μ, σ²)
    /// This produces a Student-t(x | df=2α, loc=μ, scale=√(β/α))
    StudentTMarginalLogPdf,

    // Factor operations
    /// Factor: Direct log probability contribution
    /// This operation adds its input value directly to the total log probability
    /// without any associated distribution. Used for custom likelihoods and potentials.
    Factor,
}

impl OpType {
    /// Get the number of inputs this operation expects.
    pub fn num_inputs(&self) -> usize {
        #[allow(clippy::match_same_arms)]
        match self {
            // Unary operations (1 input)
            Self::Neg
            | Self::Exp
            | Self::Exp2
            | Self::ExpM1
            | Self::Log
            | Self::Log2
            | Self::Log10
            | Self::Ln1p
            | Self::Sqrt
            | Self::Cbrt
            | Self::Inv
            | Self::Signum
            | Self::Sin
            | Self::Cos
            | Self::Tan
            | Self::Sinh
            | Self::Cosh
            | Self::Tanh
            | Self::Floor
            | Self::Ceil
            | Self::Round
            | Self::Trunc
            | Self::Fract
            | Self::LogGamma
            | Self::Sigmoid
            | Self::Digamma
            | Self::Abs
            | Self::Factor => 1,

            // Binary operations (2 inputs)
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Pow
            | Self::Max
            | Self::Min
            | Self::Atan2
            | Self::Copysign => 2,

            // Ternary operations (3 inputs)
            Self::MulAdd => 3,

            // Continuous distribution operations
            Self::NormalLogPdf => 3,        // x, mean, std
            Self::GammaLogPdf => 3,         // x, shape, rate
            Self::BetaLogPdf => 3,          // x, alpha, beta
            Self::UniformLogPdf => 3,       // x, low, high
            Self::LognormalLogPdf => 3,     // x, mu, sigma
            Self::LaplaceLogPdf => 3,       // x, location, scale
            Self::CauchyLogPdf => 3,        // x, location, scale
            Self::InverseGammaLogPdf => 3,  // x, shape, scale
            Self::LogisticLogPdf => 3,      // x, location, scale
            Self::WeibullLogPdf => 3,       // x, shape, scale
            Self::FDistributionLogPdf => 3, // x, df1, df2
            Self::ExponentialLogPdf => 2,   // x, rate
            Self::HalfCauchyLogPdf => 2,    // x, scale
            Self::ChiSquareLogPdf => 2,     // x, df
            Self::StudentTLogPdf => 4,      // x, df, location, scale

            // Discrete distribution operations
            Self::BernoulliLogPmf => 2,        // x, p
            Self::BinomialLogPmf => 3,         // x, n, p
            Self::CategoricalLogPmf => 3,      // x, p1, p2 (simplified, variable arity)
            Self::DiscreteUniformLogPmf => 3,  // x, low, high
            Self::GeometricLogPmf => 2,        // x, p
            Self::NegativeBinomialLogPmf => 3, // x, r, p
            Self::PoissonLogPmf => 2,          // x, lambda
            Self::MultinomialLogPmf => 4,      // x, n, p1, p2 (simplified)

            // Batch operations - variable number of inputs, handle dynamically in JIT
            Self::NormalBatchLogPdf => 0,      // Variable: [values..., mean, std]
            Self::GammaBatchLogPdf => 0,       // Variable: [values..., shape, rate]
            Self::BetaBatchLogPdf => 0,        // Variable: [values..., alpha, beta]
            Self::UniformBatchLogPdf => 0,     // Variable: [values..., low, high]
            Self::ExponentialBatchLogPdf => 0, // Variable: [values..., rate]

            // Marginalized discrete distributions
            Self::BetaBinomialLogPmf => 4,          // x, alpha, beta, n
            Self::GammaPoissonMarginalLogPmf => 3,  // x, alpha, beta
            Self::BetaGeometricLogPmf => 3,         // x, alpha, beta
            Self::BernoulliMarginalLogProb => 1,    // p
            Self::BinomialEnumerationMarginal => 2, // n, p

            // Marginalized continuous distributions
            Self::StudentTMarginalLogPdf => 4, // x, df, loc, scale_squared
        }
    }
}
