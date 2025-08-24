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

impl Constraint {
    /// Transform from unconstrained to constrained space.
    ///
    /// # Why This Design
    ///
    /// We chose to put transforms on the Constraint enum because the transform
    /// IS the constraint - they're the same concept. This makes the code
    /// self-documenting: to understand a constraint, you look at Constraint.
    ///
    /// # Safety
    ///
    /// The sigmoid transform uses clamping to ensure numerical stability,
    /// preventing exact 0 or 1 values that could cause issues downstream.
    pub fn transform(&self, unconstrained: f64) -> f64 {
        match self {
            Self::Unconstrained => unconstrained,
            Self::Positive => unconstrained.exp(),
            Self::UnitInterval => {
                // Use optimized sigmoid for numerical stability (clamped output)
                crate::infrastructure::math::transforms::sigmoid_fast(unconstrained)
            }
        }
    }

    /// Transform with Jacobian for probability calculations.
    ///
    /// Returns `(constrained_value, log_jacobian)` where the log-jacobian
    /// is used for change-of-variables corrections in probability densities.
    ///
    /// # Why Separate Method
    ///
    /// Most callers don't need the Jacobian. By separating this, we make
    /// the common case (just transform) simple, and the complex case
    /// (with Jacobian) explicit. The JIT compiler uses this internally
    /// for gradient computations.
    pub fn transform_with_jacobian(&self, unconstrained: f64) -> (f64, f64) {
        use crate::infrastructure::math::transforms;
        match self {
            Self::Unconstrained => (unconstrained, 0.0),
            Self::Positive => transforms::exp_with_jacobian(unconstrained),
            Self::UnitInterval => transforms::sigmoid_with_jacobian(unconstrained),
        }
    }

    /// Inverse transform from constrained to unconstrained space.
    ///
    /// Used for initializing NUTS/HMC samplers with user-provided constrained values.
    ///
    /// # Numerical Stability
    ///
    /// - For Positive: Clamps log output to avoid -∞
    /// - For `UnitInterval`: Clamps input to (ε, 1-ε) to avoid ±∞ in logit
    pub fn inverse_transform(&self, constrained: f64) -> f64 {
        match self {
            Self::Unconstrained => constrained,
            Self::Positive => {
                // Clamp to avoid -∞ from log(0)
                constrained.max(1e-10).ln().max(-50.0)
            }
            Self::UnitInterval => {
                // Clamp to avoid ±∞ from logit at boundaries
                const EPSILON: f64 = 1e-7;
                let clamped = constrained.clamp(EPSILON, 1.0 - EPSILON);
                (clamped / (1.0 - clamped)).ln()
            }
        }
    }
}

/// Prior distributions for parameters.
#[derive(Debug, Clone)]
pub enum Distribution {
    /// Normal distribution with mean and standard deviation
    Normal { mean: f64, std: f64 },
    /// Gamma distribution with shape and rate parameters
    Gamma { shape: f64, rate: f64 },
    /// Beta distribution with alpha and beta parameters
    Beta { alpha: f64, beta: f64 },
    /// Uniform distribution with lower and upper bounds
    Uniform { low: f64, high: f64 },
}

/// Operation types in the computation graph.
#[derive(Debug, Clone, PartialEq, Eq)]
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
    MultinomialLogPmf,
    /// Negative Binomial distribution log-pmf: inputs = [x, r, p]
    NegativeBinomialLogPmf,
    /// Poisson distribution log-pmf: inputs = [x, lambda]
    PoissonLogPmf,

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
        }
    }

    /// Check if this operation is a unary operation.
    pub fn is_unary(&self) -> bool {
        self.num_inputs() == 1
    }

    /// Check if this operation is a binary operation.
    pub fn is_binary(&self) -> bool {
        self.num_inputs() == 2
    }

    /// Check if this operation is a ternary operation.
    pub fn is_ternary(&self) -> bool {
        self.num_inputs() == 3
    }
}
