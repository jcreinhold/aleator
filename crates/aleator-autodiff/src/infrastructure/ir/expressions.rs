//! Hierarchical computation types for the IR graph.
//!
//! This module provides a clean separation of different computation categories
//! to ensure exhaustive pattern matching and clear maintenance boundaries.
//! By separating math operations, distribution evaluations, and special operations,
//! we get compile-time guarantees that all cases are handled.

use super::NodeId;
use crate::infrastructure::distributions::DistributionKind;

/// A computation node in the IR graph.
///
/// This hierarchical design ensures exhaustive pattern matching for each category.
/// When adding new operations, the compiler will force you to handle them everywhere.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Pure mathematical operations (deterministic, differentiable).
    Math(MathOp),

    /// Distribution log-density/mass evaluations.
    /// Reuses DistributionKind for consistency across the codebase.
    LogDensity {
        /// Which distribution to evaluate
        kind: DistributionKind,
        /// The value at which to evaluate
        value: NodeId,
        /// Distribution parameters (meaning depends on kind)
        params: Vec<NodeId>,
    },

    /// Batch log-density evaluations (optimization for multiple values).
    BatchLogDensity {
        /// Which distribution to evaluate
        kind: DistributionKind,
        /// Multiple values to evaluate
        values: Vec<NodeId>,
        /// Distribution parameters
        params: Vec<NodeId>,
    },

    /// Analytical marginalizations (closed-form integrations).
    Marginalized(MarginalOp),

    /// Direct log-probability contribution.
    /// Adds its input directly to the total log probability.
    Factor(NodeId),
}

/// Pure mathematical operations.
///
/// These are deterministic functions with well-defined derivatives.
/// The compiler enforces exhaustive matching - no wildcards allowed!
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MathOp {
    // ===== Unary Operations (26 total) =====

    // Basic arithmetic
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

    // ===== Binary Operations (9 total) =====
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

    // ===== Ternary Operations (1 total) =====
    /// Fused multiply-add: x * y + z
    MulAdd,
}

/// Analytical marginalization operations.
///
/// These represent closed-form solutions to specific integrals.
/// Each has a known analytical formula that avoids numerical integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MarginalOp {
    /// Beta-Binomial: marginalize p from Binomial(n, p) with Beta(α, β) prior.
    /// Parameters: [x, alpha, beta, n]
    BetaBinomial,

    /// Gamma-Poisson: marginalize λ from Poisson(λ) with Gamma(α, β) prior.
    /// Equivalent to Negative Binomial. Parameters: [x, alpha, beta]
    GammaPoisson,

    /// Beta-Geometric: marginalize p from Geometric(p) with Beta(α, β) prior.
    /// Parameters: [x, alpha, beta]
    BetaGeometric,

    /// Marginalized Bernoulli: returns log(1) = 0.
    /// Parameters: [p]
    BernoulliMarginal,

    /// Binomial enumeration for small support.
    /// Computes log(Σ P(x|n,p)) = 0 since probabilities sum to 1.
    /// Parameters: [n, p]
    BinomialEnumeration,

    /// Student-t from Normal with InverseGamma variance.
    /// Parameters: [x, df, location, scale_squared]
    StudentT,
}

impl Expr {
    /// Get all input NodeIds for this computation.
    pub fn inputs(&self) -> Vec<NodeId> {
        match self {
            Expr::Math(_) => {
                // MathOp doesn't store inputs directly; they come from Node::Operation
                // This will be handled at the Node level
                vec![]
            }
            Expr::LogDensity { value, params, .. } => {
                let mut inputs = vec![*value];
                inputs.extend_from_slice(params);
                inputs
            }
            Expr::BatchLogDensity { values, params, .. } => {
                let mut inputs = values.clone();
                inputs.extend_from_slice(params);
                inputs
            }
            Expr::Marginalized(_) => {
                // MarginalOp doesn't store inputs; they come from Node::Operation
                vec![]
            }
            Expr::Factor(input) => vec![*input],
        }
    }
}

impl MathOp {
    /// Get the expected number of inputs for this operation.
    pub fn expected_inputs(self) -> usize {
        use MathOp::*;
        match self {
            // Unary operations
            Neg | Abs | Signum | Inv | Exp | Exp2 | ExpM1 | Log | Log2 | Log10 | Ln1p | Sqrt | Cbrt | Sin | Cos
            | Tan | Sinh | Cosh | Tanh | Floor | Ceil | Round | Trunc | Fract | LogGamma | Sigmoid | Digamma => 1,

            // Binary operations
            Add | Sub | Mul | Div | Pow | Max | Min | Atan2 | Copysign => 2,

            // Ternary operations
            MulAdd => 3,
        }
    }

    /// Check if this operation is commutative.
    pub fn is_commutative(self) -> bool {
        use MathOp::*;
        matches!(self, Add | Mul | Max | Min)
    }

    /// Check if this operation is associative.
    pub fn is_associative(self) -> bool {
        use MathOp::*;
        matches!(self, Add | Mul | Max | Min)
    }
}

impl MarginalOp {
    /// Get the expected number of inputs for this marginalization.
    pub fn expected_inputs(self) -> usize {
        use MarginalOp::*;
        match self {
            BetaBinomial => 4,        // x, alpha, beta, n
            GammaPoisson => 3,        // x, alpha, beta
            BetaGeometric => 3,       // x, alpha, beta
            BernoulliMarginal => 1,   // p
            BinomialEnumeration => 2, // n, p
            StudentT => 4,            // x, df, location, scale_squared
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exhaustive_math_matching() {
        // This test ensures we handle ALL math operations.
        // If we add a new MathOp variant, this will fail to compile!
        fn classify_math_op(op: MathOp) -> &'static str {
            use MathOp::*;
            match op {
                // Unary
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
                // Binary
                Add => "addition",
                Sub => "subtraction",
                Mul => "multiplication",
                Div => "division",
                Pow => "power",
                Max => "maximum",
                Min => "minimum",
                Atan2 => "atan2",
                Copysign => "copysign",
                // Ternary
                MulAdd => "fma",
                // NO WILDCARD! Compiler enforces exhaustiveness.
            }
        }

        assert_eq!(classify_math_op(MathOp::Add), "addition");
        assert_eq!(classify_math_op(MathOp::Sin), "sine");
    }

    #[test]
    fn test_exhaustive_marginal_matching() {
        // This ensures we handle ALL marginal operations.
        fn classify_marginal(op: MarginalOp) -> usize {
            use MarginalOp::*;
            match op {
                BetaBinomial => 4,
                GammaPoisson => 3,
                BetaGeometric => 3,
                BernoulliMarginal => 1,
                BinomialEnumeration => 2,
                StudentT => 4,
                // NO WILDCARD! Must handle all variants.
            }
        }

        assert_eq!(classify_marginal(MarginalOp::BetaBinomial), 4);
    }
}
