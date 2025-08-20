//! Node types for the computation graph.
//!
//! This module defines the fundamental building blocks of our computation graph:
//! parameters, constants, and operations. Each node represents either a value
//! or a computation in the probabilistic model.

#![allow(missing_docs)]

use std::fmt;

/// Unique identifier for nodes in the computation graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Node({})", self.0)
    }
}

/// A node in the computation graph.
#[derive(Debug, Clone)]
pub enum Node {
    /// Parameters from NUTS (in unconstrained space).
    Parameter {
        /// Position in the parameter array
        idx: usize,
        /// Transform to apply to get to constrained space
        constraint: Constraint,
    },

    /// Constant values.
    Constant(f64),

    /// Operations (computation nodes).
    Operation {
        /// The operation to perform
        op: OpType,
        /// Input nodes to this operation
        inputs: Vec<NodeId>,
    },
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
#[derive(Debug, Clone)]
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

    // Additional operations (to be organized by module)
    /// Absolute value: |x|
    Abs,

    // Distribution log-pdfs for observations
    /// Normal distribution log-pdf with observed value
    NormalLogPdf { observed: f64 },
    /// Gamma distribution log-pdf with observed value
    GammaLogPdf { observed: f64 },
    /// Beta distribution log-pdf with observed value
    BetaLogPdf { observed: f64 },
    /// Bernoulli distribution log-pmf with observed value
    BernoulliLogPmf { observed: bool },
    /// Uniform distribution log-pdf with observed value
    UniformLogPdf { observed: f64 },

    // Distribution log-pdfs for priors
    /// Normal prior distribution log-pdf: inputs = [`param_value`, mean, std]
    NormalPriorLogPdf,
    /// Gamma prior distribution log-pdf: inputs = [`param_value`, shape, rate]
    GammaPriorLogPdf,
    /// Beta prior distribution log-pdf: inputs = [`param_value`, alpha, beta]
    BetaPriorLogPdf,
    /// Uniform prior distribution log-pdf: inputs = [`param_value`, low, high]
    UniformPriorLogPdf,

    // Factor operations
    /// Factor: Direct log probability contribution
    /// This operation adds its input value directly to the total log probability
    /// without any associated distribution. Used for custom likelihoods and potentials.
    Factor,
}

impl OpType {
    /// Get the number of inputs this operation expects.
    pub fn num_inputs(&self) -> usize {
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
            | Self::BernoulliLogPmf { .. }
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
            | Self::Copysign
            | Self::NormalLogPdf { .. }
            | Self::GammaLogPdf { .. }
            | Self::BetaLogPdf { .. }
            | Self::UniformLogPdf { .. } => 2,

            // Ternary operations (3 inputs) - all prior operations + MulAdd
            Self::MulAdd
            | Self::NormalPriorLogPdf
            | Self::GammaPriorLogPdf
            | Self::BetaPriorLogPdf
            | Self::UniformPriorLogPdf => 3,
        }
    }

    /// Compute the gradient of this operation.
    ///
    /// Returns gradients with respect to each input.
    /// `output_grad` is the gradient of the loss with respect to this node's output.
    /// `inputs` are the values of the input nodes.
    #[allow(clippy::indexing_slicing)] // Input count validated by expected_inputs()
    #[allow(clippy::match_same_arms)]
    pub fn gradient(&self, output_grad: f64, inputs: &[f64]) -> Vec<f64> {
        match self {
            // Unary operations
            Self::Neg => vec![-output_grad],
            Self::Exp | Self::ExpM1 => vec![output_grad * inputs[0].exp()], // d/dx[exp(x)] = exp(x), d/dx[exp(x)-1] = exp(x)
            Self::Log => vec![output_grad / inputs[0]],
            Self::Sqrt => vec![output_grad * 0.5 / inputs[0].sqrt()],
            Self::Inv => vec![-output_grad / (inputs[0] * inputs[0])],
            Self::Sin => vec![output_grad * inputs[0].cos()],
            Self::Cos => vec![-output_grad * inputs[0].sin()],
            Self::LogGamma => vec![output_grad * aleator_core::math::digamma(inputs[0])], // d/dx[ln(Γ(x))] = ψ(x)
            Self::Abs => vec![if inputs[0] >= 0.0 { output_grad } else { -output_grad }],
            Self::Exp2 => vec![output_grad * inputs[0].exp2() * 2.0_f64.ln()], // d/dx[2^x] = 2^x * ln(2)
            Self::Log2 => vec![output_grad / (inputs[0] * 2.0_f64.ln())],      // d/dx[log₂(x)] = 1/(x*ln(2))
            Self::Log10 => vec![output_grad / (inputs[0] * 10.0_f64.ln())],    // d/dx[log₁₀(x)] = 1/(x*ln(10))
            Self::Ln1p => vec![output_grad / (1.0 + inputs[0])],               // d/dx[ln(1+x)] = 1/(1+x)
            Self::Cbrt => vec![output_grad / (3.0 * inputs[0].cbrt().powi(2))], // d/dx[∛x] = 1/(3∛x²)
            Self::Signum => vec![0.0], // Sign function has zero gradient everywhere (undefined at 0)
            Self::Tan => {
                // d/dx[tan(x)] = sec²(x) = 1/cos²(x)
                let cos_x = inputs[0].cos();
                vec![output_grad / (cos_x * cos_x)]
            }
            Self::Sinh => {
                // d/dx[sinh(x)] = cosh(x)
                vec![output_grad * inputs[0].cosh()]
            }
            Self::Cosh => {
                // d/dx[cosh(x)] = sinh(x)
                vec![output_grad * inputs[0].sinh()]
            }
            Self::Tanh => {
                // d/dx[tanh(x)] = sech²(x) = 1 - tanh²(x)
                let tanh_x = inputs[0].tanh();
                vec![output_grad * tanh_x.mul_add(-tanh_x, 1.0)]
            }
            Self::Floor | Self::Ceil | Self::Round | Self::Trunc => vec![0.0], // Step functions have zero gradient
            Self::Fract => vec![output_grad], // d/dx[fract(x)] = 1 (except at discontinuities)
            Self::Sigmoid => {
                // d/dx[sigmoid(x)] = sigmoid(x) * (1 - sigmoid(x))
                let sig = 1.0 / (1.0 + (-inputs[0]).exp());
                vec![output_grad * sig * (1.0 - sig)]
            }
            Self::Digamma => {
                // d/dx[ψ(x)] = ψ'(x) = trigamma(x)
                // For now, return 0 as trigamma is not readily available
                vec![0.0]
            }

            // Binary operations
            Self::Add => vec![output_grad, output_grad],
            Self::Sub => vec![output_grad, -output_grad],
            Self::Mul => vec![output_grad * inputs[1], output_grad * inputs[0]],
            Self::Div => vec![
                output_grad / inputs[1],
                -output_grad * inputs[0] / (inputs[1] * inputs[1]),
            ],
            Self::Pow => {
                let base = inputs[0];
                let exp = inputs[1];
                let result = base.powf(exp);
                vec![
                    output_grad * exp * base.powf(exp - 1.0),
                    output_grad * result * base.ln(),
                ]
            }
            Self::Max => {
                // Subgradient: gradient flows to the larger input
                if inputs[0] > inputs[1] {
                    vec![output_grad, 0.0]
                } else if inputs[0] < inputs[1] {
                    vec![0.0, output_grad]
                } else {
                    // At x = y, split gradient equally (conventional choice)
                    vec![output_grad * 0.5, output_grad * 0.5]
                }
            }
            Self::Min => {
                // Subgradient: gradient flows to the smaller input
                if inputs[0] < inputs[1] {
                    vec![output_grad, 0.0]
                } else if inputs[0] > inputs[1] {
                    vec![0.0, output_grad]
                } else {
                    // At x = y, split gradient equally
                    vec![output_grad * 0.5, output_grad * 0.5]
                }
            }
            Self::Atan2 => {
                // d/dy[atan2(y,x)] = x/(x²+y²)
                // d/dx[atan2(y,x)] = -y/(x²+y²)
                let y = inputs[0];
                let x = inputs[1];
                let denom = x.mul_add(x, y * y);
                vec![output_grad * x / denom, -output_grad * y / denom]
            }
            Self::Copysign => {
                // Gradient flows only through magnitude (first argument)
                // Sign argument has no gradient
                vec![output_grad, 0.0]
            }
            Self::MulAdd => vec![
                output_grad * inputs[1], // ∂/∂x (where x is self in x.mul_add(a, b))
                output_grad * inputs[0], // ∂/∂a
                output_grad,             // ∂/∂b
            ],

            // Distribution log-pdfs (gradients w.r.t. parameters, not observed)
            Self::NormalLogPdf { observed } => {
                let mean = inputs[0];
                let std = inputs[1];
                let z = (observed - mean) / std;
                vec![
                    output_grad * z / std,                  // ∂/∂μ
                    output_grad * z.mul_add(z, -1.0) / std, // ∂/∂σ
                ]
            }
            Self::GammaLogPdf { observed } => {
                let shape = inputs[0];
                let rate = inputs[1];
                // Simplified gradient - actual implementation would use digamma
                vec![
                    output_grad * (observed.ln() - rate.ln()), // ∂/∂shape (approx)
                    output_grad * (shape / rate - observed),   // ∂/∂rate
                ]
            }
            Self::BetaLogPdf { observed } => {
                // Alpha and beta parameters (unused in simplified gradient)
                // let _alpha = inputs[0];
                // let _beta = inputs[1];
                // Simplified gradient - actual implementation would use digamma
                vec![
                    output_grad * observed.ln(),         // ∂/∂alpha (approx)
                    output_grad * (1.0 - observed).ln(), // ∂/∂beta (approx)
                ]
            }
            Self::BernoulliLogPmf { observed } => {
                let p = inputs[0];
                let obs = if *observed { 1.0 } else { 0.0 };
                vec![output_grad * (obs / p - (1.0 - obs) / (1.0 - p))]
            }
            Self::UniformLogPdf { .. } => {
                // Uniform has zero gradient w.r.t. parameters
                vec![0.0, 0.0]
            }

            // Distribution log-pdfs for priors (gradients w.r.t. parameter value and hyperparameters)
            Self::NormalPriorLogPdf => {
                let param_value = inputs[0];
                let mean = inputs[1];
                let std = inputs[2];
                let z = (param_value - mean) / std;
                vec![
                    output_grad * (-z / std),               // ∂/∂param_value = -(x-μ)/σ²
                    output_grad * (z / std),                // ∂/∂mean = (x-μ)/σ²
                    output_grad * z.mul_add(z, -1.0) / std, // ∂/∂std = -1/σ + (x-μ)²/σ³
                ]
            }
            Self::GammaPriorLogPdf => {
                let param_value = inputs[0];
                let shape = inputs[1];
                let rate = inputs[2];
                vec![
                    output_grad.mul_add(-rate, output_grad * (shape - 1.0) / param_value), // ∂/∂param_value = (α-1)/x - β
                    output_grad * (rate.ln() + param_value.ln()), // ∂/∂shape = log(β) + log(x) - ψ(α) (simplified)
                    output_grad * (shape / rate - param_value),   // ∂/∂rate = α/β - x
                ]
            }
            Self::BetaPriorLogPdf => {
                let param_value = inputs[0];
                let alpha = inputs[1];
                let beta = inputs[2];
                vec![
                    output_grad * ((alpha - 1.0) / param_value - (beta - 1.0) / (1.0 - param_value)), // ∂/∂param_value
                    output_grad * param_value.ln(),         // ∂/∂alpha (simplified)
                    output_grad * (1.0 - param_value).ln(), // ∂/∂beta (simplified)
                ]
            }
            Self::UniformPriorLogPdf => {
                // Uniform prior has zero gradient w.r.t. all parameters (when inside bounds)
                vec![0.0, 0.0, 0.0]
            }

            // Factor operation
            Self::Factor => {
                // Factor is an identity operation - gradient passes through unchanged
                // The input is a log probability value that gets added to the total
                vec![output_grad]
            }
        }
    }
}

impl Constraint {
    /// Apply the constraint transform to an unconstrained value.
    pub fn transform(&self, unconstrained: f64) -> f64 {
        match self {
            Self::Unconstrained => unconstrained,
            Self::Positive => unconstrained.exp(),
            Self::UnitInterval => 1.0 / (1.0 + (-unconstrained).exp()),
        }
    }

    /// Compute the Jacobian adjustment for the transform.
    ///
    /// For MCMC, we need to adjust the log probability by the log absolute
    /// determinant of the Jacobian of the transform.
    pub fn log_jacobian(&self, unconstrained: f64) -> f64 {
        match self {
            Self::Unconstrained => 0.0,
            Self::Positive => unconstrained, // log|d(exp(u))/du| = log(exp(u)) = u
            Self::UnitInterval => {
                // log|d(sigmoid(u))/du| = log(sigmoid(u) * (1 - sigmoid(u)))
                let s = self.transform(unconstrained);
                s.ln() + (1.0 - s).ln()
            }
        }
    }

    /// Compute the gradient of the transform.
    ///
    /// This is ∂(constrained)/∂(unconstrained).
    pub fn transform_gradient(&self, unconstrained: f64) -> f64 {
        match self {
            Self::Unconstrained => 1.0,
            Self::Positive => unconstrained.exp(),
            Self::UnitInterval => {
                let s = self.transform(unconstrained);
                s * (1.0 - s)
            }
        }
    }
}

impl Distribution {
    /// Compute the log probability density/mass at a given value.
    pub fn log_prob(&self, value: f64) -> f64 {
        match self {
            Self::Normal { mean, std } => {
                let z = (value - mean) / std;
                0.5f64.mul_add(-(2.0 * std::f64::consts::PI).ln(), (-0.5 * z).mul_add(z, -std.ln()))
            }
            Self::Gamma { shape, rate } => {
                // Simplified - actual implementation would use lgamma
                (shape - 1.0).mul_add(value.ln(), -(rate * value)) + shape * rate.ln()
            }
            Self::Beta { alpha, beta } => {
                // Simplified - actual implementation would use lbeta
                (alpha - 1.0).mul_add(value.ln(), (beta - 1.0) * (1.0 - value).ln())
            }
            Self::Uniform { low, high } => {
                if value >= *low && value <= *high {
                    -(high - low).ln()
                } else {
                    f64::NEG_INFINITY
                }
            }
        }
    }

    /// Compute the gradient of the log probability with respect to the value.
    pub fn log_prob_gradient(&self, value: f64) -> f64 {
        match self {
            #[allow(clippy::suspicious_operation_groupings)] // std * std computes variance σ²
            Self::Normal { mean, std } => -(value - mean) / (std * std),
            Self::Gamma { shape, rate } => (shape - 1.0) / value - rate,
            Self::Beta { alpha, beta } => (alpha - 1.0) / value - (beta - 1.0) / (1.0 - value),
            Self::Uniform { low: _, high: _ } => {
                // Uniform distribution has zero score everywhere (including boundaries)
                0.0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constraint_transforms() {
        // Test unconstrained
        assert_eq!(Constraint::Unconstrained.transform(1.5), 1.5);

        // Test positive (exp transform)
        assert!((Constraint::Positive.transform(0.0) - 1.0).abs() < 1e-10);
        assert!((Constraint::Positive.transform(1.0) - std::f64::consts::E).abs() < 1e-6);

        // Test unit interval (sigmoid transform)
        assert!((Constraint::UnitInterval.transform(0.0) - 0.5).abs() < 1e-10);
        assert!(Constraint::UnitInterval.transform(10.0) > 0.999);
        assert!(Constraint::UnitInterval.transform(-10.0) < 0.001);
    }

    #[test]
    fn test_operation_gradients() {
        // Test addition gradient
        let grads = OpType::Add.gradient(1.0, &[2.0, 3.0]);
        assert_eq!(grads, vec![1.0, 1.0]);

        // Test multiplication gradient
        let grads = OpType::Mul.gradient(1.0, &[2.0, 3.0]);
        assert_eq!(grads, vec![3.0, 2.0]);

        // Test division gradient
        let grads = OpType::Div.gradient(1.0, &[6.0, 2.0]);
        assert_eq!(grads, vec![0.5, -1.5]);
    }

    #[test]
    fn test_normal_log_pdf_gradient() {
        let op = OpType::NormalLogPdf { observed: 2.0 };
        let grads = op.gradient(1.0, &[1.0, 1.0]); // mean=1, std=1

        // ∂/∂μ = (x - μ) / σ² = (2 - 1) / 1 = 1
        assert!((grads[0] - 1.0).abs() < 1e-10);

        // ∂/∂σ = ((x - μ)² / σ³) - (1 / σ) = (1 / 1) - 1 = 0
        assert!(grads[1].abs() < 1e-10);
    }
}
