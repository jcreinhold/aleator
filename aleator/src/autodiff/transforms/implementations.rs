//! Parameter transformations for constrained spaces with autodiff support.
//!
//! This module provides transformations between constrained and unconstrained
//! parameter spaces, with full support for automatic differentiation. All
//! transforms include proper Jacobian adjustments for gradient computation.
//!
//! ## Design Philosophy
//!
//! Transforms are implemented as first-class operations in the IR, allowing:
//! - Efficient compilation to native code
//! - Automatic gradient computation with chain rule
//! - Jacobian adjustments for log probability correction
//! - SIMD vectorization where applicable
//!
//! ## Transform Catalog
//!
//! | Distribution | Constraint | Transform | Inverse | Log Jacobian |
//! |-------------|------------|-----------|---------|--------------|
//! | Beta | (0,1) | logit(x) | sigmoid(y) | -log(x) - log(1-x) |
//! | Gamma | (0,∞) | log(x) | exp(y) | -log(x) |
//! | Uniform | [a,b] | logit((x-a)/(b-a)) | a + (b-a)·sigmoid(y) | -log(x-a) - log(b-x) + log(b-a) |
//! | Dirichlet | Simplex | ALR/ILR | SoftMax | Complex (see docs) |
//!
//! ## Integration with NUTS
//!
//! When NUTS samples in unconstrained space but the model is defined in
//! constrained space, we need to:
//! 1. Transform parameters to constrained space
//! 2. Evaluate log probability
//! 3. Add log Jacobian adjustment
//! 4. Compute gradients accounting for the transform

#![allow(clippy::doc_markdown)]

use crate::autodiff::compilation::trace::TraceValue;

/// Transform types supported by the autodiff system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TransformType {
    /// Identity transform (no-op)
    Identity,
    /// Log transform for positive reals: y = log(x)
    Log,
    /// Exponential transform: y = exp(x)
    Exp,
    /// Logit transform for (0,1): y = log(x/(1-x))
    Logit,
    /// Sigmoid transform: y = 1/(1 + exp(-x))
    Sigmoid,
    /// Affine transform: y = a*x + b
    Affine {
        /// Scale factor
        scale: f64,
        /// Shift/bias term
        shift: f64,
    },
    /// Softplus transform for positive reals: y = log(1 + exp(x))
    Softplus,
    /// Inverse softplus: y = log(exp(x) - 1)
    InverseSoftplus,
}

impl TransformType {
    /// Apply the forward transform.
    pub fn forward(&self, x: f64) -> f64 {
        match self {
            Self::Identity => x,
            Self::Log => x.ln(),
            Self::Exp => x.exp(),
            Self::Logit => {
                let safe_x = x.clamp(1e-8, 1.0 - 1e-8);
                (safe_x / (1.0 - safe_x)).ln()
            }
            Self::Sigmoid => {
                let exp_neg_x = (-x).exp();
                1.0 / (1.0 + exp_neg_x)
            }
            Self::Affine { scale, shift } => scale * x + shift,
            Self::Softplus => x.exp().ln_1p(),
            Self::InverseSoftplus => {
                let safe_x = x.max(1e-8);
                safe_x.exp_m1().ln()
            }
        }
    }

    /// Apply the inverse transform.
    pub fn inverse(&self, y: f64) -> f64 {
        match self {
            Self::Identity => y,
            Self::Log => y.exp(),
            Self::Exp => y.ln(),
            Self::Logit => {
                let exp_y = y.exp();
                if exp_y.is_infinite() {
                    if y > 0.0 { 1.0 - 1e-8 } else { 1e-8 }
                } else {
                    (exp_y / (1.0 + exp_y)).clamp(1e-8, 1.0 - 1e-8)
                }
            }
            Self::Sigmoid => {
                let safe_y = y.clamp(1e-8, 1.0 - 1e-8);
                (safe_y / (1.0 - safe_y)).ln()
            }
            Self::Affine { scale, shift } => (y - shift) / scale,
            Self::Softplus => {
                let safe_y = y.max(1e-8);
                safe_y.exp_m1().ln()
            }
            Self::InverseSoftplus => y.exp().ln_1p(),
        }
    }

    /// Compute the log absolute Jacobian determinant.
    ///
    /// This is needed for probability density transformation:
    /// p_Y(y) = p_X(x) |dx/dy|
    pub fn log_abs_jacobian(&self, x: f64) -> f64 {
        match self {
            Self::Identity => 0.0,
            Self::Log => -x.ln(),
            Self::Exp => x,
            Self::Logit => {
                let safe_x = x.clamp(1e-8, 1.0 - 1e-8);
                -safe_x.ln() - (1.0 - safe_x).ln()
            }
            Self::Sigmoid => {
                let exp_neg_x = (-x).exp();
                let sigmoid = 1.0 / (1.0 + exp_neg_x);
                sigmoid.ln() + (1.0 - sigmoid).ln()
            }
            Self::Affine { scale, .. } => scale.abs().ln(),
            Self::Softplus => -(-x).exp().ln_1p(),
            Self::InverseSoftplus => {
                let exp_x = x.exp();
                (exp_x / (exp_x - 1.0)).ln()
            }
        }
    }

    /// Compute the gradient of the transform.
    ///
    /// Returns d(transform(x))/dx
    pub fn gradient(&self, x: f64) -> f64 {
        match self {
            Self::Identity => 1.0,
            Self::Log => 1.0 / x,
            Self::Exp => x.exp(),
            Self::Logit => {
                let safe_x = x.clamp(1e-8, 1.0 - 1e-8);
                1.0 / (safe_x * (1.0 - safe_x))
            }
            Self::Sigmoid => {
                let sigmoid = self.forward(x);
                sigmoid * (1.0 - sigmoid)
            }
            Self::Affine { scale, .. } => *scale,
            Self::Softplus => {
                let exp_x = x.exp();
                exp_x / (1.0 + exp_x)
            }
            Self::InverseSoftplus => {
                let exp_x = x.exp();
                exp_x / (exp_x - 1.0)
            }
        }
    }
}

/// Constrained parameter with transform information.
#[derive(Debug, Clone)]
pub struct ConstrainedParameter {
    /// Name of the parameter
    pub name: String,
    /// Transform to apply
    pub transform: TransformType,
    /// Lower bound (if any)
    pub lower: Option<f64>,
    /// Upper bound (if any)
    pub upper: Option<f64>,
}

impl ConstrainedParameter {
    /// Create a positive-constrained parameter (0, ∞).
    pub fn positive(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            transform: TransformType::Log,
            lower: Some(0.0),
            upper: None,
        }
    }

    /// Create a unit-interval parameter (0, 1).
    pub fn unit_interval(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            transform: TransformType::Logit,
            lower: Some(0.0),
            upper: Some(1.0),
        }
    }

    /// Create a bounded parameter [a, b].
    pub fn bounded(name: impl Into<String>, lower: f64, upper: f64) -> Self {
        Self {
            name: name.into(),
            transform: TransformType::Affine {
                scale: upper - lower,
                shift: lower,
            },
            lower: Some(lower),
            upper: Some(upper),
        }
    }

    /// Create an unconstrained parameter.
    pub fn unconstrained(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            transform: TransformType::Identity,
            lower: None,
            upper: None,
        }
    }
}

/// Extension trait for adding transform operations to trace.
pub trait TransformTraceExt {
    /// Apply a transform to a traced value.
    fn apply_transform(&mut self, value: TraceValue, transform: TransformType) -> TraceValue;

    /// Apply inverse transform to a traced value.
    fn apply_inverse_transform(&mut self, value: TraceValue, transform: TransformType) -> TraceValue;

    /// Add log Jacobian adjustment for a transform.
    fn add_log_jacobian(&mut self, original_value: TraceValue, transform: TransformType) -> TraceValue;
}

/// Transform operations for the IR.
#[derive(Debug, Clone, PartialEq)]
pub enum TransformOp {
    /// Apply forward transform
    Transform {
        /// Type of transform to apply
        transform_type: TransformType,
        /// Input value
        input: TraceValue,
        /// Output value
        output: TraceValue,
    },
    /// Apply inverse transform
    InverseTransform {
        /// Type of transform to apply
        transform_type: TransformType,
        /// Input value
        input: TraceValue,
        /// Output value
        output: TraceValue,
    },
    /// Compute log Jacobian adjustment
    LogJacobian {
        /// Type of transform for Jacobian
        transform_type: TransformType,
        /// Input value
        input: TraceValue,
        /// Output value
        output: TraceValue,
    },
}

/// Gradient computation for transforms.
pub fn transform_gradient(transform_type: TransformType, x: f64, grad_output: f64) -> f64 {
    // Chain rule: ∂L/∂x = ∂L/∂y · ∂y/∂x
    let dy_dx = transform_type.gradient(x);
    grad_output * dy_dx
}

/// Gradient computation for log Jacobian.
pub fn log_jacobian_gradient(transform_type: TransformType, x: f64, grad_output: f64) -> f64 {
    // Gradient of log|J| with respect to x
    #[allow(clippy::match_same_arms)]
    match transform_type {
        TransformType::Identity => 0.0,
        TransformType::Log => -grad_output / x,
        TransformType::Exp => grad_output,
        TransformType::Logit => {
            let safe_x = x.clamp(1e-8, 1.0 - 1e-8);
            grad_output * (1.0 / (1.0 - safe_x) - 1.0 / safe_x)
        }
        TransformType::Sigmoid => {
            // d/dx[log(sigmoid(x)) + log(1-sigmoid(x))]
            let sigmoid = transform_type.forward(x);
            grad_output * sigmoid.mul_add(-2.0, 1.0)
        }
        TransformType::Affine { .. } => 0.0, // Constant Jacobian
        TransformType::Softplus => {
            let exp_x = x.exp();
            -grad_output * exp_x / (1.0 + exp_x)
        }
        TransformType::InverseSoftplus => {
            let exp_x = x.exp();
            grad_output / (exp_x - 1.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_transform_roundtrip() {
        let transforms = vec![
            TransformType::Log,
            TransformType::Exp,
            TransformType::Logit,
            TransformType::Sigmoid,
            TransformType::Affine { scale: 2.0, shift: 3.0 },
            TransformType::Softplus,
        ];

        for transform in transforms {
            // Test appropriate values for each transform
            let test_values = match transform {
                TransformType::Log | TransformType::InverseSoftplus => vec![0.1, 1.0, 10.0],
                TransformType::Logit => vec![0.1, 0.5, 0.9],
                TransformType::Sigmoid => vec![-2.0, 0.0, 2.0],
                _ => vec![-1.0, 0.0, 1.0, 5.0],
            };

            for &x in &test_values {
                let y = transform.forward(x);
                let x_recovered = transform.inverse(y);
                assert_abs_diff_eq!(x, x_recovered, epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_gradient_finite_difference() {
        let transform = TransformType::Logit;
        let x = 0.7;
        let h = 1e-8;

        // Finite difference gradient
        let f_plus = transform.forward(x + h);
        let f_minus = transform.forward(x - h);
        let fd_gradient = (f_plus - f_minus) / (2.0 * h);

        // Analytical gradient
        let analytical_gradient = transform.gradient(x);

        assert_abs_diff_eq!(fd_gradient, analytical_gradient, epsilon = 1e-6);
    }

    #[test]
    fn test_log_jacobian_correctness() {
        // For logit transform: log|J| = -log(x) - log(1-x)
        let transform = TransformType::Logit;
        let x = 0.3;

        let log_j = transform.log_abs_jacobian(x);
        let expected = -x.ln() - (1.0 - x).ln();

        assert_abs_diff_eq!(log_j, expected, epsilon = 1e-10);
    }
}
