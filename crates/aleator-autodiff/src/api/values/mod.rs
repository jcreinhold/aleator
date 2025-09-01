//! Value wrapper for automatic differentiation.
//!
//! This module implements the core `Value` type that enables natural Rust expressions
//! to automatically build computation graphs during recording mode while maintaining
//! zero overhead in execution mode.
//!
//! # Design Philosophy
//!
//! Following "Simple Made Easy" principles:
//! - **Simple**: Value has ONE concern - building graphs during recording
//! - **Not Complected**: Recording logic stays separate from execution logic
//! - **Deep Module**: Simple interface hides graph construction complexity
//!
//! # Usage
//!
//! ```rust,no_run
//! use aleator_autodiff::api::values::Value;
//! use aleator_autodiff::compiler::shared::ir::NodeId;
//!
//! // In execution mode - zero overhead
//! let x = Value::Immediate(3.14);
//! let y = x.sin(None).cos(None); // Compiles to raw f64 operations
//!
//! // In recording mode - builds graph nodes
//! let param_node = NodeId(0); // Example node ID
//! let x = Value::Node(param_node);
//! let y = x.sin(None).cos(None); // Creates Sin and Cos graph nodes
//! ```

use crate::infrastructure::ir::{Expr, ExprId};
use std::ops::{Add, Div, Mul, Neg, Sub};

// Mathematical operation modules
pub mod elementary;
pub mod selection;
pub mod trigonometric;

/// A value that can be either an immediate f64 (execution mode) or a graph node (recording mode).
///
/// This type enables natural Rust mathematical expressions to work seamlessly with
/// automatic differentiation by building computation graphs during recording mode.
#[derive(Debug, Copy, Clone)]
pub struct TrackedValue(pub(crate) TrackedValueImpl);

/// Internal implementation of `TrackedValue`.
#[derive(Debug, Copy, Clone)]
pub(crate) enum TrackedValueImpl {
    /// Execution mode: direct f64 value with zero overhead
    Immediate(f64),
    /// Recording mode: reference to a node in the computation graph
    Expr(ExprId),
}

impl TrackedValue {
    /// Create a new immediate value (execution mode).
    pub fn immediate(value: f64) -> Self {
        Self(TrackedValueImpl::Immediate(value))
    }

    /// Create a new expression value (recording mode).
    pub(crate) fn expr(id: ExprId) -> Self {
        Self(TrackedValueImpl::Expr(id))
    }

    /// Get the value as f64 for `SampleValue` trait.
    /// In recording mode, this panics as we can't get concrete values.
    /// Extract the immediate value.
    ///
    /// # Panics
    /// Panics if called on a node value (recording mode). This is intentional as it indicates
    /// a programming error where gradient computation and value extraction are mixed.
    pub fn as_f64(&self) -> f64 {
        match self.0 {
            TrackedValueImpl::Immediate(val) => val,
            TrackedValueImpl::Expr(_) => panic!(
                "Cannot convert graph node to f64 during recording mode - use into_immediate() or check is_immediate() first"
            ),
        }
    }

    /// Extract the immediate value if in execution mode.
    ///
    /// # Panics
    /// Panics if called on a node value (recording mode). This is intentional as it indicates
    /// a programming error where gradient computation and value extraction are mixed.
    pub fn into_immediate(self) -> f64 {
        match self.0 {
            TrackedValueImpl::Immediate(val) => val,
            TrackedValueImpl::Expr(_) => {
                panic!("Cannot extract immediate value from node value - check is_immediate() first")
            }
        }
    }

    /// Check if this value is in execution mode.
    pub fn is_immediate(&self) -> bool {
        matches!(self.0, TrackedValueImpl::Immediate(_))
    }

    /// Check if this value is in recording mode.
    pub fn is_node(&self) -> bool {
        matches!(self.0, TrackedValueImpl::Expr(_))
    }

    /// Fused multiply-add: self * a + b
    ///
    /// This is the operation that clippy automatically optimizes expressions to.
    /// Provides better accuracy and performance than separate multiply and add operations.
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        self.ternary_op(a, b, &Expr::MulAdd)
    }

    // === Mathematical Functions ===

    /// Base-2 exponential: 2^x
    ///
    /// Computes 2 raised to the power of x.
    /// More efficient than `powf(2.0, x)` for this specific operation.
    ///
    /// # Gradient
    /// ∂/∂x[2^x] = 2^x × ln(2)
    pub fn exp2(self) -> Self {
        self.unary_op(&Expr::Exp2)
    }

    /// Exponential minus 1: exp(x) - 1
    ///
    /// Numerically stable computation of exp(x) - 1 for small x.
    /// For |x| < 1e-5, uses Taylor series to avoid catastrophic cancellation.
    ///
    /// # Gradient
    /// ∂/∂x[exp(x) - 1] = exp(x)
    pub fn exp_m1(self) -> Self {
        self.unary_op(&Expr::ExpM1)
    }

    /// Base-2 logarithm: log₂(x)
    ///
    /// Computes the logarithm base 2 of x.
    /// More accurate than `ln(x) / ln(2)` for this specific operation.
    ///
    /// # Gradient
    /// ∂/∂x[log₂(x)] = 1 / (x × ln(2))
    ///
    /// # Domain
    /// Defined for x > 0. Returns NaN for x ≤ 0.
    pub fn log2(self) -> Self {
        self.unary_op(&Expr::Log2)
    }

    /// Base-10 logarithm: log₁₀(x)
    ///
    /// Computes the logarithm base 10 of x.
    /// More accurate than `ln(x) / ln(10)` for this specific operation.
    ///
    /// # Gradient
    /// ∂/∂x[log₁₀(x)] = 1 / (x × ln(10))
    ///
    /// # Domain
    /// Defined for x > 0. Returns NaN for x ≤ 0.
    pub fn log10(self) -> Self {
        self.unary_op(&Expr::Log10)
    }

    /// Natural logarithm of 1 plus x: ln(1 + x)
    ///
    /// Numerically stable computation of ln(1 + x) for small x.
    /// For |x| < 1e-5, uses Taylor series to avoid catastrophic cancellation.
    ///
    /// # Gradient
    /// ∂/∂x[ln(1 + x)] = 1 / (1 + x)
    ///
    /// # Domain
    /// Defined for x > -1. Returns NaN for x ≤ -1.
    pub fn ln_1p(self) -> Self {
        self.unary_op(&Expr::Ln1p)
    }

    /// Cube root: ∛x
    ///
    /// Computes the cube root of x. Unlike square root, defined for negative x.
    ///
    /// # Gradient
    /// ∂/∂x[∛x] = 1 / (3 × ∛(x²))
    pub fn cbrt(self) -> Self {
        self.unary_op(&Expr::Cbrt)
    }

    /// Hyperbolic sine: sinh(x)
    ///
    /// Computes (exp(x) - exp(-x)) / 2.
    /// Uses numerically stable implementation for large |x|.
    ///
    /// # Gradient
    /// ∂/∂x[sinh(x)] = cosh(x)
    pub fn sinh(self) -> Self {
        self.unary_op(&Expr::Sinh)
    }

    /// Hyperbolic cosine: cosh(x)
    ///
    /// Computes (exp(x) + exp(-x)) / 2.
    /// Uses numerically stable implementation for large |x|.
    ///
    /// # Gradient
    /// ∂/∂x[cosh(x)] = sinh(x)
    pub fn cosh(self) -> Self {
        self.unary_op(&Expr::Cosh)
    }

    /// Hyperbolic tangent: tanh(x)
    ///
    /// Computes sinh(x) / cosh(x).
    /// Uses numerically stable implementation avoiding overflow.
    ///
    /// # Gradient
    /// ∂/∂x[tanh(x)] = 1 - tanh²(x)
    pub fn tanh(self) -> Self {
        self.unary_op(&Expr::Tanh)
    }

    /// Floor function: ⌊x⌋
    ///
    /// Returns the largest integer less than or equal to x.
    ///
    /// # Gradient
    /// Zero everywhere except at integer points (undefined).
    /// Treated as zero for automatic differentiation.
    pub fn floor(self) -> Self {
        self.unary_op(&Expr::Floor)
    }

    /// Ceiling function: ⌈x⌉
    ///
    /// Returns the smallest integer greater than or equal to x.
    ///
    /// # Gradient
    /// Zero everywhere except at integer points (undefined).
    /// Treated as zero for automatic differentiation.
    pub fn ceil(self) -> Self {
        self.unary_op(&Expr::Ceil)
    }

    /// Round to nearest integer: round(x)
    ///
    /// Rounds x to the nearest integer, with ties rounded away from zero.
    ///
    /// # Gradient
    /// Zero everywhere except at half-integer points (undefined).
    /// Treated as zero for automatic differentiation.
    pub fn round(self) -> Self {
        self.unary_op(&Expr::Round)
    }

    /// Truncate towards zero: trunc(x)
    ///
    /// Removes the fractional part, rounding towards zero.
    ///
    /// # Gradient
    /// Zero everywhere except at integer points (undefined).
    /// Treated as zero for automatic differentiation.
    pub fn trunc(self) -> Self {
        self.unary_op(&Expr::Trunc)
    }

    /// Fractional part: fract(x)
    ///
    /// Returns x - trunc(x), the fractional part of x.
    ///
    /// # Gradient
    /// 1.0 everywhere except at integer points (undefined).
    /// Treated as 1.0 for automatic differentiation.
    pub fn fract(self) -> Self {
        self.unary_op(&Expr::Fract)
    }

    /// Sigmoid function: 1 / (1 + exp(-x))
    ///
    /// Numerically stable implementation avoiding overflow for large |x|.
    /// Commonly used in machine learning and statistics.
    ///
    /// # Gradient
    /// ∂/∂x[sigmoid(x)] = sigmoid(x) × (1 - sigmoid(x))
    pub fn sigmoid(self) -> Self {
        self.unary_op(&Expr::Sigmoid)
    }

    /// Digamma function: ψ(x) = d/dx[ln(Γ(x))]
    ///
    /// The logarithmic derivative of the gamma function.
    /// Essential for gradients of log-gamma and related functions.
    ///
    /// # Algorithm
    /// Uses asymptotic expansion for large x and recurrence for small x.
    ///
    /// # Domain
    /// Defined for x > 0. Returns NaN for x ≤ 0.
    pub fn digamma(self) -> Self {
        self.unary_op(&Expr::Digamma)
    }

    /// Two-argument arctangent: atan2(y, x)
    ///
    /// Computes the angle θ such that x = r×cos(θ) and y = r×sin(θ).
    /// Returns values in [-π, π], handling all quadrants correctly.
    ///
    /// # Gradient
    /// ∂/∂y[atan2(y, x)] = x / (x² + y²)
    /// ∂/∂x[atan2(y, x)] = -y / (x² + y²)
    pub fn atan2(self, x: Self) -> Self {
        self.binary_op(x, &Expr::Atan2)
    }

    /// Copy sign: copysign(magnitude, sign)
    ///
    /// Returns a value with the magnitude of self and the sign of sign.
    ///
    /// # Gradient
    /// ∂/∂magnitude[copysign(magnitude, sign)] = sign(sign)
    /// ∂/∂sign[copysign(magnitude, sign)] = 0
    pub fn copysign(self, sign: Self) -> Self {
        self.binary_op(sign, &Expr::Copysign)
    }

    /// Apply a unary operation to this value.
    ///
    /// In execution mode, this applies the operation directly to the f64 value.
    /// In recording mode, this creates a new graph node with the operation.
    pub(crate) fn unary_op(self, expr: &Expr) -> Self {
        match self.0 {
            TrackedValueImpl::Immediate(val) => {
                // Execute operation directly on f64 value
                let result = apply_unary_immediate(expr, val);
                Self(TrackedValueImpl::Immediate(result))
            }
            TrackedValueImpl::Expr(input_node) => {
                // Use safe thread-local builder access
                use crate::api::context::THREAD_LOCAL_BUILDER;
                THREAD_LOCAL_BUILDER.with(|tl| {
                    let mut tl_guard = tl.borrow_mut();
                    if let Some(ref mut builder) = tl_guard.as_mut() {
                        let result_node = builder.add_expression(expr.clone(), vec![input_node]);
                        Self(TrackedValueImpl::Expr(result_node))
                    } else {
                        panic!("GraphBuilder required for recording mode - ensure you're inside record_program()")
                    }
                })
            }
        }
    }

    /// Apply a binary operation to two values.
    ///
    /// Handles mixed operations (Value + f64, f64 + Value) by converting to Value first.
    pub(crate) fn binary_op(self, other: Self, expr: &Expr) -> Self {
        match (self.0, other.0) {
            (TrackedValueImpl::Immediate(a), TrackedValueImpl::Immediate(b)) => {
                // Execute operation directly on f64 values
                let result = apply_binary_immediate(expr, a, b);
                Self(TrackedValueImpl::Immediate(result))
            }
            (TrackedValueImpl::Expr(a), TrackedValueImpl::Expr(b)) => {
                // Use safe thread-local builder access
                use crate::api::context::THREAD_LOCAL_BUILDER;
                THREAD_LOCAL_BUILDER.with(|tl| {
                    let mut tl_guard = tl.borrow_mut();
                    if let Some(ref mut builder) = tl_guard.as_mut() {
                        let result_node = builder.add_expression(expr.clone(), vec![a, b]);
                        Self(TrackedValueImpl::Expr(result_node))
                    } else {
                        panic!("GraphBuilder required for recording mode - ensure you're inside record_program()")
                    }
                })
            }
            (TrackedValueImpl::Immediate(val), TrackedValueImpl::Expr(node)) => {
                // Use safe thread-local builder access
                use crate::api::context::THREAD_LOCAL_BUILDER;
                THREAD_LOCAL_BUILDER.with(|tl| {
                    let mut tl_guard = tl.borrow_mut();
                    if let Some(ref mut builder) = tl_guard.as_mut() {
                        let const_node = builder.add_expression(Expr::Constant(val), vec![]);
                        let result_node = builder.add_expression(expr.clone(), vec![const_node, node]);
                        Self(TrackedValueImpl::Expr(result_node))
                    } else {
                        panic!("GraphBuilder required for mixed operations")
                    }
                })
            }
            (TrackedValueImpl::Expr(node), TrackedValueImpl::Immediate(val)) => {
                // Use safe thread-local builder access
                use crate::api::context::THREAD_LOCAL_BUILDER;
                THREAD_LOCAL_BUILDER.with(|tl| {
                    let mut tl_guard = tl.borrow_mut();
                    if let Some(ref mut builder) = tl_guard.as_mut() {
                        let const_node = builder.add_expression(Expr::Constant(val), vec![]);
                        let result_node = builder.add_expression(expr.clone(), vec![node, const_node]);
                        Self(TrackedValueImpl::Expr(result_node))
                    } else {
                        panic!("GraphBuilder required for mixed operations")
                    }
                })
            }
        }
    }

    /// Apply a ternary operation to three values.
    pub(crate) fn ternary_op(self, second: Self, third: Self, expr: &Expr) -> Self {
        match (self.0, second.0, third.0) {
            (TrackedValueImpl::Immediate(a), TrackedValueImpl::Immediate(b), TrackedValueImpl::Immediate(c)) => {
                // Execute operation directly on f64 values
                let result = apply_ternary_immediate(expr, a, b, c);
                Self(TrackedValueImpl::Immediate(result))
            }
            (TrackedValueImpl::Expr(a), TrackedValueImpl::Expr(b), TrackedValueImpl::Expr(c)) => {
                // Use safe thread-local builder access
                use crate::api::context::THREAD_LOCAL_BUILDER;
                THREAD_LOCAL_BUILDER.with(|tl| {
                    let mut tl_guard = tl.borrow_mut();
                    if let Some(ref mut builder) = tl_guard.as_mut() {
                        let result_node = builder.add_expression(expr.clone(), vec![a, b, c]);
                        Self(TrackedValueImpl::Expr(result_node))
                    } else {
                        panic!("GraphBuilder required for recording mode - ensure you're inside record_program()")
                    }
                })
            }
            _ => panic!("Cannot mix immediate and node values in ternary operations"),
        }
    }
}

// Implement standard Rust operators for natural mathematical expressions

impl Add for TrackedValue {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        self.binary_op(other, &Expr::Add)
    }
}

impl Sub for TrackedValue {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self.binary_op(other, &Expr::Sub)
    }
}

impl Mul for TrackedValue {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        self.binary_op(other, &Expr::Mul)
    }
}

impl Div for TrackedValue {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        self.binary_op(other, &Expr::Div)
    }
}

impl Neg for TrackedValue {
    type Output = Self;

    fn neg(self) -> Self {
        self.unary_op(&Expr::Neg)
    }
}

// Support mixed operations with f64

impl Add<f64> for TrackedValue {
    type Output = Self;

    fn add(self, other: f64) -> Self {
        self + Self::immediate(other)
    }
}

impl Add<TrackedValue> for f64 {
    type Output = TrackedValue;

    fn add(self, other: TrackedValue) -> TrackedValue {
        TrackedValue::immediate(self) + other
    }
}

impl Sub<f64> for TrackedValue {
    type Output = Self;

    fn sub(self, other: f64) -> Self {
        self - Self::immediate(other)
    }
}

impl Sub<TrackedValue> for f64 {
    type Output = TrackedValue;

    fn sub(self, other: TrackedValue) -> TrackedValue {
        TrackedValue::immediate(self) - other
    }
}

impl Mul<f64> for TrackedValue {
    type Output = Self;

    fn mul(self, other: f64) -> Self {
        self * Self::immediate(other)
    }
}

impl Mul<TrackedValue> for f64 {
    type Output = TrackedValue;

    fn mul(self, other: TrackedValue) -> TrackedValue {
        TrackedValue::immediate(self) * other
    }
}

impl Div<f64> for TrackedValue {
    type Output = Self;

    fn div(self, other: f64) -> Self {
        self / Self::immediate(other)
    }
}

impl Div<TrackedValue> for f64 {
    type Output = TrackedValue;

    fn div(self, other: TrackedValue) -> TrackedValue {
        TrackedValue::immediate(self) / other
    }
}

/// Apply a unary operation to an immediate f64 value.
fn apply_unary_immediate(op: &Expr, val: f64) -> f64 {
    match op {
        Expr::Neg => -val,
        Expr::Exp => val.exp(),
        Expr::Exp2 => val.exp2(),
        Expr::ExpM1 => val.exp_m1(),
        Expr::Log => val.ln(),
        Expr::Log2 => val.log2(),
        Expr::Log10 => val.log10(),
        Expr::Ln1p => val.ln_1p(),
        Expr::Sqrt => val.sqrt(),
        Expr::Cbrt => val.cbrt(),
        Expr::Inv => 1.0 / val,
        Expr::Signum => val.signum(),
        Expr::Sin => val.sin(),
        Expr::Cos => val.cos(),
        Expr::Tan => val.tan(),
        Expr::LogGamma => aleator_math::log_gamma(val),
        Expr::Abs => val.abs(),
        _ => panic!("Unsupported unary operation: {op:?}"),
    }
}

/// Apply a binary operation to immediate f64 values.
fn apply_binary_immediate(op: &Expr, a: f64, b: f64) -> f64 {
    match op {
        Expr::Add => a + b,
        Expr::Sub => a - b,
        Expr::Mul => a * b,
        Expr::Div => a / b,
        Expr::Pow => a.powf(b),
        Expr::Max => a.max(b),
        Expr::Min => a.min(b),
        _ => panic!("Unsupported binary operation: {op:?}"),
    }
}

/// Apply a ternary operation to immediate f64 values.
fn apply_ternary_immediate(op: &Expr, a: f64, b: f64, c: f64) -> f64 {
    match op {
        Expr::MulAdd => a.mul_add(b, c), // a * b + c
        _ => panic!("Unsupported ternary operation: {op:?}"),
    }
}

macro_rules! impl_from_numeric {
    ($($t:ty),*) => {
        $(
            impl From<$t> for TrackedValue {
                fn from(val: $t) -> Self {
                    Self(TrackedValueImpl::Immediate(val as f64))
                }
            }
        )*
    };
}

impl_from_numeric!(i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_immediate_arithmetic() {
        let a = TrackedValue::immediate(3.0);
        let b = TrackedValue::immediate(4.0);

        let sum = a + b;
        assert_eq!(sum.into_immediate(), 7.0);

        let product = a * b;
        assert_eq!(product.into_immediate(), 12.0);

        let neg = -a;
        assert_eq!(neg.into_immediate(), -3.0);
    }

    #[test]
    fn test_immediate_math_functions() {
        let x = TrackedValue::immediate(2.0);

        let exp_x = x.unary_op(&Expr::Exp);
        assert!((exp_x.into_immediate() - 2.0_f64.exp()).abs() < 1e-10);

        let sqrt_x = x.unary_op(&Expr::Sqrt);
        assert!((sqrt_x.into_immediate() - 2.0_f64.sqrt()).abs() < 1e-10);
    }

    #[test]
    fn test_value_type_checks() {
        let immediate = TrackedValue::immediate(42.0);
        let node = TrackedValue::expr(ExprId(0));

        assert!(immediate.is_immediate());
        assert!(!immediate.is_node());

        assert!(!node.is_immediate());
        assert!(node.is_node());
    }

    #[test]
    fn test_from_f64_conversion() {
        let val: TrackedValue = 3.1.into();
        assert!(val.is_immediate());
        assert_eq!(val.into_immediate(), 3.1);
    }

    #[test]
    fn test_mul_add_immediate() {
        let x = TrackedValue::immediate(2.0);
        let a = TrackedValue::immediate(3.0);
        let b = TrackedValue::immediate(4.0);

        let result = x.mul_add(a, b);
        assert_eq!(result.into_immediate(), 10.0); // 2 * 3 + 4 = 10
    }

    #[test]
    fn test_abs_immediate() {
        let pos = TrackedValue::immediate(5.0);
        let neg = TrackedValue::immediate(-3.0);

        let abs_pos = pos.abs();
        let abs_neg = neg.abs();

        assert_eq!(abs_pos.into_immediate(), 5.0);
        assert_eq!(abs_neg.into_immediate(), 3.0);
    }
}
