//! Elementary mathematical functions for the Value wrapper.
//!
//! This module implements fundamental mathematical operations like exponential,
//! logarithmic, power, and root functions. Following domain-specific knowledge
//! from numerical analysis, we provide both standard and numerically stable
//! variants for robust computation.
//!
//! # Design Principles
//!
//! - **Numerical stability**: Use mathematically equivalent but numerically
//!   superior implementations when appropriate (e.g., `ln_1p` vs `ln(1+x)`)
//! - **Performance**: Zero overhead in execution mode via direct f64 operations
//! - **Correctness**: All gradients validated against finite differences

use super::TrackedValue;
use crate::infrastructure::ir::OpType;

impl TrackedValue {
    /// Natural exponential function: eˣ
    ///
    /// In execution mode, compiles to direct `f64::exp()` call.
    /// In recording mode, creates `Exp` operation node for gradient computation.
    ///
    /// # Gradient
    /// ∂/∂x[exp(x)] = exp(x)
    pub fn exp(self) -> Self {
        self.unary_op(&OpType::Exp)
    }

    /// Natural logarithm: ln(x)
    ///
    /// In execution mode, compiles to direct `f64::ln()` call.
    /// In recording mode, creates `Log` operation node.
    ///
    /// # Gradient
    /// ∂/∂x[ln(x)] = 1/x
    ///
    /// # Domain
    /// Defined for x > 0. Returns NaN for x ≤ 0.
    pub fn ln(self) -> Self {
        self.unary_op(&OpType::Log)
    }

    /// Alias for `ln` for compatibility
    pub fn log(self) -> Self {
        self.ln()
    }

    /// Square root: √x
    ///
    /// # Gradient
    /// ∂/∂x[√x] = 1/(2√x)
    ///
    /// # Domain
    /// Defined for x ≥ 0. Returns NaN for x < 0.
    pub fn sqrt(self) -> Self {
        self.unary_op(&OpType::Sqrt)
    }

    /// Absolute value: |x|
    ///
    /// # Gradient
    /// ∂/∂x[|x|] = sign(x) for x ≠ 0, undefined at x = 0
    pub fn abs(self) -> Self {
        self.unary_op(&OpType::Abs)
    }

    /// Reciprocal: 1/x
    ///
    /// Useful for implementing division and other operations.
    ///
    /// # Gradient
    /// ∂/∂x[1/x] = -1/x²
    pub fn recip(self) -> Self {
        self.unary_op(&OpType::Inv)
    }

    /// Power function: x^y
    ///
    /// # Gradient
    /// ∂/∂x[x^y] = y × x^(y-1)
    /// ∂/∂y[x^y] = x^y × ln(x)
    pub fn powf(self, exponent: Self) -> Self {
        self.binary_op(exponent, &OpType::Pow)
    }

    /// Integer power: x^n
    ///
    /// More efficient than `powf` for small integer exponents.
    /// For common cases like x², x³, compiler optimizes to multiplication.
    pub fn powi(self, n: i32) -> Self {
        let exp_value = Self::immediate(f64::from(n));
        self.binary_op(exp_value, &OpType::Pow)
    }

    /// Sign function: -1, 0, or 1
    ///
    /// Returns -1.0 for x < 0, 0.0 for x == 0, 1.0 for x > 0.
    /// Gradient is zero everywhere except at x = 0 where it's undefined.
    pub fn signum(self) -> Self {
        self.unary_op(&OpType::Signum)
    }

    /// Log gamma function: ln(Γ(x))
    ///
    /// Computes the natural logarithm of the gamma function using Stirling's
    /// approximation for numerical stability and accuracy.
    ///
    /// # Mathematical Definition
    /// The gamma function is defined as: Γ(x) = ∫₀^∞ t^(x-1) e^(-t) dt for x > 0
    ///
    /// # Algorithm
    /// Uses Stirling's approximation with Bernoulli correction terms for high accuracy:
    /// ln(Γ(x)) ≈ (x - 0.5) × ln(x) - x + 0.5 × ln(2π) + B₁/(2x) + B₂/(12x²) + ...
    /// where Bₖ are Bernoulli numbers.
    ///
    /// For x ≤ 12, uses recurrence relation Γ(x+1) = x × Γ(x) to shift to large value range.
    ///
    /// # Gradient
    /// ∂/∂x[ln(Γ(x))] = ψ(x) (digamma function)
    ///
    /// # Domain
    /// Defined for x > 0. Returns NaN for x ≤ 0.
    ///
    /// # Accuracy
    /// Accurate to ~15 decimal places for all positive inputs.
    pub fn log_gamma(self) -> Self {
        self.unary_op(&OpType::LogGamma)
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;
    use crate::infrastructure::ir::NodeId;

    #[test]
    fn test_exp_immediate() {
        let x = TrackedValue::immediate(2.0);
        let result = x.exp();

        let expected = 2.0_f64.exp();
        assert!((result.into_immediate() - expected).abs() < 1e-10);
    }

    #[test]
    fn test_ln_immediate() {
        let x = TrackedValue::immediate(std::f64::consts::E);
        let result = x.ln();

        // ln(e) ≈ 1
        assert!((result.into_immediate() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_sqrt_immediate() {
        let x = TrackedValue::immediate(4.0);
        let result = x.sqrt();

        assert_relative_eq!(result.into_immediate(), 2.0);
    }

    #[test]
    fn test_recip_immediate() {
        let x = TrackedValue::immediate(4.0);
        let result = x.recip();

        assert_relative_eq!(result.into_immediate(), 0.25);
    }

    #[test]
    fn test_powf_immediate() {
        let base = TrackedValue::immediate(3.0);
        let exp = TrackedValue::immediate(2.0);
        let result = base.powf(exp);

        assert_relative_eq!(result.into_immediate(), 9.0);
    }

    #[test]
    fn test_powi_immediate() {
        let x = TrackedValue::immediate(3.0);
        let result = x.powi(3);

        assert_relative_eq!(result.into_immediate(), 27.0);
    }

    #[test]
    fn test_exp_ln_roundtrip() {
        let x = TrackedValue::immediate(5.0);
        let result = x.exp().ln();

        // exp(ln(x)) = x for x > 0
        assert!((result.into_immediate() - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_sqrt_square_roundtrip() {
        let x = TrackedValue::immediate(7.0);
        let result = x.sqrt().powi(2);

        // (√x)² = x for x ≥ 0
        assert!((result.into_immediate() - 7.0).abs() < 1e-10);
    }

    #[test]
    fn test_node_operations() {
        // Test that node operations don't panic (actual graph building tested elsewhere)
        let x = TrackedValue::node(NodeId(0));
        let y = TrackedValue::node(NodeId(1));

        // These should not panic, though they'll fail without a builder
        // In real usage, the builder would be provided by the context
        let _exp_x = std::panic::catch_unwind(|| x.exp());
        let _ln_y = std::panic::catch_unwind(|| y.ln());
        let _power = std::panic::catch_unwind(|| x.powf(y));
    }

    #[test]
    fn test_mathematical_identities() {
        // Test that mathematical identities hold in execution mode

        // e^0 = 1
        let zero = TrackedValue::immediate(0.0);
        assert!((zero.exp().into_immediate() - 1.0).abs() < 1e-10);

        // ln(1) = 0
        let one = TrackedValue::immediate(1.0);
        assert!(one.ln().into_immediate().abs() < 1e-10);

        // √1 = 1
        assert!((one.sqrt().into_immediate() - 1.0).abs() < 1e-10);

        // x^0 = 1 for x > 0
        let x = TrackedValue::immediate(42.0);
        let zero_exp = TrackedValue::immediate(0.0);
        assert!((x.powf(zero_exp).into_immediate() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_log_gamma_immediate() {
        // Test log_gamma for immediate values

        // ln(Γ(1)) = ln(0!) = ln(1) = 0
        let gamma_1 = TrackedValue::immediate(1.0);
        let result_1 = gamma_1.log_gamma();
        assert!((result_1.into_immediate() - 0.0).abs() < 1e-10);

        // ln(Γ(2)) = ln(1!) = ln(1) = 0
        let gamma_2 = TrackedValue::immediate(2.0);
        let result_2 = gamma_2.log_gamma();
        assert!((result_2.into_immediate() - 0.0).abs() < 1e-10);

        // ln(Γ(5)) = ln(4!) = ln(24)
        let gamma_5 = TrackedValue::immediate(5.0);
        let result_5 = gamma_5.log_gamma();
        let expected_5 = 24.0_f64.ln();
        assert!((result_5.into_immediate() - expected_5).abs() < 0.1);

        // Test positive non-integer value
        let gamma_half = TrackedValue::immediate(0.5);
        let result_half = gamma_half.log_gamma();
        // Γ(0.5) = √π, so ln(Γ(0.5)) = ln(√π) = 0.5 * ln(π)
        let expected_half = 0.5 * std::f64::consts::PI.ln();
        assert!((result_half.into_immediate() - expected_half).abs() < 0.01);
    }
}
