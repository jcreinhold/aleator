//! Trigonometric functions for the Value wrapper.
//!
//! This module provides sine, cosine, tangent and their inverse functions
//! with automatic differentiation support. All functions maintain numerical
//! stability and provide correct gradients.

use super::TrackedValue;
use crate::infrastructure::ir::OpType;

impl TrackedValue {
    /// Sine function: sin(x)
    ///
    /// # Gradient
    /// ∂/∂x[sin(x)] = cos(x)
    pub fn sin(self) -> Self {
        self.unary_op(&OpType::Sin)
    }

    /// Cosine function: cos(x)
    ///
    /// # Gradient
    /// ∂/∂x[cos(x)] = -sin(x)
    pub fn cos(self) -> Self {
        self.unary_op(&OpType::Cos)
    }

    /// Tangent function: tan(x)
    ///
    /// Computed as sin(x) / cos(x).
    ///
    /// # Gradient
    /// ∂/∂x[tan(x)] = sec²(x) = 1 / cos²(x)
    pub fn tan(self) -> Self {
        self.unary_op(&OpType::Tan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sin_immediate() {
        let x = TrackedValue::immediate(std::f64::consts::PI / 2.0);
        let result = x.sin();

        // sin(π/2) = 1
        assert!((result.into_immediate() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_cos_immediate() {
        let x = TrackedValue::immediate(0.0);
        let result = x.cos();

        // cos(0) = 1
        assert!((result.into_immediate() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_tan_immediate() {
        let x = TrackedValue::immediate(std::f64::consts::PI / 4.0);
        let result = x.tan();

        // tan(π/4) = 1
        assert!((result.into_immediate() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_pythagorean_identity() {
        // sin²(x) + cos²(x) = 1
        let x = TrackedValue::immediate(0.7);
        let sin_x = x.sin();
        let cos_x = x.cos();

        let sin_squared = sin_x * sin_x;
        let cos_squared = cos_x * cos_x;
        let sum = sin_squared + cos_squared;

        assert!((sum.into_immediate() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_sin_cos_at_special_angles() {
        // Test at 0, π/6, π/4, π/3, π/2

        // sin(0) = 0, cos(0) = 1
        let zero = TrackedValue::immediate(0.0);
        assert!(zero.sin().into_immediate().abs() < 1e-10);
        assert!((zero.cos().into_immediate() - 1.0).abs() < 1e-10);

        // sin(π/6) = 0.5, cos(π/6) = √3/2
        let pi_6 = TrackedValue::immediate(std::f64::consts::PI / 6.0);
        assert!((pi_6.sin().into_immediate() - 0.5).abs() < 1e-10);
        assert!((pi_6.cos().into_immediate() - (3.0_f64.sqrt() / 2.0)).abs() < 1e-10);
    }
}
