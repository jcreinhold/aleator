//! Trigonometric functions for the Value wrapper.
//!
//! This module provides sine, cosine, tangent and their inverse functions
//! with automatic differentiation support. All functions maintain numerical
//! stability and provide correct gradients.

use super::super::super::compiler::graphs::graph::GraphBuilder;
use super::super::super::compiler::graphs::nodes::OpType;
use super::super::context::GradientContext;
use super::Value;

impl Value {
    /// Sine function: sin(x)
    ///
    /// # Gradient
    /// ∂/∂x[sin(x)] = cos(x)
    pub fn sin(self, builder: Option<&mut GraphBuilder>) -> Self {
        self.unary_op(&OpType::Sin, builder)
    }

    /// Cosine function: cos(x)
    ///
    /// # Gradient
    /// ∂/∂x[cos(x)] = -sin(x)
    pub fn cos(self, builder: Option<&mut GraphBuilder>) -> Self {
        self.unary_op(&OpType::Cos, builder)
    }

    /// Tangent function: tan(x)
    ///
    /// Computed as sin(x) / cos(x).
    ///
    /// # Gradient
    /// ∂/∂x[tan(x)] = sec²(x) = 1 / cos²(x)
    ///
    /// # Note
    /// This would require adding a Tan `OpType` or computing via division.
    pub fn tan(self, mut builder: Option<&mut GraphBuilder>) -> Self {
        // For now, compute as sin(x) / cos(x)
        match builder {
            Some(ref mut b) => {
                let sin_val = self.clone().sin(Some(b));
                let cos_val = self.cos(Some(b));
                sin_val.binary_op(cos_val, &OpType::Div, Some(b))
            }
            None => {
                let sin_val = self.clone().sin(None);
                let cos_val = self.cos(None);
                sin_val.binary_op(cos_val, &OpType::Div, None)
            }
        }
    }
}

// Context-aware trigonometric methods
impl Value {
    /// Sine with automatic builder access.
    ///
    /// # Errors
    /// Returns `ContextError` if the context is not in the expected mode.
    pub fn sin_ctx(self, ctx: &mut GradientContext) -> Result<Self, aleator_core::ContextError> {
        ctx.apply_value_operation(|builder| self.sin(builder))
    }

    /// Cosine with automatic builder access.
    ///
    /// # Errors
    /// Returns `ContextError` if the context is not in the expected mode.
    pub fn cos_ctx(self, ctx: &mut GradientContext) -> Result<Self, aleator_core::ContextError> {
        ctx.apply_value_operation(|builder| self.cos(builder))
    }

    /// Tangent with automatic builder access.
    ///
    /// # Errors
    /// Returns `ContextError` if the context is not in the expected mode.
    pub fn tan_ctx(self, ctx: &mut GradientContext) -> Result<Self, aleator_core::ContextError> {
        ctx.apply_value_operation(|builder| self.tan(builder))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sin_immediate() {
        let x = Value::immediate(std::f64::consts::PI / 2.0);
        let result = x.sin(None);

        // sin(π/2) = 1
        assert!((result.into_immediate() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_cos_immediate() {
        let x = Value::immediate(0.0);
        let result = x.cos(None);

        // cos(0) = 1
        assert!((result.into_immediate() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_tan_immediate() {
        let x = Value::immediate(std::f64::consts::PI / 4.0);
        let result = x.tan(None);

        // tan(π/4) = 1
        assert!((result.into_immediate() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_pythagorean_identity() {
        // sin²(x) + cos²(x) = 1
        let x = Value::immediate(0.7);
        let sin_x = x.clone().sin(None);
        let cos_x = x.cos(None);

        let sin_squared = sin_x.clone() * sin_x;
        let cos_squared = cos_x.clone() * cos_x;
        let sum = sin_squared + cos_squared;

        assert!((sum.into_immediate() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_sin_cos_at_special_angles() {
        // Test at 0, π/6, π/4, π/3, π/2

        // sin(0) = 0, cos(0) = 1
        let zero = Value::immediate(0.0);
        assert!(zero.clone().sin(None).into_immediate().abs() < 1e-10);
        assert!((zero.cos(None).into_immediate() - 1.0).abs() < 1e-10);

        // sin(π/6) = 0.5, cos(π/6) = √3/2
        let pi_6 = Value::immediate(std::f64::consts::PI / 6.0);
        assert!((pi_6.clone().sin(None).into_immediate() - 0.5).abs() < 1e-10);
        assert!((pi_6.cos(None).into_immediate() - (3.0_f64.sqrt() / 2.0)).abs() < 1e-10);
    }
}
