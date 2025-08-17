//! Selection and comparison operations for the Value wrapper.
//!
//! This module provides min, max, and clamp operations with automatic
//! differentiation support. These operations have discontinuous gradients
//! at branch points, which we handle using subgradients.

use super::super::super::compiler::graphs::graph::GraphBuilder;
use super::super::super::compiler::graphs::nodes::OpType;
use super::super::context::GradientContext;
use super::Value;

impl Value {
    /// Maximum of two values: max(self, other)
    ///
    /// # Gradient
    /// Uses subgradient: gradient flows to the larger input.
    /// ∂/∂x[max(x, y)] = 1 if x > y, 0 if x < y, undefined at x = y
    ///
    /// # Note
    /// This requires adding Max to `OpType` or implementing via conditional logic.
    pub fn max(self, other: Self, builder: Option<&mut GraphBuilder>) -> Self {
        self.binary_op(other, &OpType::Max, builder)
    }

    /// Minimum of two values: min(self, other)
    ///
    /// # Gradient
    /// Uses subgradient: gradient flows to the smaller input.
    /// ∂/∂x[min(x, y)] = 1 if x < y, 0 if x > y, undefined at x = y
    pub fn min(self, other: Self, builder: Option<&mut GraphBuilder>) -> Self {
        self.binary_op(other, &OpType::Min, builder)
    }

    /// Clamp value to range: clamp(self, min, max)
    ///
    /// Returns min if self < min, max if self > max, otherwise self.
    ///
    /// # Gradient
    /// ∂/∂x[clamp(x, a, b)] = 1 if a < x < b, 0 otherwise
    pub fn clamp(self, min: Self, max: Self, mut builder: Option<&mut GraphBuilder>) -> Self {
        // Implement as max(min, min(max, self))
        match builder {
            Some(ref mut b) => {
                let clamped_max = self.min(max, Some(b));
                clamped_max.max(min, Some(b))
            }
            None => {
                let clamped_max = self.min(max, None);
                clamped_max.max(min, None)
            }
        }
    }
}

// Context-aware selection methods
impl Value {
    /// Maximum with automatic builder access.
    ///
    /// # Errors
    /// Returns `ContextError` if the context is not in the expected mode.
    pub fn max_ctx(self, other: Self, ctx: &mut GradientContext) -> Result<Self, aleator_core::ContextError> {
        ctx.apply_value_operation(|builder| self.max(other, builder))
    }

    /// Minimum with automatic builder access.
    ///
    /// # Errors
    /// Returns `ContextError` if the context is not in the expected mode.
    pub fn min_ctx(self, other: Self, ctx: &mut GradientContext) -> Result<Self, aleator_core::ContextError> {
        ctx.apply_value_operation(|builder| self.min(other, builder))
    }

    /// Clamp with automatic builder access.
    ///
    /// # Errors
    /// Returns `ContextError` if the context is not in the expected mode.
    pub fn clamp_ctx(
        self,
        min: Self,
        max: Self,
        ctx: &mut GradientContext,
    ) -> Result<Self, aleator_core::ContextError> {
        ctx.apply_value_operation(|builder| self.clamp(min, max, builder))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_max_immediate() {
        let a = Value::immediate(3.0);
        let b = Value::immediate(5.0);
        let result = a.max(b, None);

        assert_eq!(result.into_immediate(), 5.0);
    }

    #[test]
    fn test_min_immediate() {
        let a = Value::immediate(3.0);
        let b = Value::immediate(5.0);
        let result = a.min(b, None);

        assert_eq!(result.into_immediate(), 3.0);
    }

    #[test]
    fn test_clamp_immediate() {
        // Test value within range
        let x = Value::immediate(5.0);
        let min_val = Value::immediate(0.0);
        let max_val = Value::immediate(10.0);
        let result = x.clamp(min_val, max_val, None);
        assert_eq!(result.into_immediate(), 5.0);

        // Test value below range
        let x = Value::immediate(-5.0);
        let min_val = Value::immediate(0.0);
        let max_val = Value::immediate(10.0);
        let result = x.clamp(min_val, max_val, None);
        assert_eq!(result.into_immediate(), 0.0);

        // Test value above range
        let x = Value::immediate(15.0);
        let min_val = Value::immediate(0.0);
        let max_val = Value::immediate(10.0);
        let result = x.clamp(min_val, max_val, None);
        assert_eq!(result.into_immediate(), 10.0);
    }

    #[test]
    fn test_max_min_properties() {
        let a = Value::immediate(3.0);
        let b = Value::immediate(5.0);

        // max(a, b) + min(a, b) = a + b
        let max_val = a.clone().max(b.clone(), None);
        let min_val = a.clone().min(b.clone(), None);
        let sum = max_val + min_val;

        let expected = a + b;
        assert!((sum.into_immediate() - expected.into_immediate()).abs() < 1e-10);
    }
}
