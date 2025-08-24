//! Selection and comparison operations for the Value wrapper.
//!
//! This module provides min, max, and clamp operations with automatic
//! differentiation support. These operations have discontinuous gradients
//! at branch points, which we handle using subgradients.

use super::TrackedValue;
use crate::infrastructure::ir::OpType;

impl TrackedValue {
    /// Maximum of two values: max(self, other)
    ///
    /// # Gradient
    /// Uses subgradient: gradient flows to the larger input.
    /// ∂/∂x[max(x, y)] = 1 if x > y, 0 if x < y, undefined at x = y
    pub fn max(self, other: Self) -> Self {
        self.binary_op(other, &OpType::Max)
    }

    /// Minimum of two values: min(self, other)
    ///
    /// # Gradient
    /// Uses subgradient: gradient flows to the smaller input.
    /// ∂/∂x[min(x, y)] = 1 if x < y, 0 if x > y, undefined at x = y
    pub fn min(self, other: Self) -> Self {
        self.binary_op(other, &OpType::Min)
    }

    /// Clamp value to range: clamp(self, min, max)
    ///
    /// Returns min if self < min, max if self > max, otherwise self.
    ///
    /// # Gradient
    /// ∂/∂x[clamp(x, a, b)] = 1 if a < x < b, 0 otherwise
    pub fn clamp(self, min: Self, max: Self) -> Self {
        // Implement as max(min, min(max, self))
        let clamped_max = self.min(max);
        clamped_max.max(min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_max_immediate() {
        let a = TrackedValue::immediate(3.0);
        let b = TrackedValue::immediate(5.0);
        let result = a.max(b);

        assert_eq!(result.into_immediate(), 5.0);
    }

    #[test]
    fn test_min_immediate() {
        let a = TrackedValue::immediate(3.0);
        let b = TrackedValue::immediate(5.0);
        let result = a.min(b);

        assert_eq!(result.into_immediate(), 3.0);
    }

    #[test]
    fn test_clamp_immediate() {
        // Test value within range
        let x = TrackedValue::immediate(5.0);
        let min_val = TrackedValue::immediate(0.0);
        let max_val = TrackedValue::immediate(10.0);
        let result = x.clamp(min_val, max_val);
        assert_eq!(result.into_immediate(), 5.0);

        // Test value below range
        let x = TrackedValue::immediate(-5.0);
        let min_val = TrackedValue::immediate(0.0);
        let max_val = TrackedValue::immediate(10.0);
        let result = x.clamp(min_val, max_val);
        assert_eq!(result.into_immediate(), 0.0);

        // Test value above range
        let x = TrackedValue::immediate(15.0);
        let min_val = TrackedValue::immediate(0.0);
        let max_val = TrackedValue::immediate(10.0);
        let result = x.clamp(min_val, max_val);
        assert_eq!(result.into_immediate(), 10.0);
    }

    #[test]
    fn test_max_min_properties() {
        let a = TrackedValue::immediate(3.0);
        let b = TrackedValue::immediate(5.0);

        // max(a, b) + min(a, b) = a + b
        let max_val = a.max(b);
        let min_val = a.min(b);
        let sum = max_val + min_val;

        let expected = a + b;
        assert!((sum.into_immediate() - expected.into_immediate()).abs() < 1e-10);
    }
}
