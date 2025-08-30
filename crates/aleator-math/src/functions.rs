//! Mathematical functions not available in the standard library.
//!
//! This module provides implementations of commonly needed functions
//! that are missing from Rust's standard library, with a focus on
//! numerical stability and performance.

/// Sigmoid function: 1 / (1 + exp(-x)).
///
/// Implements a numerically stable sigmoid that avoids overflow for
/// extreme positive and negative values.
///
/// # Numerical Stability
///
/// The naive implementation `1.0 / (1.0 + (-x).exp())` can overflow
/// for large negative x. This implementation uses different formulations
/// for positive and negative inputs to maintain stability across the
/// entire f64 range.
///
/// # Examples
///
/// ```
/// use aleator_math::sigmoid;
///
/// assert!((sigmoid(0.0) - 0.5).abs() < 1e-10);
/// assert!((sigmoid(10.0) - 1.0).abs() < 1e-4);
/// assert!(sigmoid(-10.0) < 1e-4);
/// ```
#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x > 0.0 {
        // For positive x: 1 / (1 + exp(-x))
        // Avoids exp(x) which could overflow
        let exp_neg_x = (-x).exp();
        1.0 / (1.0 + exp_neg_x)
    } else {
        // For negative x: exp(x) / (1 + exp(x))
        // Avoids exp(-x) which could overflow
        let exp_x = x.exp();
        exp_x / (1.0 + exp_x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sigmoid_symmetry() {
        let x = 2.5;
        assert!((sigmoid(x) + sigmoid(-x) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_sigmoid_bounds() {
        assert!(sigmoid(-100.0) > 0.0);
        assert!(sigmoid(-100.0) < 1e-10);
        assert!(sigmoid(100.0) <= 1.0); // May be exactly 1.0 due to precision
        assert!(sigmoid(100.0) > 1.0 - 1e-10);
    }

    #[test]
    fn test_sigmoid_midpoint() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-10);
    }
}
