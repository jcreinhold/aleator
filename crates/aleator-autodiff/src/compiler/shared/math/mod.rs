//! Mathematical utilities for automatic differentiation.
//!
//! The actual math implementations are in the JIT module.
//! This module only contains utility functions.

// distributions module removed - placeholder
pub mod special;

/// Numerical utilities.
pub mod numerical {
    /// Check if two floating point values are approximately equal.
    pub fn approx_equal(a: f64, b: f64, epsilon: f64) -> bool {
        (a - b).abs() < epsilon
    }

    /// Compute finite difference approximation of derivative.
    pub fn finite_difference<F>(f: F, x: f64, h: f64) -> f64
    where
        F: Fn(f64) -> f64,
    {
        (f(x + h) - f(x - h)) / (2.0 * h)
    }

    /// Check gradient correctness using finite differences.
    pub fn check_gradient<F, G>(f: F, grad: G, x: f64, epsilon: f64) -> bool
    where
        F: Fn(f64) -> f64,
        G: Fn(f64) -> f64,
    {
        let fd_grad = finite_difference(f, x, 1e-8);
        let analytical_grad = grad(x);
        approx_equal(fd_grad, analytical_grad, epsilon)
    }
}

#[cfg(test)]
mod tests {
    use super::numerical::*;

    #[test]
    fn test_approx_equal() {
        assert!(approx_equal(1.0, 1.0 + 1e-10, 1e-6));
        assert!(!approx_equal(1.0, 2.0, 1e-6));
    }

    #[test]
    fn test_finite_difference() {
        let f = |x: f64| x * x;
        let grad_at_2 = finite_difference(f, 2.0, 1e-8);
        assert!((grad_at_2 - 4.0).abs() < 1e-6);
    }
}
