//! Computation backend abstractions for Aleator.
//!
//! This module provides a trait-based abstraction over numerical computation,
//! enabling future integration with automatic differentiation libraries while
//! keeping the current implementation simple and dependency-free.
//!
//! # Design Philosophy
//!
//! The backend abstraction serves two purposes:
//! 1. **Zero-cost abstraction** for simple f64 computations (current)
//! 2. **Future extensibility** for autodiff backends like Burn (planned)
//!
//! # Example
//!
//! ```
//! use aleator_core::backend::{ComputationBackend, SimpleBackend};
//!
//! fn gaussian_log_pdf<B: ComputationBackend>(
//!     x: B::Scalar,
//!     mean: B::Scalar,
//!     std: B::Scalar,
//! ) -> B::Scalar {
//!     let z = B::div(B::sub(x, mean), std);
//!     let neg_half_z_squared = B::mul(B::from_f64(-0.5), B::mul(z, z));
//!     B::sub(
//!         neg_half_z_squared,
//!         B::add(
//!             B::log(std),
//!             B::from_f64((2.0 * std::f64::consts::PI).sqrt().ln()),
//!         ),
//!     )
//! }
//! ```

use core::fmt::Debug;

#[cfg(test)]
mod proptest;

/// Trait for computation backends supporting probabilistic operations.
///
/// This trait abstracts over numerical computation to enable different
/// backends (simple f64, autodiff, GPU, etc.) while maintaining a
/// consistent API.
///
/// # Type Safety
///
/// All operations are designed to be numerically stable and handle
/// edge cases appropriately. Implementations should document their
/// behavior for special values (NaN, infinity, etc.).
pub trait ComputationBackend: Send + Sync + Debug + 'static {
    /// The scalar type used for computations.
    ///
    /// Must support basic arithmetic and conversions.
    type Scalar: Copy + PartialOrd + Debug + Send + Sync;

    /// Vector type for batch operations.
    ///
    /// Used for operations on multiple values simultaneously.
    type Vector: Clone + Debug + Send + Sync;

    /// Convert from f64 to the backend's scalar type.
    ///
    /// # Panics
    ///
    /// May panic if the value cannot be represented in the target type.
    fn from_f64(x: f64) -> Self::Scalar;

    /// Convert from the backend's scalar type to f64.
    ///
    /// Used for interfacing with external libraries and displaying results.
    fn to_f64(x: Self::Scalar) -> f64;

    /// Addition: a + b
    fn add(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar;

    /// Subtraction: a - b
    fn sub(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar;

    /// Multiplication: a * b
    fn mul(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar;

    /// Division: a / b
    ///
    /// # Numerical Stability
    ///
    /// Implementations should handle division by zero appropriately,
    /// typically returning infinity with the appropriate sign.
    fn div(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar;

    /// Negation: -x
    fn neg(x: Self::Scalar) -> Self::Scalar;

    /// Exponential: e^x
    ///
    /// # Numerical Stability
    ///
    /// Should handle large positive values (returning infinity)
    /// and large negative values (returning 0) gracefully.
    fn exp(x: Self::Scalar) -> Self::Scalar;

    /// Natural logarithm: ln(x)
    ///
    /// # Numerical Stability
    ///
    /// - Returns NaN for negative inputs
    /// - Returns -infinity for zero
    /// - Handles subnormal numbers appropriately
    fn log(x: Self::Scalar) -> Self::Scalar;

    /// Square root: √x
    ///
    /// # Numerical Stability
    ///
    /// Returns NaN for negative inputs.
    fn sqrt(x: Self::Scalar) -> Self::Scalar;

    /// Power: x^y
    ///
    /// # Numerical Stability
    ///
    /// Handles special cases according to IEEE 754:
    /// - 0^0 = 1
    /// - x^0 = 1 for any x
    /// - 0^y = 0 for positive y
    /// - etc.
    fn pow(x: Self::Scalar, y: Self::Scalar) -> Self::Scalar;

    /// Absolute value: |x|
    fn abs(x: Self::Scalar) -> Self::Scalar;

    /// Sine: sin(x)
    fn sin(x: Self::Scalar) -> Self::Scalar;

    /// Cosine: cos(x)
    fn cos(x: Self::Scalar) -> Self::Scalar;

    /// Check if value is finite (not NaN or infinity).
    fn is_finite(x: Self::Scalar) -> bool;

    /// Check if value is NaN.
    fn is_nan(x: Self::Scalar) -> bool;

    /// Maximum of two values.
    ///
    /// Returns NaN if either input is NaN.
    fn max(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar;

    /// Minimum of two values.
    ///
    /// Returns NaN if either input is NaN.
    fn min(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar;

    /// Fused multiply-add: (a * b) + c
    ///
    /// More accurate than separate operations for floating-point.
    fn fma(a: Self::Scalar, b: Self::Scalar, c: Self::Scalar) -> Self::Scalar {
        Self::add(Self::mul(a, b), c)
    }

    /// Natural logarithm of 1 + x: ln(1 + x)
    ///
    /// More accurate than `log(1 + x)` for small x.
    fn log1p(x: Self::Scalar) -> Self::Scalar {
        Self::log(Self::add(Self::from_f64(1.0), x))
    }

    /// e^x - 1
    ///
    /// More accurate than `exp(x) - 1` for small x.
    fn expm1(x: Self::Scalar) -> Self::Scalar {
        Self::sub(Self::exp(x), Self::from_f64(1.0))
    }
}

/// Simple backend using f64 for all computations.
///
/// This is the default backend, providing zero-overhead abstractions
/// for standard floating-point arithmetic.
///
/// # Example
///
/// ```
/// use aleator_core::backend::{ComputationBackend, SimpleBackend};
///
/// let x = SimpleBackend::from_f64(2.0);
/// let y = SimpleBackend::from_f64(3.0);
/// let z = SimpleBackend::mul(x, y);
/// assert_eq!(SimpleBackend::to_f64(z), 6.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimpleBackend;

impl ComputationBackend for SimpleBackend {
    type Scalar = f64;
    type Vector = Vec<f64>;

    #[inline]
    fn from_f64(x: f64) -> Self::Scalar {
        x
    }

    #[inline]
    fn to_f64(x: Self::Scalar) -> f64 {
        x
    }

    #[inline]
    fn add(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar {
        a + b
    }

    #[inline]
    fn sub(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar {
        a - b
    }

    #[inline]
    fn mul(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar {
        a * b
    }

    #[inline]
    fn div(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar {
        a / b
    }

    #[inline]
    fn neg(x: Self::Scalar) -> Self::Scalar {
        -x
    }

    #[inline]
    fn exp(x: Self::Scalar) -> Self::Scalar {
        x.exp()
    }

    #[inline]
    fn log(x: Self::Scalar) -> Self::Scalar {
        x.ln()
    }

    #[inline]
    fn sqrt(x: Self::Scalar) -> Self::Scalar {
        x.sqrt()
    }

    #[inline]
    fn pow(x: Self::Scalar, y: Self::Scalar) -> Self::Scalar {
        x.powf(y)
    }

    #[inline]
    fn abs(x: Self::Scalar) -> Self::Scalar {
        x.abs()
    }

    #[inline]
    fn sin(x: Self::Scalar) -> Self::Scalar {
        x.sin()
    }

    #[inline]
    fn cos(x: Self::Scalar) -> Self::Scalar {
        x.cos()
    }

    #[inline]
    fn is_finite(x: Self::Scalar) -> bool {
        x.is_finite()
    }

    #[inline]
    fn is_nan(x: Self::Scalar) -> bool {
        x.is_nan()
    }

    #[inline]
    fn max(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar {
        if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
    }

    #[inline]
    fn min(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar {
        if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
    }

    #[inline]
    fn fma(a: Self::Scalar, b: Self::Scalar, c: Self::Scalar) -> Self::Scalar {
        a.mul_add(b, c)
    }

    #[inline]
    fn log1p(x: Self::Scalar) -> Self::Scalar {
        x.ln_1p()
    }

    #[inline]
    fn expm1(x: Self::Scalar) -> Self::Scalar {
        x.exp_m1()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_simple_backend_arithmetic() {
        let a = SimpleBackend::from_f64(2.0);
        let b = SimpleBackend::from_f64(3.0);

        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::add(a, b)),
            5.0,
            epsilon = f64::EPSILON
        );
        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::sub(a, b)),
            -1.0,
            epsilon = f64::EPSILON
        );
        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::mul(a, b)),
            6.0,
            epsilon = f64::EPSILON
        );
        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::div(a, b)),
            2.0 / 3.0,
            epsilon = f64::EPSILON
        );
        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::neg(a)),
            -2.0,
            epsilon = f64::EPSILON
        );
    }

    #[test]
    fn test_simple_backend_transcendental() {
        let x = SimpleBackend::from_f64(2.0);

        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::exp(x)),
            2.0_f64.exp(),
            epsilon = 1e-10
        );
        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::log(x)),
            2.0_f64.ln(),
            epsilon = 1e-10
        );
        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::sqrt(x)),
            2.0_f64.sqrt(),
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_simple_backend_edge_cases() {
        let zero = SimpleBackend::from_f64(0.0);
        let one = SimpleBackend::from_f64(1.0);
        let inf = SimpleBackend::from_f64(f64::INFINITY);
        let neg_inf = SimpleBackend::from_f64(f64::NEG_INFINITY);
        let nan = SimpleBackend::from_f64(f64::NAN);

        // Division by zero
        assert!(SimpleBackend::to_f64(SimpleBackend::div(one, zero)).is_infinite());
        assert!(SimpleBackend::to_f64(SimpleBackend::div(one, zero)) > 0.0);

        // Log of zero
        assert!(SimpleBackend::to_f64(SimpleBackend::log(zero)).is_infinite());
        assert!(SimpleBackend::to_f64(SimpleBackend::log(zero)) < 0.0);

        // Sqrt of negative
        let neg_one = SimpleBackend::from_f64(-1.0);
        assert!(SimpleBackend::is_nan(SimpleBackend::sqrt(neg_one)));

        // Special value checks
        assert!(SimpleBackend::is_finite(one));
        assert!(!SimpleBackend::is_finite(inf));
        assert!(!SimpleBackend::is_finite(neg_inf));
        assert!(!SimpleBackend::is_finite(nan));
        assert!(SimpleBackend::is_nan(nan));
        assert!(!SimpleBackend::is_nan(one));

        // Min/max with NaN
        assert!(SimpleBackend::is_nan(SimpleBackend::max(nan, one)));
        assert!(SimpleBackend::is_nan(SimpleBackend::min(nan, one)));
    }

    #[test]
    fn test_simple_backend_special_functions() {
        let small = SimpleBackend::from_f64(1e-10);

        // log1p should be more accurate than log(1 + x) for small x
        let log1p_result = SimpleBackend::to_f64(SimpleBackend::log1p(small));
        let naive_result = SimpleBackend::to_f64(SimpleBackend::log(SimpleBackend::add(
            SimpleBackend::from_f64(1.0),
            small,
        )));

        // Both should be close to the true value
        assert_relative_eq!(log1p_result, 1e-10, epsilon = 1e-15);
        assert_relative_eq!(naive_result, 1e-10, epsilon = 1e-10);

        // expm1 should be more accurate than exp(x) - 1 for small x
        let expm1_result = SimpleBackend::to_f64(SimpleBackend::expm1(small));
        assert_relative_eq!(expm1_result, 1e-10, epsilon = 1e-15);
    }

    #[test]
    fn test_simple_backend_fma() {
        let a = SimpleBackend::from_f64(2.0);
        let b = SimpleBackend::from_f64(3.0);
        let c = SimpleBackend::from_f64(4.0);

        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::fma(a, b, c)),
            10.0,
            epsilon = f64::EPSILON
        );
    }

    #[test]
    fn test_power_edge_cases() {
        let zero = SimpleBackend::from_f64(0.0);
        let one = SimpleBackend::from_f64(1.0);
        let two = SimpleBackend::from_f64(2.0);

        // 0^0 = 1 (following IEEE 754)
        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::pow(zero, zero)),
            1.0,
            epsilon = f64::EPSILON
        );

        // x^0 = 1
        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::pow(two, zero)),
            1.0,
            epsilon = f64::EPSILON
        );

        // 0^y = 0 for positive y
        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::pow(zero, two)),
            0.0,
            epsilon = f64::EPSILON
        );

        // 1^x = 1 for any x
        assert_relative_eq!(
            SimpleBackend::to_f64(SimpleBackend::pow(one, two)),
            1.0,
            epsilon = f64::EPSILON
        );
    }
}
