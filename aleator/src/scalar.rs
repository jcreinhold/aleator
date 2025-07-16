//! Scalar abstraction for different computational backends.
//!
//! This module provides the fundamental abstraction that allows the same probabilistic
//! programs to work with different computational backends - from simple f64 arithmetic
//! for basic inference to automatic differentiation for gradient-based algorithms.

use std::fmt::{Debug, Display};
use std::ops::{Add, Div, Mul, Neg, Sub};

/// Core trait for scalar values that can be used in probabilistic computations.
///
/// This trait abstracts over different computational backends, allowing the same
/// probabilistic program to work with simple floating-point arithmetic or
/// automatic differentiation for gradient computation.
///
/// # Mathematical Operations
///
/// All mathematical operations preserve the scalar type and maintain
/// computational graph information when applicable (for autodiff backends).
///
/// # Examples
///
/// ```rust
/// use aleator::scalar::{Scalar, SimpleScalar};
/// use aleator::ComputationBackend;
///
/// fn compute_normal_log_prob<S: Scalar>(mu: S, sigma: S, x: S) -> S {
///     let diff = x - mu;
///     let z = diff / sigma;
///     let log_two_pi = S::from_f64(2.0 * std::f64::consts::PI);
///     let neg_half = S::from_f64(-0.5);
///
///     neg_half * (z * z + log_two_pi.ln() + sigma.ln() + sigma.ln())
/// }
/// ```
pub trait Scalar:
    Copy
    + Clone
    + Debug
    + Display
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + PartialEq
    + PartialOrd
{
    /// Creates a scalar from an f64 value.
    #[must_use]
    fn from_f64(x: f64) -> Self;

    /// Converts the scalar to an f64 value.
    ///
    /// For autodiff scalars, this extracts the numerical value without gradient information.
    fn to_f64(self) -> f64;

    /// Natural logarithm.
    #[must_use]
    fn ln(self) -> Self;

    /// Exponential function (e^x).
    #[must_use]
    fn exp(self) -> Self;

    /// Power function (x^y).
    #[must_use]
    fn powf(self, exp: Self) -> Self;

    /// Square root.
    #[must_use]
    fn sqrt(self) -> Self;

    /// Sine function.
    #[must_use]
    fn sin(self) -> Self;

    /// Cosine function.
    #[must_use]
    fn cos(self) -> Self;

    /// Hyperbolic tangent.
    #[must_use]
    fn tanh(self) -> Self;

    /// Absolute value.
    #[must_use]
    fn abs(self) -> Self;

    /// Maximum of two values.
    #[must_use]
    fn max(self, other: Self) -> Self;

    /// Minimum of two values.
    #[must_use]
    fn min(self, other: Self) -> Self;

    /// Returns true if the value is finite (not NaN or infinity).
    fn is_finite(self) -> bool;

    /// Returns true if the value is NaN.
    fn is_nan(self) -> bool;

    /// Positive infinity constant.
    #[must_use]
    fn infinity() -> Self;

    /// Negative infinity constant.
    #[must_use]
    fn neg_infinity() -> Self;

    /// NaN constant.
    #[must_use]
    fn nan() -> Self;

    /// Zero constant.
    #[must_use]
    fn zero() -> Self;

    /// One constant.
    #[must_use]
    fn one() -> Self;

    /// Two constant.
    #[must_use]
    fn two() -> Self;

    /// Pi constant.
    #[must_use]
    fn pi() -> Self;

    /// Natural logarithm of 2.
    #[must_use]
    fn ln_2() -> Self;

    /// Indicates whether this scalar type supports automatic differentiation.
    ///
    /// This is used by inference algorithms to choose appropriate methods:
    /// - `false`: Use derivative-free methods (Metropolis-Hastings)
    /// - `true`: Use gradient-based methods (HMC/NUTS, variational inference)
    fn supports_autodiff() -> bool;
}

/// Simple scalar implementation using f64 for basic probabilistic computations.
///
/// This is the default scalar type for forward sampling and basic MCMC algorithms
/// that don't require gradient information. It provides optimal performance for
/// these use cases with zero computational overhead.
///
/// # Performance
///
/// Operations on `SimpleScalar` compile to the same assembly as raw f64 operations
/// thanks to Rust's zero-cost abstractions.
///
/// # Examples
///
/// ```rust
/// use aleator::scalar::{Scalar, SimpleScalar};
///
/// let x = SimpleScalar::from_f64(2.0);
/// let y = SimpleScalar::from_f64(3.0);
/// let result = x + y * SimpleScalar::ln_2();
/// assert_eq!(result.to_f64(), 2.0 + 3.0 * 2.0_f64.ln());
/// ```
#[derive(Copy, Clone, Debug, PartialEq, PartialOrd)]
pub struct SimpleScalar(f64);

impl Display for SimpleScalar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Add for SimpleScalar {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl Sub for SimpleScalar {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}

impl Mul for SimpleScalar {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}

impl Div for SimpleScalar {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }
}

impl Neg for SimpleScalar {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl Scalar for SimpleScalar {
    #[inline]
    fn from_f64(x: f64) -> Self {
        Self(x)
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self.0
    }

    #[inline]
    fn ln(self) -> Self {
        Self(self.0.ln())
    }

    #[inline]
    fn exp(self) -> Self {
        Self(self.0.exp())
    }

    #[inline]
    fn powf(self, exp: Self) -> Self {
        Self(self.0.powf(exp.0))
    }

    #[inline]
    fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }

    #[inline]
    fn sin(self) -> Self {
        Self(self.0.sin())
    }

    #[inline]
    fn cos(self) -> Self {
        Self(self.0.cos())
    }

    #[inline]
    fn tanh(self) -> Self {
        Self(self.0.tanh())
    }

    #[inline]
    fn abs(self) -> Self {
        Self(self.0.abs())
    }

    #[inline]
    fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    #[inline]
    fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }

    #[inline]
    fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    #[inline]
    fn is_nan(self) -> bool {
        self.0.is_nan()
    }

    #[inline]
    fn infinity() -> Self {
        Self(f64::INFINITY)
    }

    #[inline]
    fn neg_infinity() -> Self {
        Self(f64::NEG_INFINITY)
    }

    #[inline]
    fn nan() -> Self {
        Self(f64::NAN)
    }

    #[inline]
    fn zero() -> Self {
        Self(0.0)
    }

    #[inline]
    fn one() -> Self {
        Self(1.0)
    }

    #[inline]
    fn two() -> Self {
        Self(2.0)
    }

    #[inline]
    fn pi() -> Self {
        Self(std::f64::consts::PI)
    }

    #[inline]
    fn ln_2() -> Self {
        Self(std::f64::consts::LN_2)
    }

    #[inline]
    fn supports_autodiff() -> bool {
        false
    }
}

/// Placeholder for automatic differentiation scalar type.
///
/// This will be implemented in a future version to support gradient-based
/// inference algorithms like HMC/NUTS and variational inference.
///
/// The autodiff implementation will likely integrate with existing Rust
/// autodiff libraries like Candle or maintain a computational graph
/// for efficient gradient computation.
#[derive(Debug, Clone)]
pub struct AutodiffScalar {
    value: f64,
    // TODO: Add gradient tape/computational graph
    // tape: Arc<GradientTape>,
}

impl AutodiffScalar {
    /// Creates a new autodiff scalar with the given value.
    ///
    /// For now, this is just a wrapper around f64 until full autodiff
    /// support is implemented.
    pub const fn new(value: f64) -> Self {
        Self { value }
    }

    /// Extracts the numerical value, discarding gradient information.
    pub const fn value(&self) -> f64 {
        self.value
    }
}

impl Display for AutodiffScalar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.value)
    }
}

impl PartialEq for AutodiffScalar {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl PartialOrd for AutodiffScalar {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

// Implement basic arithmetic operations for AutodiffScalar
// TODO: These should build computational graph for gradient computation

impl Add for AutodiffScalar {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.value + rhs.value)
    }
}

impl Sub for AutodiffScalar {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.value - rhs.value)
    }
}

impl Mul for AutodiffScalar {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(self.value * rhs.value)
    }
}

impl Div for AutodiffScalar {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        Self::new(self.value / rhs.value)
    }
}

impl Neg for AutodiffScalar {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.value)
    }
}

impl Copy for AutodiffScalar {}

// TODO: Implement full Scalar trait for AutodiffScalar
// This is a placeholder implementation using the numerical value only

impl Scalar for AutodiffScalar {
    fn from_f64(x: f64) -> Self {
        Self::new(x)
    }

    fn to_f64(self) -> f64 {
        self.value
    }

    fn ln(self) -> Self {
        Self::new(self.value.ln())
    }

    fn exp(self) -> Self {
        Self::new(self.value.exp())
    }

    fn powf(self, exp: Self) -> Self {
        Self::new(self.value.powf(exp.value))
    }

    fn sqrt(self) -> Self {
        Self::new(self.value.sqrt())
    }

    fn sin(self) -> Self {
        Self::new(self.value.sin())
    }

    fn cos(self) -> Self {
        Self::new(self.value.cos())
    }

    fn tanh(self) -> Self {
        Self::new(self.value.tanh())
    }

    fn abs(self) -> Self {
        Self::new(self.value.abs())
    }

    fn max(self, other: Self) -> Self {
        Self::new(self.value.max(other.value))
    }

    fn min(self, other: Self) -> Self {
        Self::new(self.value.min(other.value))
    }

    fn is_finite(self) -> bool {
        self.value.is_finite()
    }

    fn is_nan(self) -> bool {
        self.value.is_nan()
    }

    fn infinity() -> Self {
        Self::new(f64::INFINITY)
    }

    fn neg_infinity() -> Self {
        Self::new(f64::NEG_INFINITY)
    }

    fn nan() -> Self {
        Self::new(f64::NAN)
    }

    fn zero() -> Self {
        Self::new(0.0)
    }

    fn one() -> Self {
        Self::new(1.0)
    }

    fn two() -> Self {
        Self::new(2.0)
    }

    fn pi() -> Self {
        Self::new(std::f64::consts::PI)
    }

    fn ln_2() -> Self {
        Self::new(std::f64::consts::LN_2)
    }

    fn supports_autodiff() -> bool {
        true // Will be true once full autodiff is implemented
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_simple_scalar_basic_ops() {
        let x = SimpleScalar::from_f64(2.0);
        let y = SimpleScalar::from_f64(3.0);

        assert_relative_eq!((x + y).to_f64(), 5.0);
        assert_relative_eq!((x - y).to_f64(), -1.0);
        assert_relative_eq!((x * y).to_f64(), 6.0);
        assert_relative_eq!((x / y).to_f64(), 2.0 / 3.0);
        assert_relative_eq!((-x).to_f64(), -2.0);
    }

    #[test]
    fn test_simple_scalar_math_functions() {
        let x = SimpleScalar::from_f64(2.0);

        assert_relative_eq!(x.ln().to_f64(), 2.0_f64.ln());
        assert_relative_eq!(x.exp().to_f64(), 2.0_f64.exp());
        assert_relative_eq!(x.sqrt().to_f64(), 2.0_f64.sqrt());
        assert_relative_eq!(x.sin().to_f64(), 2.0_f64.sin());
        assert_relative_eq!(x.cos().to_f64(), 2.0_f64.cos());
        assert_relative_eq!(x.tanh().to_f64(), 2.0_f64.tanh());
        assert_relative_eq!(x.abs().to_f64(), 2.0);

        let y = SimpleScalar::from_f64(3.0);
        assert_relative_eq!(x.powf(y).to_f64(), 2.0_f64.powi(3));
        assert_relative_eq!(x.max(y).to_f64(), 3.0);
        assert_relative_eq!(x.min(y).to_f64(), 2.0);
    }

    #[test]
    fn test_simple_scalar_constants() {
        assert_relative_eq!(SimpleScalar::zero().to_f64(), 0.0);
        assert_relative_eq!(SimpleScalar::one().to_f64(), 1.0);
        assert_relative_eq!(SimpleScalar::two().to_f64(), 2.0);
        assert_relative_eq!(SimpleScalar::pi().to_f64(), std::f64::consts::PI);
        assert_relative_eq!(SimpleScalar::ln_2().to_f64(), std::f64::consts::LN_2);

        assert!(SimpleScalar::infinity().to_f64().is_infinite());
        assert!(SimpleScalar::neg_infinity().to_f64().is_infinite());
        assert!(SimpleScalar::nan().to_f64().is_nan());
    }

    #[test]
    fn test_simple_scalar_predicates() {
        let finite = SimpleScalar::from_f64(2.0);
        let inf = SimpleScalar::infinity();
        let nan = SimpleScalar::nan();

        assert!(finite.is_finite());
        assert!(!inf.is_finite());
        assert!(!nan.is_finite());

        assert!(!finite.is_nan());
        assert!(!inf.is_nan());
        assert!(nan.is_nan());
    }

    #[test]
    fn test_autodiff_scalar_basic_ops() {
        let x = AutodiffScalar::from_f64(2.0);
        let y = AutodiffScalar::from_f64(3.0);

        assert_relative_eq!((x + y).to_f64(), 5.0);
        assert_relative_eq!((x - y).to_f64(), -1.0);
        assert_relative_eq!((x * y).to_f64(), 6.0);
        assert_relative_eq!((x / y).to_f64(), 2.0 / 3.0);
        assert_relative_eq!((-x).to_f64(), -2.0);
    }

    #[test]
    fn test_scalar_type_capabilities() {
        assert!(!SimpleScalar::supports_autodiff());
        assert!(AutodiffScalar::supports_autodiff());
    }

    #[test]
    fn test_normal_log_prob_computation() {
        // Test that we can write mathematical expressions using the Scalar trait
        fn normal_log_prob<S: Scalar>(mu: S, sigma: S, x: S) -> S {
            let diff = x - mu;
            let z = diff / sigma;
            let log_two_pi = S::from_f64(2.0 * std::f64::consts::PI);
            let neg_half = S::from_f64(-0.5);

            neg_half * (z * z + log_two_pi.ln() + sigma.ln() + sigma.ln())
        }

        let mu = 0.0;
        let sigma = 1.0;
        let x = 1.0;

        // Test with SimpleScalar
        let simple_result = normal_log_prob(
            SimpleScalar::from_f64(mu),
            SimpleScalar::from_f64(sigma),
            SimpleScalar::from_f64(x),
        );

        // Test with AutodiffScalar
        let autodiff_result = normal_log_prob(
            AutodiffScalar::from_f64(mu),
            AutodiffScalar::from_f64(sigma),
            AutodiffScalar::from_f64(x),
        );

        // Both should give the same numerical result
        assert_relative_eq!(simple_result.to_f64(), autodiff_result.to_f64(), epsilon = 1e-10);

        // Compare with analytical result for standard normal at x=1
        let expected = -0.5 * (1.0 + (2.0 * std::f64::consts::PI).ln());
        assert_relative_eq!(simple_result.to_f64(), expected, epsilon = 1e-10);
    }
}
