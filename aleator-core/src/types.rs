//! Type constraints for mathematical safety.
//!
//! This module provides newtype wrappers that enforce mathematical
//! constraints at the type level, preventing common errors and making
//! APIs more self-documenting.

use crate::backend::ComputationBackend;
use core::fmt;
use core::marker::PhantomData;
use serde::{Deserialize, Serialize};

/// A positive real number (> 0).
///
/// Used for parameters that must be strictly positive, such as:
/// - Standard deviations
/// - Scale parameters
/// - Rates
///
/// # Examples
///
/// ```
/// use aleator_core::types::PositiveReal;
/// use aleator_core::backend::SimpleBackend;
///
/// // Create from a valid positive value
/// let sigma = PositiveReal::<SimpleBackend>::new(2.5).unwrap();
///
/// // Invalid values return None
/// assert!(PositiveReal::<SimpleBackend>::new(0.0).is_none());
/// assert!(PositiveReal::<SimpleBackend>::new(-1.0).is_none());
/// ```
#[derive(Debug, PartialEq, Serialize)]
#[allow(clippy::unsafe_derive_deserialize)]
#[derive(Deserialize)]
pub struct PositiveReal<B: ComputationBackend = crate::backend::SimpleBackend> {
    value: B::Scalar,
    #[serde(skip)]
    _phantom: PhantomData<B>,
}

impl<B: ComputationBackend> Clone for PositiveReal<B> {
    fn clone(&self) -> Self {
        Self {
            value: self.value.clone(),
            _phantom: PhantomData,
        }
    }
}

impl<B: ComputationBackend> PositiveReal<B> {
    /// Create a new positive real number.
    ///
    /// Returns `None` if the value is not positive (≤ 0) or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// # use aleator_core::types::PositiveReal;
    /// # use aleator_core::backend::{SimpleBackend, ComputationBackend};
    /// let one = SimpleBackend::from_f64(1.0);
    /// let zero = SimpleBackend::from_f64(0.0);
    /// let nan = SimpleBackend::from_f64(f64::NAN);
    /// assert!(PositiveReal::<SimpleBackend>::new(one).is_some());
    /// assert!(PositiveReal::<SimpleBackend>::new(zero).is_none());
    /// assert!(PositiveReal::<SimpleBackend>::new(nan).is_none());
    /// ```
    #[must_use]
    pub fn new(value: B::Scalar) -> Option<Self> {
        let f64_val = B::to_f64(&value);
        if f64_val > 0.0 && B::is_finite(&value) {
            Some(Self {
                value,
                _phantom: PhantomData,
            })
        } else {
            None
        }
    }

    /// Create a positive real from f64.
    ///
    /// Convenience method that converts from f64 to the backend's scalar type.
    #[must_use]
    pub fn from_f64(value: f64) -> Option<Self> {
        Self::new(B::from_f64(value))
    }

    /// Get the underlying value.
    #[inline]
    #[must_use]
    pub const fn value(&self) -> &B::Scalar {
        &self.value
    }

    /// Convert to f64.
    #[inline]
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        B::to_f64(&self.value)
    }

    /// Create without checking validity (unsafe).
    ///
    /// # Safety
    ///
    /// The caller must ensure the value is positive and finite.
    /// Using this with invalid values may lead to incorrect results.
    #[inline]
    #[must_use]
    pub const unsafe fn new_unchecked(value: B::Scalar) -> Self {
        Self {
            value,
            _phantom: PhantomData,
        }
    }
}

/// A probability value in [0, 1].
///
/// Used for parameters that represent probabilities, ensuring they
/// remain in the valid range.
///
/// # Examples
///
/// ```
/// use aleator_core::types::Probability;
/// use aleator_core::backend::SimpleBackend;
///
/// // Valid probabilities
/// let p = Probability::<SimpleBackend>::new(0.7).unwrap();
/// let certain = Probability::<SimpleBackend>::new(1.0).unwrap();
/// let impossible = Probability::<SimpleBackend>::new(0.0).unwrap();
///
/// // Invalid values return None
/// assert!(Probability::<SimpleBackend>::new(1.1).is_none());
/// assert!(Probability::<SimpleBackend>::new(-0.1).is_none());
/// ```
#[derive(Debug, PartialEq, Serialize)]
#[allow(clippy::unsafe_derive_deserialize)]
#[derive(Deserialize)]
pub struct Probability<B: ComputationBackend = crate::backend::SimpleBackend> {
    value: B::Scalar,
    #[serde(skip)]
    _phantom: PhantomData<B>,
}

impl<B: ComputationBackend> Clone for Probability<B> {
    fn clone(&self) -> Self {
        Self {
            value: self.value.clone(),
            _phantom: PhantomData,
        }
    }
}

impl<B: ComputationBackend> Probability<B> {
    /// Create a new probability.
    ///
    /// Returns `None` if the value is not in [0, 1] or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// # use aleator_core::types::Probability;
    /// # use aleator_core::backend::{SimpleBackend, ComputationBackend};
    /// let half = SimpleBackend::from_f64(0.5);
    /// let over_one = SimpleBackend::from_f64(1.5);
    /// assert!(Probability::<SimpleBackend>::new(half).is_some());
    /// assert!(Probability::<SimpleBackend>::new(over_one).is_none());
    /// ```
    #[must_use]
    pub fn new(value: B::Scalar) -> Option<Self> {
        let f64_val = B::to_f64(&value);
        if (0.0..=1.0).contains(&f64_val) && B::is_finite(&value) {
            Some(Self {
                value,
                _phantom: PhantomData,
            })
        } else {
            None
        }
    }

    /// Create a probability from f64.
    ///
    /// Convenience method that converts from f64 to the backend's scalar type.
    #[must_use]
    pub fn from_f64(value: f64) -> Option<Self> {
        Self::new(B::from_f64(value))
    }

    /// Get the underlying value.
    #[inline]
    #[must_use]
    pub const fn value(&self) -> &B::Scalar {
        &self.value
    }

    /// Convert to f64.
    #[inline]
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        B::to_f64(&self.value)
    }

    /// Get the complement (1 - p).
    ///
    /// # Examples
    ///
    /// ```
    /// # use aleator_core::types::Probability;
    /// # use aleator_core::backend::SimpleBackend;
    /// let p = Probability::<SimpleBackend>::new(0.3).unwrap();
    /// assert_eq!(p.complement().to_f64(), 0.7);
    /// ```
    #[must_use]
    pub fn complement(&self) -> Self {
        // Safe because if p is in [0, 1], then 1 - p is also in [0, 1]
        Self {
            value: B::sub(&B::from_f64(1.0), &self.value),
            _phantom: PhantomData,
        }
    }

    /// Check if this represents certainty (p = 1).
    #[inline]
    #[must_use]
    pub fn is_certain(&self) -> bool {
        (B::to_f64(&self.value) - 1.0).abs() < f64::EPSILON
    }

    /// Check if this represents impossibility (p = 0).
    #[inline]
    #[must_use]
    pub fn is_impossible(&self) -> bool {
        B::to_f64(&self.value) == 0.0
    }

    /// Create without checking validity (unsafe).
    ///
    /// # Safety
    ///
    /// The caller must ensure the value is in [0, 1] and finite.
    /// Using this with invalid values may lead to incorrect results.
    #[inline]
    #[must_use]
    pub const unsafe fn new_unchecked(value: B::Scalar) -> Self {
        Self {
            value,
            _phantom: PhantomData,
        }
    }
}

impl<B: ComputationBackend> fmt::Display for PositiveReal<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", B::to_f64(&self.value))
    }
}

impl<B: ComputationBackend> fmt::Display for Probability<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", B::to_f64(&self.value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::SimpleBackend;
    use approx::assert_relative_eq;

    #[test]
    fn test_positive_real() {
        type PR = PositiveReal<SimpleBackend>;

        // Valid values
        assert!(PR::new(SimpleBackend::from_f64(1.0)).is_some());
        assert!(PR::new(SimpleBackend::from_f64(0.001)).is_some());
        assert!(PR::new(SimpleBackend::from_f64(1e10)).is_some());

        // Invalid values
        assert!(PR::new(SimpleBackend::from_f64(0.0)).is_none());
        assert!(PR::new(SimpleBackend::from_f64(-1.0)).is_none());
        assert!(PR::new(SimpleBackend::from_f64(f64::NAN)).is_none());
        assert!(PR::new(SimpleBackend::from_f64(f64::INFINITY)).is_none());

        // Value access
        let pr = PR::new(SimpleBackend::from_f64(2.5)).unwrap();
        assert_relative_eq!(pr.to_f64(), 2.5, epsilon = f64::EPSILON);
    }

    #[test]
    fn test_probability() {
        type Prob = Probability<SimpleBackend>;

        // Valid values
        assert!(Prob::new(SimpleBackend::from_f64(0.0)).is_some());
        assert!(Prob::new(SimpleBackend::from_f64(0.5)).is_some());
        assert!(Prob::new(SimpleBackend::from_f64(1.0)).is_some());

        // Invalid values
        assert!(Prob::new(SimpleBackend::from_f64(-0.1)).is_none());
        assert!(Prob::new(SimpleBackend::from_f64(1.1)).is_none());
        assert!(Prob::new(SimpleBackend::from_f64(f64::NAN)).is_none());

        // Special methods
        let p = Prob::new(SimpleBackend::from_f64(0.3)).unwrap();
        assert_relative_eq!(p.complement().to_f64(), 0.7, epsilon = f64::EPSILON);

        let certain = Prob::new(SimpleBackend::from_f64(1.0)).unwrap();
        assert!(certain.is_certain());
        assert!(!certain.is_impossible());

        let impossible = Prob::new(SimpleBackend::from_f64(0.0)).unwrap();
        assert!(!impossible.is_certain());
        assert!(impossible.is_impossible());
    }

    #[test]
    fn test_display() {
        let pr = PositiveReal::<SimpleBackend>::new(SimpleBackend::from_f64(core::f64::consts::PI)).unwrap();
        assert!(format!("{pr}").starts_with("3.141"));

        let p = Probability::<SimpleBackend>::new(SimpleBackend::from_f64(0.42)).unwrap();
        assert_eq!(format!("{p}"), "0.42");
    }
}
