//! Uniform distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::UniformFamily;
pub use aleator_distributions::UniformParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

/// Uniform distribution with TrackedValue parameters.
///
/// Generates values uniformly over the interval [min, max).
/// This mirrors `aleator_distributions::Uniform` but works with TrackedValue types
/// for automatic differentiation support.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::uniform};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// let dist = uniform(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = dist.sample(&mut rng);
/// assert!((0.0..1.0).contains(&sample.as_f64()));
/// ```
#[derive(Clone, Debug)]
pub struct Uniform {
    /// Minimum value (inclusive)
    pub min: TrackedValue,
    /// Maximum value (exclusive)
    pub max: TrackedValue,
}

impl Uniform {
    /// Create a new uniform distribution.
    ///
    /// # Arguments
    /// * `min` - Minimum value (inclusive)
    /// * `max` - Maximum value (exclusive, must be > min)
    ///
    /// # Panics
    /// Panics if `min >= max` when called with immediate values.
    #[must_use]
    pub fn new(min: impl Into<TrackedValue>, max: impl Into<TrackedValue>) -> Self {
        let min = min.into();
        let max = max.into();

        // Validate parameters if they are immediate values
        if min.is_immediate() && max.is_immediate() && min.as_f64() >= max.as_f64() {
            panic!("min must be less than max, got [{}, {})", min.as_f64(), max.as_f64());
        }

        Self { min, max }
    }

    /// Create a new uniform distribution with validation.
    ///
    /// # Errors
    /// Returns error if `min >= max` when called with immediate values.
    pub fn try_new(min: impl Into<TrackedValue>, max: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let min = min.into();
        let max = max.into();

        if min.is_immediate() && max.is_immediate() && min.as_f64() >= max.as_f64() {
            return Err(DistributionError::InvalidParameter(format!(
                "min must be less than max, got [{}, {})",
                min.as_f64(),
                max.as_f64()
            )));
        }

        Ok(Self { min, max })
    }

    /// Standard uniform distribution over [0, 1).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            min: TrackedValue::immediate(0.0),
            max: TrackedValue::immediate(1.0),
        }
    }

    /// Get the minimum parameter.
    #[must_use]
    #[inline]
    pub const fn min(&self) -> &TrackedValue {
        &self.min
    }

    /// Get the maximum parameter.
    #[must_use]
    #[inline]
    pub const fn max(&self) -> &TrackedValue {
        &self.max
    }
}

impl HasDistributionFamily for Uniform {
    type Family = UniformFamily;
}

impl Distribution for Uniform {
    type Value = TrackedValue;
    type Params = UniformParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let min = self.min.as_f64();
        let max = self.max.as_f64();
        let width = max - min;

        let u = rng.f64();
        TrackedValue::immediate(u.mul_add(width, min))
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.min.is_immediate() && self.max.is_immediate() {
            // Immediate computation
            let x = value.as_f64();
            let min = self.min.as_f64();
            let max = self.max.as_f64();

            if x >= min && x < max {
                let width = max - min;
                TrackedValue::immediate(-(width.ln()))
            } else {
                TrackedValue::immediate(f64::NEG_INFINITY)
            }
        } else {
            // Graph-based computation for autodiff
            let range = self.max - self.min;
            let log_range = range.unary_op(&crate::infrastructure::ir::Expr::Log);
            -log_range
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(min), TrackedValueImpl::Immediate(max)) = (self.min.0, self.max.0) {
            let parameters = UniformParams::try_new(min, max)?;
            Ok(DistributionInfo {
                type_name: "Uniform",
                parameters,
                type_id: Some(type_ids::UNIFORM),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Uniform"
    }
}

/// Factory function for creating a uniform distribution.
///
/// This mirrors `aleator_distributions::uniform` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::uniform};
///
/// let standard = uniform(0.0, 1.0);
/// let custom = uniform(TrackedValue::immediate(-5.0), TrackedValue::immediate(5.0));
/// ```
pub fn uniform(min: impl Into<TrackedValue>, max: impl Into<TrackedValue>) -> Uniform {
    Uniform::new(min, max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_uniform_creation() {
        let dist = uniform(0.0, 10.0);
        assert_relative_eq!(dist.min.as_f64(), 0.0);
        assert_relative_eq!(dist.max.as_f64(), 10.0);
    }

    #[test]
    fn test_uniform_standard() {
        let dist = Uniform::standard();
        assert_relative_eq!(dist.min.as_f64(), 0.0);
        assert_relative_eq!(dist.max.as_f64(), 1.0);
    }

    #[test]
    fn test_uniform_log_prob_immediate() {
        let dist = uniform(0.0, 10.0);

        // Valid value
        let log_prob = dist.log_prob(TrackedValue::immediate(5.0));
        let expected = -(10.0_f64).ln();
        assert!((log_prob.as_f64() - expected).abs() < 1e-10);

        // Invalid values
        assert_eq!(dist.log_prob(TrackedValue::immediate(-1.0)).as_f64(), f64::NEG_INFINITY);
        assert_eq!(dist.log_prob(TrackedValue::immediate(10.0)).as_f64(), f64::NEG_INFINITY);
        assert_eq!(dist.log_prob(TrackedValue::immediate(11.0)).as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_uniform_sampling() {
        let dist = uniform(0.0, 10.0);
        let mut rng = Rng::new();

        // Test that all samples are in [0, 10)
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!((0.0..10.0).contains(&sample));
        }
    }

    #[test]
    #[should_panic(expected = "min must be less than max")]
    fn test_uniform_invalid_range() {
        let _dist = uniform(5.0, 5.0);
    }

    #[test]
    #[should_panic(expected = "min must be less than max")]
    fn test_uniform_inverted_range() {
        let _dist = uniform(10.0, 0.0);
    }

    #[test]
    fn test_uniform_try_new_validation() {
        assert!(Uniform::try_new(0.0, 1.0).is_ok());
        assert!(Uniform::try_new(5.0, 5.0).is_err());
        assert!(Uniform::try_new(10.0, 5.0).is_err());
    }
}
