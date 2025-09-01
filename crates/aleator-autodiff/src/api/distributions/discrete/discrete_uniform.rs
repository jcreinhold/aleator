//! Discrete uniform distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::DiscreteUniformFamily;
pub use aleator_distributions::DiscreteUniformParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

/// Discrete uniform distribution with TrackedValue parameters.
///
/// Generates integers uniformly in the range [min, max] (inclusive).
/// This mirrors `aleator_distributions::DiscreteUniform` but works with TrackedValue types
/// for automatic differentiation support.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::discrete_uniform};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// // Roll a six-sided die
/// let die = discrete_uniform(1, 6);
///
/// let mut rng = new_rng();
/// let roll = die.sample(&mut rng);
/// assert!((1.0..=6.0).contains(&roll.as_f64()));
/// ```
#[derive(Clone, Debug)]
pub struct DiscreteUniform {
    /// Minimum value (inclusive)
    pub min: TrackedValue,
    /// Maximum value (inclusive)
    pub max: TrackedValue,
}

impl DiscreteUniform {
    /// Create a new discrete uniform distribution.
    ///
    /// # Arguments
    /// * `min` - Minimum value (inclusive)
    /// * `max` - Maximum value (inclusive, must be >= min)
    ///
    /// # Panics
    /// Panics if `min > max` when called with immediate values.
    #[must_use]
    pub fn new(min: impl Into<TrackedValue>, max: impl Into<TrackedValue>) -> Self {
        let min = min.into();
        let max = max.into();

        // Validate parameters if they are immediate values
        if min.is_immediate() && max.is_immediate() {
            let min_val = min.as_f64() as i32;
            let max_val = max.as_f64() as i32;
            if min_val > max_val {
                panic!("Min must be <= max, got min={}, max={}", min_val, max_val);
            }
        }

        Self { min, max }
    }

    /// Create a new discrete uniform distribution with validation.
    ///
    /// # Errors
    /// Returns error if `min > max` when called with immediate values.
    pub fn try_new(min: impl Into<TrackedValue>, max: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let min = min.into();
        let max = max.into();

        if min.is_immediate() && max.is_immediate() {
            let min_val = min.as_f64() as i32;
            let max_val = max.as_f64() as i32;
            if min_val > max_val {
                return Err(DistributionError::InvalidParameter(format!(
                    "Min must be <= max, got min={}, max={}",
                    min_val, max_val
                )));
            }
        }

        Ok(Self { min, max })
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

impl HasDistributionFamily for DiscreteUniform {
    type Family = DiscreteUniformFamily;
}

impl Distribution for DiscreteUniform {
    type Value = TrackedValue;
    type Params = DiscreteUniformParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let min_val = self.min.as_f64() as i32;
        let max_val = self.max.as_f64() as i32;
        let n_values = (max_val - min_val + 1) as u32;

        let sample = min_val + rng.u32(0..n_values) as i32;
        TrackedValue::immediate(sample as f64)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.min.is_immediate() && self.max.is_immediate() {
            // Immediate computation
            let val = value.as_f64().round() as i32;
            let min_val = self.min.as_f64() as i32;
            let max_val = self.max.as_f64() as i32;

            // Check if value is an integer and in range
            if (value.as_f64().fract().abs() > f64::EPSILON) || val < min_val || val > max_val {
                TrackedValue::immediate(f64::NEG_INFINITY)
            } else {
                let n_values = (max_val - min_val + 1) as f64;
                let log_prob = -(n_values.ln());
                TrackedValue::immediate(log_prob)
            }
        } else {
            // Graph-based computation for autodiff
            // log p(k | min, max) = -log(max - min + 1)
            // In graph mode, we assume transforms keep values in valid range
            let range = self.max - self.min + TrackedValue::immediate(1.0);
            let log_range = range.unary_op(&crate::infrastructure::ir::Expr::Log);
            -log_range
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(min), TrackedValueImpl::Immediate(max)) = (self.min.0, self.max.0) {
            let parameters = DiscreteUniformParams::try_new(min as i32, max as i32)?;
            Ok(DistributionInfo {
                type_name: "DiscreteUniform",
                parameters,
                type_id: Some(type_ids::DISCRETE_UNIFORM),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "DiscreteUniform"
    }
}

/// Factory function for creating a discrete uniform distribution.
///
/// This mirrors `aleator_distributions::discrete_uniform` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::discrete_uniform};
///
/// let die = discrete_uniform(1, 6);
/// let coin = discrete_uniform(0, 1);
/// let with_tracked_values = discrete_uniform(TrackedValue::immediate(10.0), TrackedValue::immediate(20.0));
/// ```
pub fn discrete_uniform(min: impl Into<TrackedValue>, max: impl Into<TrackedValue>) -> DiscreteUniform {
    DiscreteUniform::new(min, max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_discrete_uniform_creation() {
        let dist = discrete_uniform(1, 6);
        assert_relative_eq!(dist.min.as_f64(), 1.0);
        assert_relative_eq!(dist.max.as_f64(), 6.0);
    }

    #[test]
    fn test_discrete_uniform_log_prob_immediate() {
        let dist = discrete_uniform(1, 6);

        // Valid integer in range
        let log_prob = dist.log_prob(TrackedValue::immediate(3.0));
        let expected = -(6.0_f64.ln()); // -log(6) since there are 6 values
        assert_relative_eq!(log_prob.as_f64(), expected);

        // Invalid value outside range
        let log_prob_low = dist.log_prob(TrackedValue::immediate(0.0));
        assert_eq!(log_prob_low.as_f64(), f64::NEG_INFINITY);

        let log_prob_high = dist.log_prob(TrackedValue::immediate(7.0));
        assert_eq!(log_prob_high.as_f64(), f64::NEG_INFINITY);

        // Invalid non-integer value
        let log_prob_frac = dist.log_prob(TrackedValue::immediate(3.5));
        assert_eq!(log_prob_frac.as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_discrete_uniform_sampling() {
        let dist = discrete_uniform(1, 6);
        let mut rng = Rng::new();

        // Test that all samples are integers in [1, 6]
        for _ in 0..20 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!(sample.fract().abs() < f64::EPSILON); // Should be integer
            assert!((1.0..=6.0).contains(&sample));
        }
    }

    #[test]
    fn test_discrete_uniform_single_value() {
        let dist = discrete_uniform(5, 5);
        let mut rng = Rng::new();

        // Should always return 5
        for _ in 0..5 {
            let sample = dist.sample(&mut rng).as_f64();
            assert_relative_eq!(sample, 5.0);
        }
    }

    #[test]
    #[should_panic(expected = "Min must be <= max")]
    fn test_discrete_uniform_invalid_range() {
        let _dist = discrete_uniform(6, 1);
    }

    #[test]
    fn test_discrete_uniform_try_new_validation() {
        assert!(DiscreteUniform::try_new(1, 6).is_ok());
        assert!(DiscreteUniform::try_new(5, 5).is_ok());
        assert!(DiscreteUniform::try_new(6, 1).is_err());
    }
}
