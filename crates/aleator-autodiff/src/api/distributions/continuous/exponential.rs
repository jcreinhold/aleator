//! Exponential distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::ExponentialFamily;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

// ExponentialParams doesn't exist in aleator-distributions yet, so create local version
#[derive(Clone, Copy)]
pub struct ExponentialParams {
    pub rate: f64,
}

impl ExponentialParams {
    pub fn try_new(rate: f64) -> Result<Self, DistributionError> {
        if rate <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Rate must be positive, got {rate}"
            )));
        }
        Ok(Self { rate })
    }
}

/// Exponential distribution with TrackedValue parameters.
///
/// Models the time between events in a Poisson process.
/// This mirrors `aleator_distributions::Exponential` but works with TrackedValue types
/// for automatic differentiation support.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::exponential};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// let dist = exponential(1.0);
///
/// let mut rng = new_rng();
/// let sample = dist.sample(&mut rng);
/// assert!(sample.as_f64() >= 0.0);
/// ```
#[derive(Clone, Debug)]
pub struct Exponential {
    /// Rate parameter (λ > 0)
    pub rate: TrackedValue,
}

impl Exponential {
    /// Create a new exponential distribution.
    ///
    /// # Arguments
    /// * `rate` - Rate parameter (must be positive)
    ///
    /// # Panics
    /// Panics if `rate <= 0` when called with immediate values.
    #[must_use]
    pub fn new(rate: impl Into<TrackedValue>) -> Self {
        let rate = rate.into();

        if rate.is_immediate() && rate.as_f64() <= 0.0 {
            panic!("Rate must be positive, got {}", rate.as_f64());
        }

        Self { rate }
    }

    /// Create a new exponential distribution with validation.
    ///
    /// # Errors
    /// Returns error if `rate <= 0` when called with immediate values.
    pub fn try_new(rate: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let rate = rate.into();

        if rate.is_immediate() && rate.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Rate must be positive, got {}",
                rate.as_f64()
            )));
        }

        Ok(Self { rate })
    }

    /// Standard exponential distribution (rate = 1).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            rate: TrackedValue::immediate(1.0),
        }
    }

    /// Get the rate parameter.
    #[must_use]
    #[inline]
    pub const fn rate(&self) -> &TrackedValue {
        &self.rate
    }
}

impl HasDistributionFamily for Exponential {
    type Family = ExponentialFamily;
}

impl Distribution for Exponential {
    type Value = TrackedValue;
    type Params = ExponentialParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let rate = self.rate.as_f64();
        let u = rng.f64();
        // Use the inverse CDF: F^(-1)(u) = -ln(1-u) / λ
        // Since 1-U ~ U, we can use -ln(u) / λ
        let sample = -(u.ln()) / rate;
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.rate.is_immediate() {
            // Immediate computation
            let x = value.as_f64();
            let rate = self.rate.as_f64();

            if x < 0.0 {
                TrackedValue::immediate(f64::NEG_INFINITY)
            } else {
                // log p(x | λ) = log(λ) - λ * x
                let log_prob = rate.ln() - rate * x;
                TrackedValue::immediate(log_prob)
            }
        } else {
            // Graph-based computation for autodiff
            // log p(x | λ) = log(λ) - λ * x
            let log_rate = self.rate.unary_op(&crate::infrastructure::ir::Expr::Log);
            let rate_times_x = self.rate * value;
            log_rate - rate_times_x
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let TrackedValueImpl::Immediate(rate) = self.rate.0 {
            let parameters = ExponentialParams::try_new(rate)?;
            Ok(DistributionInfo {
                type_name: "Exponential",
                parameters,
                type_id: Some(type_ids::EXPONENTIAL),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Exponential"
    }
}

/// Factory function for creating an exponential distribution.
///
/// This mirrors `aleator_distributions::exponential` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::exponential};
///
/// let standard = exponential(1.0);
/// let fast_decay = exponential(5.0);
/// let with_tracked_value = exponential(TrackedValue::immediate(2.0));
/// ```
pub fn exponential(rate: impl Into<TrackedValue>) -> Exponential {
    Exponential::new(rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_exponential_creation() {
        let dist = exponential(2.0);
        assert_relative_eq!(dist.rate.as_f64(), 2.0);
    }

    #[test]
    fn test_exponential_standard() {
        let dist = Exponential::standard();
        assert_relative_eq!(dist.rate.as_f64(), 1.0);
    }

    #[test]
    fn test_exponential_log_prob_immediate() {
        let dist = exponential(1.0);

        // Valid positive value
        let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
        let expected = 1.0_f64.ln() - 1.0; // log(1) - 1 * 1 = -1
        assert_relative_eq!(log_prob.as_f64(), expected);

        // Invalid negative value
        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert_eq!(log_prob_neg.as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_exponential_sampling() {
        let dist = exponential(1.0);
        let mut rng = Rng::new();

        // Test that all samples are non-negative
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!(sample >= 0.0);
        }
    }

    #[test]
    #[should_panic(expected = "Rate must be positive")]
    fn test_exponential_invalid_rate() {
        let _dist = exponential(0.0);
    }

    #[test]
    fn test_exponential_try_new_validation() {
        assert!(Exponential::try_new(1.0).is_ok());
        assert!(Exponential::try_new(-1.0).is_err());
        assert!(Exponential::try_new(0.0).is_err());
    }
}
