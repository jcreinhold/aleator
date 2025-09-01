//! Poisson distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::PoissonFamily;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use aleator_math::log_gamma;
use fastrand::Rng;

// PoissonParams doesn't exist in aleator-distributions yet, so create local version
#[derive(Clone, Copy)]
pub struct PoissonParams {
    pub rate: f64,
}

impl PoissonParams {
    pub fn try_new(rate: f64) -> Result<Self, DistributionError> {
        if rate <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Rate must be positive, got {rate}"
            )));
        }
        Ok(Self { rate })
    }
}

/// Poisson distribution with TrackedValue parameters.
///
/// Models the number of events occurring in a fixed interval of time or space.
/// This mirrors `aleator_distributions::Poisson` but works with TrackedValue types
/// for automatic differentiation support.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::poisson};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// // Average 3 events per interval
/// let dist = poisson(3.0);
///
/// let mut rng = new_rng();
/// let count = dist.sample(&mut rng);
/// assert!(count.as_f64() >= 0.0);
/// ```
#[derive(Clone, Debug)]
pub struct Poisson {
    /// Rate parameter (λ > 0)
    pub rate: TrackedValue,
}

impl Poisson {
    /// Create a new Poisson distribution.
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

    /// Create a new Poisson distribution with validation.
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

    /// Get the rate parameter.
    #[must_use]
    #[inline]
    pub const fn rate(&self) -> &TrackedValue {
        &self.rate
    }
}

impl HasDistributionFamily for Poisson {
    type Family = PoissonFamily;
}

impl Distribution for Poisson {
    type Value = TrackedValue;
    type Params = PoissonParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let rate = self.rate.as_f64();

        // Simple Poisson sampling using Knuth's algorithm
        let l = (-rate).exp();
        let mut k = 0;
        let mut p = 1.0;
        loop {
            p *= rng.f64();
            if p <= l {
                break;
            }
            k += 1;
        }
        TrackedValue::immediate(k as f64)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.rate.is_immediate() {
            // Immediate computation
            let k = value.as_f64();
            let rate = self.rate.as_f64();

            // Check if k is a non-negative integer
            if k < 0.0 || (k.fract().abs() > f64::EPSILON) {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // log p(k | λ) = k * log(λ) - λ - log(k!)
            // Use log_gamma(k+1) = log(k!) for numerical stability
            let log_prob = k * rate.ln() - rate - log_gamma(k + 1.0);
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation for autodiff
            // log p(k | λ) = k * log(λ) - λ - log Γ(k+1)
            let log_rate = self.rate.unary_op(&crate::infrastructure::ir::Expr::Log);
            let k_plus_one = value + TrackedValue::immediate(1.0);
            let log_gamma_k_plus_one = k_plus_one.unary_op(&crate::infrastructure::ir::Expr::LogGamma);

            value * log_rate - self.rate - log_gamma_k_plus_one
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let TrackedValueImpl::Immediate(rate) = self.rate.0 {
            let parameters = PoissonParams::try_new(rate)?;
            Ok(DistributionInfo {
                type_name: "Poisson",
                parameters,
                type_id: Some(type_ids::POISSON),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Poisson"
    }
}

/// Factory function for creating a Poisson distribution.
///
/// This mirrors `aleator_distributions::poisson` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::poisson};
///
/// let low_rate = poisson(1.0);
/// let high_rate = poisson(10.0);
/// let with_tracked_value = poisson(TrackedValue::immediate(5.0));
/// ```
pub fn poisson(rate: impl Into<TrackedValue>) -> Poisson {
    Poisson::new(rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_poisson_creation() {
        let dist = poisson(3.0);
        assert_relative_eq!(dist.rate.as_f64(), 3.0);
    }

    #[test]
    fn test_poisson_log_prob_immediate() {
        let dist = poisson(2.0);

        // Valid non-negative integer
        let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
        // log p(1 | 2) = 1 * log(2) - 2 - log(1!) = log(2) - 2 - 0 = log(2) - 2
        let expected = 2.0_f64.ln() - 2.0;
        assert_relative_eq!(log_prob.as_f64(), expected);

        // k = 0 case
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        // log p(0 | 2) = 0 * log(2) - 2 - log(0!) = 0 - 2 - 0 = -2
        let expected_0 = -2.0;
        assert_relative_eq!(log_prob_0.as_f64(), expected_0);

        // Invalid negative value
        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert_eq!(log_prob_neg.as_f64(), f64::NEG_INFINITY);

        // Invalid non-integer value
        let log_prob_frac = dist.log_prob(TrackedValue::immediate(1.5));
        assert_eq!(log_prob_frac.as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_poisson_sampling() {
        let dist = poisson(2.0);
        let mut rng = Rng::new();

        // Test that all samples are non-negative integers
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!(sample >= 0.0);
            assert!(sample.fract().abs() < f64::EPSILON); // Should be integer
        }
    }

    #[test]
    #[should_panic(expected = "Rate must be positive")]
    fn test_poisson_invalid_rate() {
        let _dist = poisson(0.0);
    }

    #[test]
    fn test_poisson_try_new_validation() {
        assert!(Poisson::try_new(1.0).is_ok());
        assert!(Poisson::try_new(-1.0).is_err());
        assert!(Poisson::try_new(0.0).is_err());
    }
}
