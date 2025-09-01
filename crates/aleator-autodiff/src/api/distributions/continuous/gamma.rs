//! Gamma distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::GammaFamily;
pub use aleator_distributions::GammaParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use aleator_math::log_gamma;
use fastrand::Rng;

/// Gamma distribution with TrackedValue parameters.
///
/// This distribution is commonly used for modeling positive continuous variables
/// with skewed distributions. Uses rate parameterization (shape, rate).
/// This mirrors `aleator_distributions::Gamma` but works with TrackedValue types
/// for automatic differentiation support.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::gamma};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// // Shape=2, Rate=1 gamma distribution
/// let dist = gamma(2.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = dist.sample(&mut rng);
/// assert!(sample.as_f64() > 0.0);
/// ```
#[derive(Clone, Debug)]
pub struct Gamma {
    /// Shape parameter (α > 0)
    pub shape: TrackedValue,
    /// Rate parameter (β > 0)
    pub rate: TrackedValue,
}

impl Gamma {
    /// Create a new gamma distribution.
    ///
    /// # Arguments
    /// * `shape` - Shape parameter (must be positive)
    /// * `rate` - Rate parameter (must be positive)
    ///
    /// # Panics
    /// Panics if `shape <= 0` or `rate <= 0` when called with immediate values.
    #[must_use]
    pub fn new(shape: impl Into<TrackedValue>, rate: impl Into<TrackedValue>) -> Self {
        let shape = shape.into();
        let rate = rate.into();

        // Validate parameters if they are immediate values
        if shape.is_immediate() && shape.as_f64() <= 0.0 {
            panic!("Shape must be positive, got {}", shape.as_f64());
        }
        if rate.is_immediate() && rate.as_f64() <= 0.0 {
            panic!("Rate must be positive, got {}", rate.as_f64());
        }

        Self { shape, rate }
    }

    /// Create a new gamma distribution with validation.
    ///
    /// # Errors
    /// Returns error if `shape <= 0` or `rate <= 0` when called with immediate values.
    pub fn try_new(shape: impl Into<TrackedValue>, rate: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let shape = shape.into();
        let rate = rate.into();

        if shape.is_immediate() && shape.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Shape must be positive, got {}",
                shape.as_f64()
            )));
        }
        if rate.is_immediate() && rate.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Rate must be positive, got {}",
                rate.as_f64()
            )));
        }

        Ok(Self { shape, rate })
    }

    /// Standard exponential distribution (Gamma(1, 1)).
    #[must_use]
    pub fn standard_exponential() -> Self {
        Self {
            shape: TrackedValue::immediate(1.0),
            rate: TrackedValue::immediate(1.0),
        }
    }

    /// Get the shape parameter.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> &TrackedValue {
        &self.shape
    }

    /// Get the rate parameter.
    #[must_use]
    #[inline]
    pub const fn rate(&self) -> &TrackedValue {
        &self.rate
    }
}

impl HasDistributionFamily for Gamma {
    type Family = GammaFamily;
}

impl Distribution for Gamma {
    type Value = TrackedValue;
    type Params = GammaParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let shape = self.shape.as_f64();
        let rate = self.rate.as_f64();
        let scale = 1.0 / rate; // aleator-distributions uses scale parameterization

        // Use the same high-performance algorithm as aleator-distributions
        let sample = aleator_distributions::sampling::gamma_with_rng(shape, scale, rng);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.shape.is_immediate() && self.rate.is_immediate() {
            // Immediate computation
            let x = value.as_f64();
            let shape = self.shape.as_f64();
            let rate = self.rate.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // log p(x | α, β) = α * log(β) - log Γ(α) + (α - 1) * log(x) - β * x
            let log_prob = shape * rate.ln() - log_gamma(shape) + (shape - 1.0) * x.ln() - rate * x;
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation for autodiff
            // log p(x | α, β) = α * log(β) - log Γ(α) + (α - 1) * log(x) - β * x
            let log_rate = self.rate.unary_op(&crate::infrastructure::ir::Expr::Log);
            let log_gamma_shape = self.shape.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let log_x = value.unary_op(&crate::infrastructure::ir::Expr::Log);
            let shape_minus_one = self.shape - TrackedValue::immediate(1.0);

            let first_term = self.shape * log_rate;
            let second_term = -log_gamma_shape;
            let third_term = shape_minus_one * log_x;
            let fourth_term = -(self.rate * value);

            first_term + second_term + third_term + fourth_term
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(shape), TrackedValueImpl::Immediate(rate)) = (self.shape.0, self.rate.0) {
            let parameters = GammaParams::try_new(shape, rate)?;
            Ok(DistributionInfo {
                type_name: "Gamma",
                parameters,
                type_id: Some(type_ids::GAMMA),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Gamma"
    }
}

/// Factory function for creating a gamma distribution.
///
/// This mirrors `aleator_distributions::gamma` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::gamma};
///
/// let dist = gamma(2.0, 1.0);
/// let with_tracked_values = gamma(TrackedValue::immediate(3.0), TrackedValue::immediate(2.0));
/// ```
pub fn gamma(shape: impl Into<TrackedValue>, rate: impl Into<TrackedValue>) -> Gamma {
    Gamma::new(shape, rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_gamma_creation() {
        let dist = gamma(2.0, 1.0);
        assert_relative_eq!(dist.shape.as_f64(), 2.0);
        assert_relative_eq!(dist.rate.as_f64(), 1.0);
    }

    #[test]
    fn test_gamma_standard_exponential() {
        let dist = Gamma::standard_exponential();
        assert_relative_eq!(dist.shape.as_f64(), 1.0);
        assert_relative_eq!(dist.rate.as_f64(), 1.0);
    }

    #[test]
    fn test_gamma_log_prob_immediate() {
        let dist = gamma(2.0, 1.0);

        // Valid positive value
        let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
        assert!(log_prob.as_f64().is_finite());

        // Invalid non-positive value
        let log_prob_zero = dist.log_prob(TrackedValue::immediate(0.0));
        assert_eq!(log_prob_zero.as_f64(), f64::NEG_INFINITY);

        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert_eq!(log_prob_neg.as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_gamma_sampling() {
        let dist = gamma(2.0, 1.0);
        let mut rng = Rng::new();

        // Test that all samples are positive
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!(sample > 0.0);
        }
    }

    #[test]
    #[should_panic(expected = "Shape must be positive")]
    fn test_gamma_invalid_shape() {
        let _dist = gamma(-1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "Rate must be positive")]
    fn test_gamma_invalid_rate() {
        let _dist = gamma(1.0, 0.0);
    }

    #[test]
    fn test_gamma_try_new_validation() {
        assert!(Gamma::try_new(1.0, 1.0).is_ok());
        assert!(Gamma::try_new(-1.0, 1.0).is_err());
        assert!(Gamma::try_new(1.0, -1.0).is_err());
    }
}
