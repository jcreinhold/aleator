//! Laplace distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::LaplaceFamily;
pub use aleator_distributions::LaplaceParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

/// Laplace distribution with TrackedValue parameters.
///
/// Also known as the double exponential distribution. Models the difference
/// between two independent exponential variables.
/// This mirrors `aleator_distributions::Laplace` but works with TrackedValue types
/// for automatic differentiation support.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::laplace};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// // Standard Laplace distribution
/// let dist = laplace(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = dist.sample(&mut rng);
/// ```
#[derive(Clone, Debug)]
pub struct Laplace {
    /// Location parameter (μ)
    pub location: TrackedValue,
    /// Scale parameter (b > 0)
    pub scale: TrackedValue,
}

impl Laplace {
    /// Create a new Laplace distribution.
    ///
    /// # Arguments
    /// * `location` - Location parameter
    /// * `scale` - Scale parameter (must be positive)
    ///
    /// # Panics
    /// Panics if `scale <= 0` when called with immediate values.
    #[must_use]
    pub fn new(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Self {
        let location = location.into();
        let scale = scale.into();

        if scale.is_immediate() && scale.as_f64() <= 0.0 {
            panic!("Scale must be positive, got {}", scale.as_f64());
        }

        Self { location, scale }
    }

    /// Create a new Laplace distribution with validation.
    ///
    /// # Errors
    /// Returns error if `scale <= 0` when called with immediate values.
    pub fn try_new(
        location: impl Into<TrackedValue>,
        scale: impl Into<TrackedValue>,
    ) -> Result<Self, DistributionError> {
        let location = location.into();
        let scale = scale.into();

        if scale.is_immediate() && scale.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {}",
                scale.as_f64()
            )));
        }

        Ok(Self { location, scale })
    }

    /// Standard Laplace distribution (location=0, scale=1).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            location: TrackedValue::immediate(0.0),
            scale: TrackedValue::immediate(1.0),
        }
    }

    /// Get the location parameter.
    #[must_use]
    #[inline]
    pub const fn location(&self) -> &TrackedValue {
        &self.location
    }

    /// Get the scale parameter.
    #[must_use]
    #[inline]
    pub const fn scale(&self) -> &TrackedValue {
        &self.scale
    }
}

impl HasDistributionFamily for Laplace {
    type Family = LaplaceFamily;
}

impl Distribution for Laplace {
    type Value = TrackedValue;
    type Params = LaplaceParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let location = self.location.as_f64();
        let scale = self.scale.as_f64();

        // Use inverse CDF method: x = μ - b * sign(u) * ln(1 - 2|u|)
        // where u is uniform in (-0.5, 0.5)
        let u = rng.f64() - 0.5;
        let sample = if u >= 0.0 {
            location - scale * (1.0 - 2.0 * u).ln()
        } else {
            location + scale * (1.0 + 2.0 * u).ln()
        };
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.location.is_immediate() && self.scale.is_immediate() {
            // Immediate computation
            let x = value.as_f64();
            let location = self.location.as_f64();
            let scale = self.scale.as_f64();

            // log p(x | μ, b) = -ln(2b) - |x - μ| / b
            let abs_diff = (x - location).abs();
            let log_prob = -(2.0 * scale).ln() - abs_diff / scale;
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation for autodiff
            // log p(x | μ, b) = -ln(2b) - |x - μ| / b
            let diff = value - self.location;
            let abs_diff = diff.unary_op(&crate::infrastructure::ir::Expr::Abs);
            let two_scale = TrackedValue::immediate(2.0) * self.scale;
            let log_two_scale = two_scale.unary_op(&crate::infrastructure::ir::Expr::Log);

            -log_two_scale - (abs_diff / self.scale)
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(location), TrackedValueImpl::Immediate(scale)) =
            (self.location.0, self.scale.0)
        {
            let parameters = LaplaceParams::try_new(location, scale)?;
            Ok(DistributionInfo {
                type_name: "Laplace",
                parameters,
                type_id: Some(type_ids::LAPLACE),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Laplace"
    }
}

/// Factory function for creating a Laplace distribution.
///
/// This mirrors `aleator_distributions::laplace` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::laplace};
///
/// let standard = laplace(0.0, 1.0);
/// let shifted = laplace(2.0, 0.5);
/// let with_tracked_values = laplace(TrackedValue::immediate(1.0), TrackedValue::immediate(2.0));
/// ```
pub fn laplace(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Laplace {
    Laplace::new(location, scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_laplace_creation() {
        let dist = laplace(1.0, 2.0);
        assert_relative_eq!(dist.location.as_f64(), 1.0);
        assert_relative_eq!(dist.scale.as_f64(), 2.0);
    }

    #[test]
    fn test_laplace_standard() {
        let dist = Laplace::standard();
        assert_relative_eq!(dist.location.as_f64(), 0.0);
        assert_relative_eq!(dist.scale.as_f64(), 1.0);
    }

    #[test]
    fn test_laplace_log_prob_immediate() {
        let dist = laplace(0.0, 1.0);

        // Test at location (should be maximum)
        let log_prob_center = dist.log_prob(TrackedValue::immediate(0.0));
        let expected = -(2.0_f64).ln(); // -ln(2b) with b=1
        assert_relative_eq!(log_prob_center.as_f64(), expected);

        // Test symmetric points
        let log_prob_pos = dist.log_prob(TrackedValue::immediate(1.0));
        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert_relative_eq!(log_prob_pos.as_f64(), log_prob_neg.as_f64());
    }

    #[test]
    fn test_laplace_sampling() {
        let dist = laplace(0.0, 1.0);
        let mut rng = Rng::new();

        // Test that sampling doesn't panic
        for _ in 0..10 {
            let _sample = dist.sample(&mut rng);
        }
    }

    #[test]
    #[should_panic(expected = "Scale must be positive")]
    fn test_laplace_invalid_scale() {
        let _dist = laplace(0.0, -1.0);
    }

    #[test]
    fn test_laplace_try_new_validation() {
        assert!(Laplace::try_new(0.0, 1.0).is_ok());
        assert!(Laplace::try_new(0.0, -1.0).is_err());
        assert!(Laplace::try_new(0.0, 0.0).is_err());
    }
}
