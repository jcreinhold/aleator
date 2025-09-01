//! Normal (Gaussian) distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::NormalFamily;
pub use aleator_distributions::NormalParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;
use std::f64::consts::PI;

/// Normal (Gaussian) distribution with TrackedValue parameters.
///
/// This mirrors `aleator_distributions::Normal` but works with TrackedValue types
/// for automatic differentiation support. Uses the same high-performance
/// algorithms including ziggurat sampling.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::normal};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// // Standard normal distribution
/// let standard = normal(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = standard.sample(&mut rng);
/// println!("Sample: {}", sample.as_f64());
/// ```
#[derive(Clone, Debug)]
pub struct Normal {
    /// Mean parameter
    pub mean: TrackedValue,
    /// Standard deviation parameter (must be positive)
    pub std: TrackedValue,
}

impl Normal {
    /// Create a new normal distribution.
    ///
    /// # Arguments
    /// * `mean` - Mean parameter (location)
    /// * `std` - Standard deviation parameter (scale, must be positive)
    ///
    /// # Panics
    /// Panics if `std <= 0` when called with immediate values.
    #[must_use]
    pub fn new(mean: impl Into<TrackedValue>, std: impl Into<TrackedValue>) -> Self {
        let mean = mean.into();
        let std = std.into();

        // Validate parameters if they are immediate values
        if std.is_immediate() && std.as_f64() <= 0.0 {
            panic!("Standard deviation must be positive, got {}", std.as_f64());
        }

        Self { mean, std }
    }

    /// Create a new normal distribution with validation.
    ///
    /// # Errors
    /// Returns error if `std <= 0` when called with immediate values.
    pub fn try_new(mean: impl Into<TrackedValue>, std: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let mean = mean.into();
        let std = std.into();

        if std.is_immediate() && std.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Standard deviation must be positive, got {}",
                std.as_f64()
            )));
        }

        Ok(Self { mean, std })
    }

    /// Standard normal distribution (mean=0, std=1).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            mean: TrackedValue::immediate(0.0),
            std: TrackedValue::immediate(1.0),
        }
    }

    /// Get the mean parameter.
    #[must_use]
    #[inline]
    pub const fn mean(&self) -> &TrackedValue {
        &self.mean
    }

    /// Get the standard deviation parameter.
    #[must_use]
    #[inline]
    pub const fn std(&self) -> &TrackedValue {
        &self.std
    }
}

impl HasDistributionFamily for Normal {
    type Family = NormalFamily;
}

impl Distribution for Normal {
    type Value = TrackedValue;
    type Params = NormalParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let mean = self.mean.as_f64();
        let std = self.std.as_f64();

        // Use the same high-performance ziggurat algorithm as aleator-distributions
        let z = aleator_distributions::sampling::ziggurat_normal(rng);
        TrackedValue::immediate(z.mul_add(std, mean))
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.mean.is_immediate() && self.std.is_immediate() {
            // Immediate computation
            let x = value.as_f64();
            let mean = self.mean.as_f64();
            let std = self.std.as_f64();

            let z = (x - mean) / std;
            let log_prob = (-0.5 * z).mul_add(z, -0.5 * (2.0 * PI).ln() - std.ln());
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation for autodiff
            let diff = value - self.mean;
            let z = diff / self.std;
            let z_squared = z * z;

            let log_2pi = TrackedValue::immediate((2.0 * PI).ln());
            let log_std = self.std.unary_op(&crate::infrastructure::ir::Expr::Log);
            let half_z_squared = TrackedValue::immediate(0.5) * z_squared;

            TrackedValue::immediate(-0.5) * log_2pi - log_std - half_z_squared
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(mean), TrackedValueImpl::Immediate(std)) = (self.mean.0, self.std.0) {
            let parameters = NormalParams::try_new(mean, std)?;
            Ok(DistributionInfo {
                type_name: "Normal",
                parameters,
                type_id: Some(type_ids::NORMAL),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Normal"
    }
}

/// Factory function for creating a normal distribution.
///
/// This mirrors `aleator_distributions::normal` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::normal};
///
/// let dist = normal(0.0, 1.0);
/// let dist_with_values = normal(TrackedValue::immediate(100.0), TrackedValue::immediate(15.0));
/// ```
pub fn normal(mean: impl Into<TrackedValue>, std: impl Into<TrackedValue>) -> Normal {
    Normal::new(mean, std)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_normal_creation() {
        let dist = normal(0.0, 1.0);
        assert_relative_eq!(dist.mean.as_f64(), 0.0);
        assert_relative_eq!(dist.std.as_f64(), 1.0);
    }

    #[test]
    fn test_normal_standard() {
        let dist = Normal::standard();
        assert_relative_eq!(dist.mean.as_f64(), 0.0);
        assert_relative_eq!(dist.std.as_f64(), 1.0);
    }

    #[test]
    fn test_normal_log_prob_immediate() {
        let dist = normal(0.0, 1.0);
        let log_prob = dist.log_prob(TrackedValue::immediate(0.0));
        let expected = -0.5 * (2.0 * PI).ln();
        assert!((log_prob.as_f64() - expected).abs() < 1e-10);
    }

    #[test]
    fn test_normal_sampling() {
        let dist = normal(0.0, 1.0);
        let mut rng = Rng::new();

        // Test that sampling doesn't panic
        for _ in 0..10 {
            let _sample = dist.sample(&mut rng);
        }
    }

    #[test]
    #[should_panic(expected = "Standard deviation must be positive")]
    fn test_normal_invalid_std() {
        let _dist = normal(0.0, -1.0);
    }

    #[test]
    fn test_normal_try_new_validation() {
        assert!(Normal::try_new(0.0, 1.0).is_ok());
        assert!(Normal::try_new(0.0, -1.0).is_err());
        assert!(Normal::try_new(0.0, 0.0).is_err());
    }
}
