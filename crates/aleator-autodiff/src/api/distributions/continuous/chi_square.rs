//! Chi-square distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::ChiSquareFamily;
pub use aleator_distributions::ChiSquareParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

/// Chi-square distribution with TrackedValue parameters.
///
/// A special case of the gamma distribution, commonly used in statistical testing.
/// This mirrors `aleator_distributions::ChiSquare` but works with TrackedValue types
/// for automatic differentiation support.
#[derive(Clone, Debug)]
pub struct ChiSquare {
    /// Degrees of freedom parameter (k > 0)
    pub k: TrackedValue,
}

impl ChiSquare {
    /// Create a new chi-square distribution.
    #[must_use]
    pub fn new(k: impl Into<TrackedValue>) -> Self {
        let k = k.into();

        if k.is_immediate() && k.as_f64() <= 0.0 {
            panic!("Degrees of freedom must be positive, got {}", k.as_f64());
        }

        Self { k }
    }

    /// Create a new chi-square distribution with validation.
    pub fn try_new(k: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let k = k.into();

        if k.is_immediate() && k.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Degrees of freedom must be positive, got {}",
                k.as_f64()
            )));
        }

        Ok(Self { k })
    }

    #[must_use]
    #[inline]
    pub const fn k(&self) -> &TrackedValue {
        &self.k
    }
}

impl HasDistributionFamily for ChiSquare {
    type Family = ChiSquareFamily;
}

impl Distribution for ChiSquare {
    type Value = TrackedValue;
    type Params = ChiSquareParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let k = self.k.as_f64();
        // Chi-square(k) is Gamma(k/2, 1/2)
        let sample = aleator_distributions::sampling::gamma_with_rng(k / 2.0, 0.5, rng);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.k.is_immediate() {
            let x = value.as_f64();
            let k = self.k.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // Use gamma log prob: Chi-square(k) is Gamma(k/2, 1/2)
            let shape = k / 2.0;
            let rate: f64 = 2.0;
            let log_prob = shape * rate.ln() - aleator_math::log_gamma(shape) + (shape - 1.0) * x.ln() - rate * x;
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let half_k = self.k / TrackedValue::immediate(2.0);
            let log_gamma_half_k = half_k.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let log_x = value.unary_op(&crate::infrastructure::ir::Expr::Log);
            let half_k_minus_one = half_k - TrackedValue::immediate(1.0);
            let log_2 = TrackedValue::immediate(2.0_f64.ln());

            half_k * log_2 - log_gamma_half_k + half_k_minus_one * log_x - value
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let TrackedValueImpl::Immediate(k) = self.k.0 {
            let parameters = ChiSquareParams::try_new(k as u32)?;
            Ok(DistributionInfo {
                type_name: "ChiSquare",
                parameters,
                type_id: Some(type_ids::CHI_SQUARE),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "ChiSquare"
    }
}

/// Factory function for creating a chi-square distribution.
pub fn chi_square(k: impl Into<TrackedValue>) -> ChiSquare {
    ChiSquare::new(k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_chi_square_creation() {
        let dist = chi_square(3.0);
        assert_relative_eq!(dist.k.as_f64(), 3.0);
    }

    #[test]
    #[should_panic(expected = "Degrees of freedom must be positive")]
    fn test_chi_square_invalid_k() {
        let _dist = chi_square(0.0);
    }

    #[test]
    fn test_chi_square_try_new_validation() {
        assert!(ChiSquare::try_new(1.0).is_ok());
        assert!(ChiSquare::try_new(0.0).is_err());
    }
}
