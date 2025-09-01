//! F-distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::FDistributionFamily;
pub use aleator_distributions::FDistributionParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use aleator_math::log_gamma;
use fastrand::Rng;

/// F-distribution with TrackedValue parameters.
///
/// Used in hypothesis testing, particularly ANOVA.
/// This mirrors `aleator_distributions::FDistribution` but works with TrackedValue types
/// for automatic differentiation support.
#[derive(Clone, Debug)]
pub struct FDistribution {
    /// First degrees of freedom parameter (d1 > 0)
    pub d1: TrackedValue,
    /// Second degrees of freedom parameter (d2 > 0)
    pub d2: TrackedValue,
}

impl FDistribution {
    /// Create a new F-distribution.
    #[must_use]
    pub fn new(d1: impl Into<TrackedValue>, d2: impl Into<TrackedValue>) -> Self {
        let d1 = d1.into();
        let d2 = d2.into();

        if d1.is_immediate() && d1.as_f64() <= 0.0 {
            panic!("First degrees of freedom must be positive, got {}", d1.as_f64());
        }
        if d2.is_immediate() && d2.as_f64() <= 0.0 {
            panic!("Second degrees of freedom must be positive, got {}", d2.as_f64());
        }

        Self { d1, d2 }
    }

    /// Create a new F-distribution with validation.
    pub fn try_new(d1: impl Into<TrackedValue>, d2: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let d1 = d1.into();
        let d2 = d2.into();

        if d1.is_immediate() && d1.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "First degrees of freedom must be positive, got {}",
                d1.as_f64()
            )));
        }
        if d2.is_immediate() && d2.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Second degrees of freedom must be positive, got {}",
                d2.as_f64()
            )));
        }

        Ok(Self { d1, d2 })
    }

    #[must_use]
    #[inline]
    pub const fn d1(&self) -> &TrackedValue {
        &self.d1
    }

    #[must_use]
    #[inline]
    pub const fn d2(&self) -> &TrackedValue {
        &self.d2
    }
}

impl HasDistributionFamily for FDistribution {
    type Family = FDistributionFamily;
}

impl Distribution for FDistribution {
    type Value = TrackedValue;
    type Params = FDistributionParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let d1 = self.d1.as_f64();
        let d2 = self.d2.as_f64();

        // F(d1,d2) = (X1/d1) / (X2/d2) where X1 ~ Chi2(d1), X2 ~ Chi2(d2)
        let chi1 = aleator_distributions::sampling::gamma_with_rng(d1 / 2.0, 0.5, rng);
        let chi2 = aleator_distributions::sampling::gamma_with_rng(d2 / 2.0, 0.5, rng);

        let sample = (chi1 / d1) / (chi2 / d2);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.d1.is_immediate() && self.d2.is_immediate() {
            let x = value.as_f64();
            let d1 = self.d1.as_f64();
            let d2 = self.d2.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // log p(x | d1, d2) = log Γ((d1+d2)/2) - log Γ(d1/2) - log Γ(d2/2) + (d1/2)*log(d1/d2) + (d1/2-1)*log(x) - ((d1+d2)/2)*log(1 + d1*x/d2)
            let log_gamma_half_sum = log_gamma((d1 + d2) / 2.0);
            let log_gamma_half_d1 = log_gamma(d1 / 2.0);
            let log_gamma_half_d2 = log_gamma(d2 / 2.0);

            let log_prob = log_gamma_half_sum - log_gamma_half_d1 - log_gamma_half_d2
                + (d1 / 2.0) * (d1 / d2).ln()
                + (d1 / 2.0 - 1.0) * x.ln()
                - ((d1 + d2) / 2.0) * (1.0 + d1 * x / d2).ln();

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let half_d1 = self.d1 / TrackedValue::immediate(2.0);
            let half_d2 = self.d2 / TrackedValue::immediate(2.0);
            let half_sum = (self.d1 + self.d2) / TrackedValue::immediate(2.0);

            let log_gamma_half_sum = half_sum.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let log_gamma_half_d1 = half_d1.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let log_gamma_half_d2 = half_d2.unary_op(&crate::infrastructure::ir::Expr::LogGamma);

            let d1_over_d2 = self.d1 / self.d2;
            let log_d1_over_d2 = d1_over_d2.unary_op(&crate::infrastructure::ir::Expr::Log);
            let log_x = value.unary_op(&crate::infrastructure::ir::Expr::Log);

            let d1_x_over_d2 = self.d1 * value / self.d2;
            let one_plus_term = TrackedValue::immediate(1.0) + d1_x_over_d2;
            let log_one_plus_term = one_plus_term.unary_op(&crate::infrastructure::ir::Expr::Log);

            let half_d1_minus_one = half_d1 - TrackedValue::immediate(1.0);

            log_gamma_half_sum - log_gamma_half_d1 - log_gamma_half_d2
                + half_d1 * log_d1_over_d2
                + half_d1_minus_one * log_x
                - half_sum * log_one_plus_term
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(d1), TrackedValueImpl::Immediate(d2)) = (self.d1.0, self.d2.0) {
            let parameters = FDistributionParams::try_new(d1, d2)?;
            Ok(DistributionInfo {
                type_name: "FDistribution",
                parameters,
                type_id: Some(type_ids::F_DISTRIBUTION),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "FDistribution"
    }
}

/// Factory function for creating an F-distribution.
pub fn f_distribution(d1: impl Into<TrackedValue>, d2: impl Into<TrackedValue>) -> FDistribution {
    FDistribution::new(d1, d2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_f_distribution_creation() {
        let dist = f_distribution(5.0, 10.0);
        assert_relative_eq!(dist.d1.as_f64(), 5.0);
        assert_relative_eq!(dist.d2.as_f64(), 10.0);
    }

    #[test]
    #[should_panic(expected = "First degrees of freedom must be positive")]
    fn test_f_distribution_invalid_d1() {
        let _dist = f_distribution(0.0, 5.0);
    }

    #[test]
    fn test_f_distribution_try_new_validation() {
        assert!(FDistribution::try_new(1.0, 1.0).is_ok());
        assert!(FDistribution::try_new(0.0, 1.0).is_err());
        assert!(FDistribution::try_new(1.0, 0.0).is_err());
    }
}
