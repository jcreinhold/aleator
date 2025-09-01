//! Student's t-distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::StudentTFamily;
pub use aleator_distributions::StudentTParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use aleator_math::log_gamma;
use fastrand::Rng;
use std::f64::consts::PI;

/// Student's t-distribution with TrackedValue parameters.
///
/// Useful for modeling data with heavier tails than a normal distribution.
/// Reduces to a normal distribution as degrees of freedom approaches infinity.
/// This mirrors `aleator_distributions::StudentT` but works with TrackedValue types
/// for automatic differentiation support.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::student_t};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// // Standard t-distribution with 3 degrees of freedom
/// let dist = student_t(3.0);
///
/// let mut rng = new_rng();
/// let sample = dist.sample(&mut rng);
/// ```
#[derive(Clone, Debug)]
pub struct StudentT {
    /// Degrees of freedom parameter (ν > 0)
    pub nu: TrackedValue,
}

impl StudentT {
    /// Create a new Student's t-distribution.
    ///
    /// # Arguments
    /// * `nu` - Degrees of freedom parameter (must be positive)
    ///
    /// # Panics
    /// Panics if `nu <= 0` when called with immediate values.
    #[must_use]
    pub fn new(nu: impl Into<TrackedValue>) -> Self {
        let nu = nu.into();

        if nu.is_immediate() && nu.as_f64() <= 0.0 {
            panic!("Degrees of freedom must be positive, got {}", nu.as_f64());
        }

        Self { nu }
    }

    /// Create a new Student's t-distribution with validation.
    ///
    /// # Errors
    /// Returns error if `nu <= 0` when called with immediate values.
    pub fn try_new(nu: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let nu = nu.into();

        if nu.is_immediate() && nu.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Degrees of freedom must be positive, got {}",
                nu.as_f64()
            )));
        }

        Ok(Self { nu })
    }

    /// Standard t-distribution with 1 degree of freedom (Cauchy distribution).
    #[must_use]
    pub fn cauchy() -> Self {
        Self {
            nu: TrackedValue::immediate(1.0),
        }
    }

    /// Get the degrees of freedom parameter.
    #[must_use]
    #[inline]
    pub const fn nu(&self) -> &TrackedValue {
        &self.nu
    }
}

impl HasDistributionFamily for StudentT {
    type Family = StudentTFamily;
}

impl Distribution for StudentT {
    type Value = TrackedValue;
    type Params = StudentTParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let nu = self.nu.as_f64();

        // Use the fact that if X ~ N(0,1) and Y ~ Gamma(ν/2, 1/2), then
        // X / sqrt(Y * 2/ν) ~ t(ν)

        // Generate standard normal
        let normal = aleator_distributions::sampling::ziggurat_normal(rng);

        // Generate gamma(ν/2, 1/2) using gamma_with_rng
        let gamma_sample = aleator_distributions::sampling::gamma_with_rng(nu / 2.0, 0.5, rng);

        // Apply transformation
        let sample = normal / (gamma_sample * 2.0 / nu).sqrt();
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.nu.is_immediate() {
            // Immediate computation
            let x = value.as_f64();
            let nu = self.nu.as_f64();

            // log p(x | ν) = log Γ((ν+1)/2) - log Γ(ν/2) - 0.5 * log(π*ν) - ((ν+1)/2) * log(1 + x²/ν)
            let log_gamma_half_nu_plus_1 = log_gamma((nu + 1.0) / 2.0);
            let log_gamma_half_nu = log_gamma(nu / 2.0);
            let log_pi_nu = (PI * nu).ln();
            let x_squared_over_nu = x * x / nu;
            let log_one_plus_term = (1.0 + x_squared_over_nu).ln();

            let log_prob =
                log_gamma_half_nu_plus_1 - log_gamma_half_nu - 0.5 * log_pi_nu - ((nu + 1.0) / 2.0) * log_one_plus_term;

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation for autodiff
            let nu_plus_one = self.nu + TrackedValue::immediate(1.0);
            let half_nu_plus_one = nu_plus_one / TrackedValue::immediate(2.0);
            let half_nu = self.nu / TrackedValue::immediate(2.0);

            let log_gamma_half_nu_plus_one = half_nu_plus_one.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let log_gamma_half_nu = half_nu.unary_op(&crate::infrastructure::ir::Expr::LogGamma);

            let pi_nu = TrackedValue::immediate(PI) * self.nu;
            let log_pi_nu = pi_nu.unary_op(&crate::infrastructure::ir::Expr::Log);

            let x_squared = value * value;
            let x_squared_over_nu = x_squared / self.nu;
            let one_plus_term = TrackedValue::immediate(1.0) + x_squared_over_nu;
            let log_one_plus_term = one_plus_term.unary_op(&crate::infrastructure::ir::Expr::Log);

            log_gamma_half_nu_plus_one
                - log_gamma_half_nu
                - TrackedValue::immediate(0.5) * log_pi_nu
                - half_nu_plus_one * log_one_plus_term
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let TrackedValueImpl::Immediate(nu) = self.nu.0 {
            let parameters = StudentTParams::try_new(nu)?;
            Ok(DistributionInfo {
                type_name: "StudentT",
                parameters,
                type_id: Some(type_ids::STUDENT_T),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "StudentT"
    }
}

/// Factory function for creating a Student's t-distribution.
///
/// This mirrors `aleator_distributions::student_t` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::student_t};
///
/// let t1 = student_t(1.0); // Cauchy distribution
/// let t3 = student_t(3.0); // t-distribution with 3 degrees of freedom
/// let with_tracked_value = student_t(TrackedValue::immediate(5.0));
/// ```
pub fn student_t(nu: impl Into<TrackedValue>) -> StudentT {
    StudentT::new(nu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_student_t_creation() {
        let dist = student_t(3.0);
        assert_relative_eq!(dist.nu.as_f64(), 3.0);
    }

    #[test]
    fn test_student_t_cauchy() {
        let dist = StudentT::cauchy();
        assert_relative_eq!(dist.nu.as_f64(), 1.0);
    }

    #[test]
    fn test_student_t_log_prob_immediate() {
        let dist = student_t(1.0); // Cauchy case

        // Test at center (should be maximum for symmetric distribution)
        let log_prob_center = dist.log_prob(TrackedValue::immediate(0.0));
        assert!(log_prob_center.as_f64().is_finite());

        // Test symmetry
        let log_prob_pos = dist.log_prob(TrackedValue::immediate(1.0));
        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert_relative_eq!(log_prob_pos.as_f64(), log_prob_neg.as_f64());
    }

    #[test]
    fn test_student_t_sampling() {
        let dist = student_t(3.0);
        let mut rng = Rng::new();

        // Test that sampling doesn't panic
        for _ in 0..10 {
            let _sample = dist.sample(&mut rng);
        }
    }

    #[test]
    #[should_panic(expected = "Degrees of freedom must be positive")]
    fn test_student_t_invalid_nu() {
        let _dist = student_t(0.0);
    }

    #[test]
    fn test_student_t_try_new_validation() {
        assert!(StudentT::try_new(1.0).is_ok());
        assert!(StudentT::try_new(-1.0).is_err());
        assert!(StudentT::try_new(0.0).is_err());
    }
}
