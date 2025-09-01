//! Beta distribution with TrackedValue parameters.

use super::super::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::BetaFamily;
pub use aleator_distributions::BetaParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use aleator_math::log_gamma;
use fastrand::Rng;

/// Beta distribution with TrackedValue parameters.
///
/// Common for modeling probabilities and proportions.
/// This mirrors `aleator_distributions::Beta` but works with TrackedValue types
/// for automatic differentiation support.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::beta};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// // Uniform prior over probabilities
/// let uniform_prior = beta(1.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = uniform_prior.sample(&mut rng);
/// assert!((0.0..=1.0).contains(&sample.as_f64()));
/// ```
#[derive(Clone, Debug)]
pub struct Beta {
    /// First shape parameter (α > 0)
    pub alpha: TrackedValue,
    /// Second shape parameter (β > 0)
    pub beta: TrackedValue,
}

impl Beta {
    /// Create a new beta distribution.
    ///
    /// # Arguments
    /// * `alpha` - First shape parameter (must be positive)
    /// * `beta` - Second shape parameter (must be positive)
    ///
    /// # Panics
    /// Panics if `alpha <= 0` or `beta <= 0` when called with immediate values.
    #[must_use]
    pub fn new(alpha: impl Into<TrackedValue>, beta: impl Into<TrackedValue>) -> Self {
        let alpha = alpha.into();
        let beta = beta.into();

        // Validate parameters if they are immediate values
        if alpha.is_immediate() && alpha.as_f64() <= 0.0 {
            panic!("Alpha must be positive, got {}", alpha.as_f64());
        }
        if beta.is_immediate() && beta.as_f64() <= 0.0 {
            panic!("Beta must be positive, got {}", beta.as_f64());
        }

        Self { alpha, beta }
    }

    /// Create a new beta distribution with validation.
    ///
    /// # Errors
    /// Returns error if `alpha <= 0` or `beta <= 0` when called with immediate values.
    pub fn try_new(alpha: impl Into<TrackedValue>, beta: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let alpha = alpha.into();
        let beta = beta.into();

        if alpha.is_immediate() && alpha.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Alpha must be positive, got {}",
                alpha.as_f64()
            )));
        }
        if beta.is_immediate() && beta.as_f64() <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Beta must be positive, got {}",
                beta.as_f64()
            )));
        }

        Ok(Self { alpha, beta })
    }

    /// Uniform distribution (Beta(1, 1)).
    #[must_use]
    pub fn uniform() -> Self {
        Self {
            alpha: TrackedValue::immediate(1.0),
            beta: TrackedValue::immediate(1.0),
        }
    }

    /// Jeffreys prior (Beta(0.5, 0.5)).
    #[must_use]
    pub fn jeffreys() -> Self {
        Self {
            alpha: TrackedValue::immediate(0.5),
            beta: TrackedValue::immediate(0.5),
        }
    }

    /// Get the alpha parameter.
    #[must_use]
    #[inline]
    pub const fn alpha(&self) -> &TrackedValue {
        &self.alpha
    }

    /// Get the beta parameter.
    #[must_use]
    #[inline]
    pub const fn beta(&self) -> &TrackedValue {
        &self.beta
    }
}

impl Distribution for Beta {
    type Value = TrackedValue;
    type Params = BetaParams;

    /// Sample from this distribution.
    ///
    /// Uses Cheng's BB algorithm for efficient sampling.
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let alpha = self.alpha.as_f64();
        let beta_param = self.beta.as_f64();

        // Use the same high-performance algorithm as aleator-distributions
        let sample = aleator_distributions::sampling::beta_with_rng(alpha, beta_param, rng);
        TrackedValue::immediate(sample)
    }

    /// Compute the log probability density.
    ///
    /// For immediate values, computes directly. For graph nodes, builds computation graph.
    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.alpha.is_immediate() && self.beta.is_immediate() {
            // Immediate computation
            let x = value.as_f64();
            let alpha = self.alpha.as_f64();
            let beta_param = self.beta.as_f64();

            if x <= 0.0 || x >= 1.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // Use lgamma for numerical stability: log B(α,β) = lgamma(α) + lgamma(β) - lgamma(α+β)
            let log_beta_val = log_gamma(alpha) + log_gamma(beta_param) - log_gamma(alpha + beta_param);
            let log_prob = (alpha - 1.0).mul_add(x.ln(), (beta_param - 1.0) * (1.0 - x).ln()) - log_beta_val;

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation for autodiff
            // log p(x | α, β) = (α - 1) * log(x) + (β - 1) * log(1 - x) - log B(α, β)

            let log_x = value.unary_op(&crate::infrastructure::ir::Expr::Log);
            let one_minus_x = TrackedValue::immediate(1.0) - value;
            let log_one_minus_x = one_minus_x.unary_op(&crate::infrastructure::ir::Expr::Log);

            let alpha_minus_one = self.alpha - TrackedValue::immediate(1.0);
            let beta_minus_one = self.beta - TrackedValue::immediate(1.0);

            let first_term = alpha_minus_one * log_x;
            let second_term = beta_minus_one * log_one_minus_x;

            // log B(α, β) = log Γ(α) + log Γ(β) - log Γ(α + β)
            let log_gamma_alpha = self.alpha.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let log_gamma_beta = self.beta.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let alpha_plus_beta = self.alpha + self.beta;
            let log_gamma_alpha_plus_beta = alpha_plus_beta.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let log_beta_val = log_gamma_alpha + log_gamma_beta - log_gamma_alpha_plus_beta;

            first_term + second_term - log_beta_val
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(alpha), TrackedValueImpl::Immediate(beta)) = (self.alpha.0, self.beta.0) {
            let parameters = BetaParams::try_new(alpha, beta)?;
            Ok(DistributionInfo {
                type_name: "Beta",
                parameters,
                type_id: Some(type_ids::BETA),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Beta"
    }
}

impl HasDistributionFamily for Beta {
    type Family = BetaFamily;
}

/// Factory function for creating a beta distribution.
///
/// This mirrors `aleator_distributions::beta` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::beta};
///
/// let uniform_prior = beta(1.0, 1.0);
/// let jeffreys_prior = beta(0.5, 0.5);
/// let informative_prior = beta(TrackedValue::immediate(2.0), TrackedValue::immediate(5.0));
/// ```
pub fn beta(alpha: impl Into<TrackedValue>, beta: impl Into<TrackedValue>) -> Beta {
    Beta::new(alpha, beta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_beta_creation() {
        let dist = beta(2.0, 3.0);
        assert_relative_eq!(dist.alpha.as_f64(), 2.0);
        assert_relative_eq!(dist.beta.as_f64(), 3.0);
    }

    #[test]
    fn test_beta_uniform() {
        let dist = Beta::uniform();
        assert_relative_eq!(dist.alpha.as_f64(), 1.0);
        assert_relative_eq!(dist.beta.as_f64(), 1.0);
    }

    #[test]
    fn test_beta_jeffreys() {
        let dist = Beta::jeffreys();
        assert_relative_eq!(dist.alpha.as_f64(), 0.5);
        assert_relative_eq!(dist.beta.as_f64(), 0.5);
    }

    #[test]
    fn test_beta_log_prob_immediate() {
        let dist = beta(2.0, 3.0);
        let log_prob = dist.log_prob(TrackedValue::immediate(0.5));
        assert!(log_prob.as_f64().is_finite());

        // Test boundary conditions
        let log_prob_zero = dist.log_prob(TrackedValue::immediate(0.0));
        assert_eq!(log_prob_zero.as_f64(), f64::NEG_INFINITY);

        let log_prob_one = dist.log_prob(TrackedValue::immediate(1.0));
        assert_eq!(log_prob_one.as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_beta_sampling() {
        let dist = beta(2.0, 3.0);
        let mut rng = Rng::new();

        // Test that all samples are in [0, 1]
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!((0.0..=1.0).contains(&sample));
        }
    }

    #[test]
    #[should_panic(expected = "Alpha must be positive")]
    fn test_beta_invalid_alpha() {
        let _dist = beta(-1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "Beta must be positive")]
    fn test_beta_invalid_beta() {
        let _dist = beta(1.0, 0.0);
    }

    #[test]
    fn test_beta_try_new_validation() {
        assert!(Beta::try_new(1.0, 1.0).is_ok());
        assert!(Beta::try_new(-1.0, 1.0).is_err());
        assert!(Beta::try_new(1.0, -1.0).is_err());
    }
}
