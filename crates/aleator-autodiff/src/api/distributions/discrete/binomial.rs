//! Binomial distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::BinomialFamily;
pub use aleator_distributions::BinomialParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use aleator_math::log_gamma;
use fastrand::Rng;

/// Binomial distribution with TrackedValue parameters.
///
/// Models the number of successes in n independent Bernoulli trials.
/// This mirrors `aleator_distributions::Binomial` but works with TrackedValue types
/// for automatic differentiation support.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::binomial};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// // 10 coin flips with probability 0.5 each
/// let dist = binomial(10, 0.5);
///
/// let mut rng = new_rng();
/// let successes = dist.sample(&mut rng);
/// assert!((0.0..=10.0).contains(&successes.as_f64()));
/// ```
#[derive(Clone, Debug)]
pub struct Binomial {
    /// Number of trials (n >= 0)
    pub n: TrackedValue,
    /// Probability of success per trial (0 <= p <= 1)
    pub p: TrackedValue,
}

impl Binomial {
    /// Create a new binomial distribution.
    ///
    /// # Arguments
    /// * `n` - Number of trials (must be non-negative integer)
    /// * `p` - Probability of success (must be in [0, 1])
    ///
    /// # Panics
    /// Panics if `n < 0` or `p` not in [0, 1] when called with immediate values.
    #[must_use]
    pub fn new(n: impl Into<TrackedValue>, p: impl Into<TrackedValue>) -> Self {
        let n = n.into();
        let p = p.into();

        if n.is_immediate() && n.as_f64() < 0.0 {
            panic!("Number of trials must be non-negative, got {}", n.as_f64());
        }
        if p.is_immediate() && !(0.0..=1.0).contains(&p.as_f64()) {
            panic!("Probability must be in [0, 1], got {}", p.as_f64());
        }

        Self { n, p }
    }

    /// Create a new binomial distribution with validation.
    ///
    /// # Errors
    /// Returns error if `n < 0` or `p` not in [0, 1] when called with immediate values.
    pub fn try_new(n: impl Into<TrackedValue>, p: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let n = n.into();
        let p = p.into();

        if n.is_immediate() && n.as_f64() < 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Number of trials must be non-negative, got {}",
                n.as_f64()
            )));
        }
        if p.is_immediate() && !(0.0..=1.0).contains(&p.as_f64()) {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in [0, 1], got {}",
                p.as_f64()
            )));
        }

        Ok(Self { n, p })
    }

    /// Get the number of trials parameter.
    #[must_use]
    #[inline]
    pub const fn n(&self) -> &TrackedValue {
        &self.n
    }

    /// Get the probability parameter.
    #[must_use]
    #[inline]
    pub const fn p(&self) -> &TrackedValue {
        &self.p
    }
}

impl HasDistributionFamily for Binomial {
    type Family = BinomialFamily;
}

impl Distribution for Binomial {
    type Value = TrackedValue;
    type Params = BinomialParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let n = self.n.as_f64() as u32;
        let p = self.p.as_f64();

        // Simple implementation: sum of Bernoulli trials
        let mut successes = 0;
        for _ in 0..n {
            if rng.f64() < p {
                successes += 1;
            }
        }

        TrackedValue::immediate(successes as f64)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.n.is_immediate() && self.p.is_immediate() {
            // Immediate computation
            let k = value.as_f64();
            let n = self.n.as_f64();
            let p = self.p.as_f64();

            // Check if k and n are non-negative integers and k <= n
            if k < 0.0 || n < 0.0 || k > n || (k.fract().abs() > f64::EPSILON) || (n.fract().abs() > f64::EPSILON) {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // Handle edge cases
            if p == 0.0 {
                return TrackedValue::immediate(if k == 0.0 { 0.0 } else { f64::NEG_INFINITY });
            }
            if p == 1.0 {
                return TrackedValue::immediate(if k == n { 0.0 } else { f64::NEG_INFINITY });
            }

            // log p(k | n, p) = log C(n,k) + k*log(p) + (n-k)*log(1-p)
            // log C(n,k) = log Γ(n+1) - log Γ(k+1) - log Γ(n-k+1)
            let log_comb = log_gamma(n + 1.0) - log_gamma(k + 1.0) - log_gamma(n - k + 1.0);
            let log_prob = log_comb + k * p.ln() + (n - k) * (1.0 - p).ln();

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation for autodiff
            // log p(k | n, p) = log C(n,k) + k*log(p) + (n-k)*log(1-p)
            let n_plus_one = self.n + TrackedValue::immediate(1.0);
            let k_plus_one = value + TrackedValue::immediate(1.0);
            let n_minus_k_plus_one = self.n - value + TrackedValue::immediate(1.0);

            let log_gamma_n_plus_one = n_plus_one.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let log_gamma_k_plus_one = k_plus_one.unary_op(&crate::infrastructure::ir::Expr::LogGamma);
            let log_gamma_n_minus_k_plus_one = n_minus_k_plus_one.unary_op(&crate::infrastructure::ir::Expr::LogGamma);

            let log_comb = log_gamma_n_plus_one - log_gamma_k_plus_one - log_gamma_n_minus_k_plus_one;

            let log_p = self.p.unary_op(&crate::infrastructure::ir::Expr::Log);
            let one_minus_p = TrackedValue::immediate(1.0) - self.p;
            let log_one_minus_p = one_minus_p.unary_op(&crate::infrastructure::ir::Expr::Log);
            let n_minus_k = self.n - value;

            log_comb + value * log_p + n_minus_k * log_one_minus_p
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let (TrackedValueImpl::Immediate(n), TrackedValueImpl::Immediate(p)) = (self.n.0, self.p.0) {
            let parameters = BinomialParams::try_new(n as u32, p)?;
            Ok(DistributionInfo {
                type_name: "Binomial",
                parameters,
                type_id: Some(type_ids::BINOMIAL),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Binomial"
    }
}

/// Factory function for creating a binomial distribution.
///
/// This mirrors `aleator_distributions::binomial` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::binomial};
///
/// let fair_coins = binomial(10, 0.5);
/// let biased_coins = binomial(5, 0.8);
/// let with_tracked_values = binomial(TrackedValue::immediate(20.0), TrackedValue::immediate(0.3));
/// ```
pub fn binomial(n: impl Into<TrackedValue>, p: impl Into<TrackedValue>) -> Binomial {
    Binomial::new(n, p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_binomial_creation() {
        let dist = binomial(10, 0.5);
        assert_relative_eq!(dist.n.as_f64(), 10.0);
        assert_relative_eq!(dist.p.as_f64(), 0.5);
    }

    #[test]
    fn test_binomial_log_prob_immediate() {
        let dist = binomial(10, 0.5);

        // Test valid values
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        assert!(log_prob_0.as_f64().is_finite());

        let log_prob_5 = dist.log_prob(TrackedValue::immediate(5.0));
        assert!(log_prob_5.as_f64().is_finite());

        let log_prob_10 = dist.log_prob(TrackedValue::immediate(10.0));
        assert!(log_prob_10.as_f64().is_finite());

        // Test invalid values
        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert_eq!(log_prob_neg.as_f64(), f64::NEG_INFINITY);

        let log_prob_high = dist.log_prob(TrackedValue::immediate(11.0));
        assert_eq!(log_prob_high.as_f64(), f64::NEG_INFINITY);

        let log_prob_frac = dist.log_prob(TrackedValue::immediate(2.5));
        assert_eq!(log_prob_frac.as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_binomial_sampling() {
        let dist = binomial(10, 0.5);
        let mut rng = Rng::new();

        // Test that all samples are in [0, 10] and integers
        for _ in 0..20 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!(sample.fract().abs() < f64::EPSILON); // Should be integer
            assert!((0.0..=10.0).contains(&sample));
        }
    }

    #[test]
    fn test_binomial_edge_cases() {
        // Test with p = 0
        let dist_zero = binomial(5, 0.0);
        let log_prob_0 = dist_zero.log_prob(TrackedValue::immediate(0.0));
        assert_relative_eq!(log_prob_0.as_f64(), 0.0);
        let log_prob_1 = dist_zero.log_prob(TrackedValue::immediate(1.0));
        assert_eq!(log_prob_1.as_f64(), f64::NEG_INFINITY);

        // Test with p = 1
        let dist_one = binomial(5, 1.0);
        let log_prob_5 = dist_one.log_prob(TrackedValue::immediate(5.0));
        assert_relative_eq!(log_prob_5.as_f64(), 0.0);
        let log_prob_4 = dist_one.log_prob(TrackedValue::immediate(4.0));
        assert_eq!(log_prob_4.as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    #[should_panic(expected = "Number of trials must be non-negative")]
    fn test_binomial_invalid_n() {
        let _dist = binomial(-1, 0.5);
    }

    #[test]
    #[should_panic(expected = "Probability must be in [0, 1]")]
    fn test_binomial_invalid_p() {
        let _dist = binomial(10, 1.5);
    }

    #[test]
    fn test_binomial_try_new_validation() {
        assert!(Binomial::try_new(10, 0.5).is_ok());
        assert!(Binomial::try_new(-1, 0.5).is_err());
        assert!(Binomial::try_new(10, -0.1).is_err());
        assert!(Binomial::try_new(10, 1.1).is_err());
    }
}
