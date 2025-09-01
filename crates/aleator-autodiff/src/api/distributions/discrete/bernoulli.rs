//! Bernoulli distribution with TrackedValue parameters.

use crate::api::distributions::HasDistributionFamily;
use crate::api::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::distributions::BernoulliFamily;
pub use aleator_distributions::BernoulliParams;
use aleator_distributions::{Distribution, DistributionError, DistributionInfo, type_ids};
use fastrand::Rng;

/// Bernoulli distribution with TrackedValue parameters.
///
/// Models binary outcomes (coin flips) with probability p of success.
/// Returns 1.0 for success and 0.0 for failure.
/// This mirrors `aleator_distributions::Bernoulli` but works with TrackedValue types
/// for automatic differentiation support.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::bernoulli};
/// use aleator_autodiff::api::sampling::new_rng;
///
/// // Fair coin
/// let fair_coin = bernoulli(0.5);
///
/// let mut rng = new_rng();
/// let flip = fair_coin.sample(&mut rng);
/// assert!(flip.as_f64() == 0.0 || flip.as_f64() == 1.0);
/// ```
#[derive(Clone, Debug)]
pub struct Bernoulli {
    /// Probability of success (0 ≤ p ≤ 1)
    pub p: TrackedValue,
}

impl Bernoulli {
    /// Create a new Bernoulli distribution.
    ///
    /// # Arguments
    /// * `p` - Probability of success (must be in [0, 1])
    ///
    /// # Panics
    /// Panics if `p` is not in [0, 1] when called with immediate values.
    #[must_use]
    pub fn new(p: impl Into<TrackedValue>) -> Self {
        let p = p.into();

        if p.is_immediate() && !(0.0..=1.0).contains(&p.as_f64()) {
            panic!("Probability must be in [0, 1], got {}", p.as_f64());
        }

        Self { p }
    }

    /// Create a new Bernoulli distribution with validation.
    ///
    /// # Errors
    /// Returns error if `p` is not in [0, 1] when called with immediate values.
    pub fn try_new(p: impl Into<TrackedValue>) -> Result<Self, DistributionError> {
        let p = p.into();

        if p.is_immediate() && !(0.0..=1.0).contains(&p.as_f64()) {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in [0, 1], got {}",
                p.as_f64()
            )));
        }

        Ok(Self { p })
    }

    /// Fair coin (p = 0.5).
    #[must_use]
    pub fn fair() -> Self {
        Self {
            p: TrackedValue::immediate(0.5),
        }
    }

    /// Always true (p = 1).
    #[must_use]
    pub fn always() -> Self {
        Self {
            p: TrackedValue::immediate(1.0),
        }
    }

    /// Never true (p = 0).
    #[must_use]
    pub fn never() -> Self {
        Self {
            p: TrackedValue::immediate(0.0),
        }
    }

    /// Get the probability parameter.
    #[must_use]
    #[inline]
    pub const fn p(&self) -> &TrackedValue {
        &self.p
    }
}

impl HasDistributionFamily for Bernoulli {
    type Family = BernoulliFamily;
}

impl Distribution for Bernoulli {
    type Value = TrackedValue;
    type Params = BernoulliParams;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let p = self.p.as_f64();

        // More efficient than generating a uniform and comparing
        // Uses the fact that fastrand generates integers uniformly
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let threshold = (p * 18_446_744_073_709_551_616.0) as u64;
        let sample = if rng.u64(..) < threshold { 1.0 } else { 0.0 };
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.p.is_immediate() {
            // Immediate computation
            let x = value.as_f64();
            let p = self.p.as_f64();

            if (x - 1.0).abs() < f64::EPSILON {
                // x = 1, return log(p)
                let log_p = if p > 0.0 { p.ln() } else { f64::NEG_INFINITY };
                TrackedValue::immediate(log_p)
            } else if x.abs() < f64::EPSILON {
                // x = 0, return log(1-p)
                let log_1_minus_p = if p < 1.0 { (1.0 - p).ln() } else { f64::NEG_INFINITY };
                TrackedValue::immediate(log_1_minus_p)
            } else {
                // Invalid value
                TrackedValue::immediate(f64::NEG_INFINITY)
            }
        } else {
            // Graph-based computation for autodiff
            // log p(x | p) = x * log(p) + (1 - x) * log(1 - p)
            let log_p = self.p.unary_op(&crate::infrastructure::ir::Expr::Log);
            let one_minus_p = TrackedValue::immediate(1.0) - self.p;
            let log_one_minus_p = one_minus_p.unary_op(&crate::infrastructure::ir::Expr::Log);
            let one_minus_x = TrackedValue::immediate(1.0) - value;

            value * log_p + one_minus_x * log_one_minus_p
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        if let TrackedValueImpl::Immediate(p) = self.p.0 {
            let parameters = BernoulliParams::try_new(p)?;
            Ok(DistributionInfo {
                type_name: "Bernoulli",
                parameters,
                type_id: Some(type_ids::BERNOULLI),
            })
        } else {
            return Err(DistributionError::InvalidParameter("".to_string()));
        }
    }

    fn type_name(&self) -> &'static str {
        "Bernoulli"
    }
}

/// Factory function for creating a Bernoulli distribution.
///
/// This mirrors `aleator_distributions::bernoulli` but accepts TrackedValue types.
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::{TrackedValue, distributions::bernoulli};
///
/// let fair_coin = bernoulli(0.5);
/// let biased_coin = bernoulli(0.8);
/// let with_tracked_value = bernoulli(TrackedValue::immediate(0.3));
/// ```
pub fn bernoulli(p: impl Into<TrackedValue>) -> Bernoulli {
    Bernoulli::new(p)
}

/// Factory function for creating a fair coin (Bernoulli(0.5)).
///
/// # Examples
///
/// ```rust
/// use aleator_autodiff::api::distributions::flip;
///
/// let fair_coin = flip();
/// ```
pub fn flip() -> Bernoulli {
    Bernoulli::fair()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_bernoulli_creation() {
        let dist = bernoulli(0.3);
        assert_relative_eq!(dist.p.as_f64(), 0.3);
    }

    #[test]
    fn test_bernoulli_fair() {
        let dist = Bernoulli::fair();
        assert_relative_eq!(dist.p.as_f64(), 0.5);
    }

    #[test]
    fn test_bernoulli_always_never() {
        let always = Bernoulli::always();
        assert_relative_eq!(always.p.as_f64(), 1.0);

        let never = Bernoulli::never();
        assert_relative_eq!(never.p.as_f64(), 0.0);
    }

    #[test]
    fn test_bernoulli_log_prob_immediate() {
        let dist = bernoulli(0.6);

        // Success (x = 1)
        let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
        let expected_1 = 0.6_f64.ln();
        assert_relative_eq!(log_prob_1.as_f64(), expected_1);

        // Failure (x = 0)
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        let expected_0 = 0.4_f64.ln();
        assert_relative_eq!(log_prob_0.as_f64(), expected_0);

        // Invalid value
        let log_prob_invalid = dist.log_prob(TrackedValue::immediate(0.5));
        assert_eq!(log_prob_invalid.as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_bernoulli_sampling() {
        let dist = bernoulli(0.5);
        let mut rng = Rng::new();

        // Test that all samples are either 0 or 1
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!(sample == 0.0 || sample == 1.0);
        }
    }

    #[test]
    fn test_flip_factory() {
        let coin = flip();
        assert_relative_eq!(coin.p.as_f64(), 0.5);
    }

    #[test]
    #[should_panic(expected = "Probability must be in [0, 1]")]
    fn test_bernoulli_invalid_p_high() {
        let _dist = bernoulli(1.5);
    }

    #[test]
    #[should_panic(expected = "Probability must be in [0, 1]")]
    fn test_bernoulli_invalid_p_low() {
        let _dist = bernoulli(-0.1);
    }

    #[test]
    fn test_bernoulli_try_new_validation() {
        assert!(Bernoulli::try_new(0.5).is_ok());
        assert!(Bernoulli::try_new(0.0).is_ok());
        assert!(Bernoulli::try_new(1.0).is_ok());
        assert!(Bernoulli::try_new(-0.1).is_err());
        assert!(Bernoulli::try_new(1.1).is_err());
    }
}
