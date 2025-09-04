#![allow(clippy::arithmetic_side_effects)]

use crate::macros::UniformSample;
use crate::{DiscreteDistribution, Distribution, DistributionError, DistributionInfo, type_ids};
use core::fmt::{self, Debug};
use num_traits::Float;

/// Bernoulli distribution (coin flip) generic over float types.
///
/// Design rationale: Returns 0.0 or 1.0 in the same float type as the parameter.
/// This maintains type consistency - if you're using f32 for memory efficiency,
/// the entire pipeline stays f32. The discrete nature is preserved by only
/// returning two specific values.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Bernoulli, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// // Returns f64 values (0.0 or 1.0)
/// let fair_coin: Bernoulli<f64> = Bernoulli::new(0.5);
///
/// // Returns f32 values (0.0f32 or 1.0f32)
/// let biased_coin = Bernoulli::<f32>::new(0.7);
///
/// let mut rng = new_rng();
/// let flip = fair_coin.sample(&mut rng);
/// assert!(flip == 0.0 || flip == 1.0);
/// ```
#[derive(Clone, Copy, PartialEq)]
pub struct Bernoulli<F: Float = f64> {
    p: F,
    /// Precomputed log(p) for efficiency
    log_p: F,
    /// Precomputed log(1-p) for efficiency
    log_1_minus_p: F,
}

impl<F: Float> Bernoulli<F> {
    /// Create a new Bernoulli distribution.
    ///
    /// # Panics
    ///
    /// Panics if `p` is not in [0, 1].
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(p: F) -> Self {
        Self::try_new(p).expect("Invalid Bernoulli distribution parameters")
    }

    /// Try to create a new Bernoulli distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `p` is not in [0, 1].
    pub fn try_new(p: F) -> Result<Self, DistributionError> {
        if p < F::zero() || p > F::one() {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in [0, 1], got {}",
                p.to_f64().unwrap_or(f64::NAN)
            )));
        }

        // Precompute log probabilities, handling edge cases
        let log_p = if p > F::zero() { p.ln() } else { F::neg_infinity() };

        let log_1_minus_p = if p < F::one() {
            (F::one() - p).ln()
        } else {
            F::neg_infinity()
        };

        Ok(Self {
            p,
            log_p,
            log_1_minus_p,
        })
    }

    /// Get the probability of success.
    #[inline]
    pub fn p(&self) -> F {
        self.p
    }

    /// Get the probability of failure (1 - p).
    #[inline]
    pub fn q(&self) -> F {
        F::one() - self.p
    }

    /// Create a fair coin (p = 0.5).
    pub fn fair() -> Self {
        Self::new(F::from(0.5).unwrap())
    }
}

impl<F: Float + UniformSample> Distribution for Bernoulli<F>
where
    F: Send + Sync + 'static,
{
    // Value type matches parameter type for consistency
    type Value = F;
    type Params = F;
    type LogProb = f64;

    fn sample(&self, rng: &mut fastrand::Rng) -> F {
        // Sample using native precision (f32 or f64)
        let u = F::uniform(rng);
        if u < self.p { F::one() } else { F::zero() }
    }

    fn log_prob(&self, value: F) -> f64 {
        // Bernoulli only supports 0 or 1 (with some tolerance for floating point)
        let eps = F::from(1e-10).unwrap();
        if (value - F::one()).abs() < eps {
            // Value is approximately 1
            self.log_p.to_f64().unwrap_or(f64::NEG_INFINITY)
        } else if value.abs() < eps {
            // Value is approximately 0
            self.log_1_minus_p.to_f64().unwrap_or(f64::NEG_INFINITY)
        } else {
            // Value is neither 0 nor 1
            f64::NEG_INFINITY
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        Ok(DistributionInfo {
            type_name: "Bernoulli",
            parameters: self.p,
            type_id: Some(type_ids::BERNOULLI),
        })
    }

    fn type_name(&self) -> &'static str {
        "Bernoulli"
    }
}

impl<F: Float + UniformSample> DiscreteDistribution for Bernoulli<F>
where
    F: Send + Sync + 'static,
{
    fn support(&self) -> Vec<F> {
        vec![F::zero(), F::one()]
    }

    fn support_size(&self) -> usize {
        2
    }

    fn has_tractable_support(&self) -> bool {
        true
    }
}

impl<F: Float + UniformSample> Debug for Bernoulli<F>
where
    F: Send + Sync + 'static,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Bernoulli(p={})", self.p.to_f64().unwrap_or(f64::NAN))
    }
}

// Convenience: fair coin with f64
impl Default for Bernoulli<f64> {
    fn default() -> Self {
        Self::fair()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::new_rng_seeded;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_bernoulli_f64() {
        let dist = Bernoulli::new(0.7_f64);
        assert_eq!(dist.p(), 0.7);
        assert!((dist.q() - 0.3).abs() < 1e-10); // Use epsilon for floating point

        // Verify return type is f64
        let mut rng = new_rng_seeded(42);
        let sample: f64 = dist.sample(&mut rng);
        assert!(sample == 0.0 || sample == 1.0);
    }

    #[test]
    fn test_bernoulli_f32() {
        let dist = Bernoulli::<f32>::new(0.7);
        assert_eq!(dist.p(), 0.7_f32);
        assert_eq!(dist.q(), 0.3_f32);

        // Verify return type is f32
        let mut rng = new_rng_seeded(42);
        let sample: f32 = dist.sample(&mut rng);
        assert!(sample == 0.0_f32 || sample == 1.0_f32);
    }

    #[test]
    fn test_fair_coin() {
        let dist: Bernoulli<f64> = Bernoulli::fair();
        assert_eq!(dist.p(), 0.5);
    }

    #[test]
    fn test_edge_cases() {
        // Always false
        let dist = Bernoulli::new(0.0_f64);
        let mut rng = new_rng_seeded(42);
        for _ in 0..100 {
            assert_eq!(dist.sample(&mut rng), 0.0);
        }

        // Always true
        let dist = Bernoulli::new(1.0_f64);
        for _ in 0..100 {
            assert_eq!(dist.sample(&mut rng), 1.0);
        }
    }

    #[test]
    #[should_panic(expected = "Invalid Bernoulli distribution parameters")]
    fn test_invalid_probability() {
        Bernoulli::<f64>::new(1.5);
    }

    #[test]
    fn test_sampling_frequency() {
        let dist = Bernoulli::new(0.7_f64);
        let mut rng = new_rng_seeded(42);

        let mut successes = 0;
        let n = 10000;
        for _ in 0..n {
            if dist.sample(&mut rng) == 1.0 {
                successes += 1;
            }
        }

        let observed_p = successes as f64 / n as f64;
        assert_abs_diff_eq!(observed_p, 0.7, epsilon = 0.01);
    }

    #[test]
    fn test_log_prob() {
        let dist = Bernoulli::new(0.7_f64);

        assert_abs_diff_eq!(dist.log_prob(1.0), 0.7_f64.ln(), epsilon = 1e-10);
        assert_abs_diff_eq!(dist.log_prob(0.0), 0.3_f64.ln(), epsilon = 1e-10);
    }

    #[test]
    fn test_support() {
        let dist = Bernoulli::new(0.5_f64);
        assert_eq!(dist.support(), vec![0.0, 1.0]);
        assert_eq!(dist.support_size(), 2);
        assert!(dist.has_tractable_support());
    }

    #[test]
    fn test_type_consistency_f32() {
        // Ensure f32 Bernoulli returns f32 values
        let dist = Bernoulli::<f32>::new(0.5);
        let support = dist.support();

        // Check that support values are f32
        let _: Vec<f32> = support; // This will fail to compile if not f32
    }
}
