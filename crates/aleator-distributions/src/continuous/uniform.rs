use crate::{ContinuousDistribution, Distribution, DistributionError, DistributionInfo, type_ids};
use crate::macros::UniformSample;
use core::fmt::{self, Debug};
use num_traits::{Float, cast::FromPrimitive};

/// Uniform distribution over [min, max) generic over float types.
///
/// Design rationale: The uniform distribution is fundamental for random sampling.
/// Making it generic enables consistent float types throughout probabilistic programs,
/// avoiding unnecessary conversions between f32/f64.
///
/// Every value in the range has equal probability density 1/(max - min).
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Uniform, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// // Type inference from parameters
/// let uniform = Uniform::new(0.0_f64, 1.0_f64);
///
/// // Explicit f32 for memory efficiency
/// let uniform_f32 = Uniform::<f32>::new(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = uniform.sample(&mut rng);
/// assert!((0.0..1.0).contains(&sample));
/// ```
#[derive(Clone, Copy, PartialEq)]
pub struct Uniform<F: Float = f64> {
    min: F,
    max: F,
    /// Precomputed width for efficiency
    width: F,
    /// Precomputed -ln(width) for log_prob
    neg_log_width: F,
}

impl<F: Float> Uniform<F> {
    /// Create a new uniform distribution.
    ///
    /// Design choice: Panic on invalid parameters as they indicate programming
    /// errors. Use try_new when parameters come from external sources.
    ///
    /// # Panics
    ///
    /// Panics if `min >= max`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(min: F, max: F) -> Self {
        Self::try_new(min, max).expect("Invalid Uniform distribution parameters")
    }

    /// Try to create a new uniform distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `min >= max`.
    pub fn try_new(min: F, max: F) -> Result<Self, DistributionError> {
        if min >= max {
            return Err(DistributionError::InvalidParameter(format!(
                "min must be less than max, got [{}, {})",
                min.to_f64().unwrap_or(f64::NAN),
                max.to_f64().unwrap_or(f64::NAN)
            )));
        }

        let width = max - min;
        let neg_log_width = -width.ln();

        Ok(Self {
            min,
            max,
            width,
            neg_log_width,
        })
    }

    /// Get the minimum value (inclusive).
    #[inline]
    pub fn min(&self) -> F {
        self.min
    }

    /// Get the maximum value (exclusive).
    #[inline]
    pub fn max(&self) -> F {
        self.max
    }

    /// Get the width of the distribution (max - min).
    #[inline]
    pub fn width(&self) -> F {
        self.width
    }

    /// Create a standard uniform distribution over [0, 1).
    ///
    /// Design rationale: This is the most common uniform distribution,
    /// used as a building block for other sampling methods.
    pub fn standard() -> Self {
        Self::new(F::zero(), F::one())
    }
}

impl<F: Float + UniformSample> Distribution for Uniform<F>
where
    F: Send + Sync + 'static,
{
    type Value = F;
    type Params = (F, F);
    type LogProb = F;

    fn sample(&self, rng: &mut fastrand::Rng) -> F {
        // Now uses native f32() or f64() based on type
        let u = F::uniform(rng);
        self.min + u * self.width
    }

    fn log_prob(&self, value: F) -> F {
        // Returns F to avoid conversions
        if value >= self.min && value < self.max {
            self.neg_log_width
        } else {
            F::neg_infinity()
        }
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        Ok(DistributionInfo {
            type_name: "Uniform",
            parameters: (self.min, self.max),
            type_id: Some(type_ids::UNIFORM),
        })
    }

    fn type_name(&self) -> &'static str {
        "Uniform"
    }
}

impl<F: Float + FromPrimitive + UniformSample> ContinuousDistribution for Uniform<F>
where
    F: Send + Sync + 'static,
{
    fn log_prob_grad(&self, _value: f64) -> f64 {
        // Gradient is 0 everywhere (constant within support, undefined at boundaries)
        // Design rationale: Return 0 rather than NaN at boundaries to avoid
        // breaking gradient-based algorithms.
        0.0
    }

    fn in_support(&self, value: F) -> bool {
        value >= self.min && value < self.max
    }
}

impl<F: Float + UniformSample> Debug for Uniform<F>
where
    F: Send + Sync + 'static,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Uniform[{}, {})",
            self.min.to_f64().unwrap_or(f64::NAN),
            self.max.to_f64().unwrap_or(f64::NAN)
        )
    }
}

// Default to standard uniform over [0, 1)
impl Default for Uniform<f64> {
    fn default() -> Self {
        Self::standard()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::new_rng_seeded;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_uniform_f64() {
        let dist = Uniform::new(2.0, 5.0);
        assert_eq!(dist.min(), 2.0);
        assert_eq!(dist.max(), 5.0);
        assert_eq!(dist.width(), 3.0);
    }

    #[test]
    fn test_uniform_f32() {
        let dist = Uniform::<f32>::new(2.0, 5.0);
        assert_eq!(dist.min(), 2.0_f32);
        assert_eq!(dist.max(), 5.0_f32);
        assert_eq!(dist.width(), 3.0_f32);
    }

    #[test]
    fn test_standard_uniform() {
        let dist: Uniform<f64> = Uniform::standard();
        assert_eq!(dist.min(), 0.0);
        assert_eq!(dist.max(), 1.0);
    }

    #[test]
    fn test_type_inference() {
        // Should infer f64
        let dist = Uniform::new(0.0_f64, 1.0_f64);
        assert_eq!(dist.min(), 0.0_f64);

        // Should infer f32
        let dist32 = Uniform::new(0.0_f32, 1.0_f32);
        assert_eq!(dist32.min(), 0.0_f32);
    }

    #[test]
    #[should_panic(expected = "Invalid Uniform distribution parameters")]
    fn test_invalid_range() {
        Uniform::<f64>::new(5.0, 2.0); // max < min
    }

    #[test]
    fn test_sampling_range() {
        let dist = Uniform::new(10.0, 20.0);
        let mut rng = new_rng_seeded(42);

        // All samples should be in [10, 20)
        for _ in 0..1000 {
            let sample = dist.sample(&mut rng);
            assert!(sample >= 10.0);
            assert!(sample < 20.0);
        }
    }

    #[test]
    fn test_log_prob() {
        let dist = Uniform::new(0.0, 2.0);

        // Log prob should be -ln(2) for values in range
        let expected = -(2.0_f64).ln();
        assert_abs_diff_eq!(dist.log_prob(0.5), expected, epsilon = 1e-10);
        assert_abs_diff_eq!(dist.log_prob(1.9), expected, epsilon = 1e-10);

        // Should be -∞ outside range
        assert_eq!(dist.log_prob(-0.1), f64::NEG_INFINITY);
        assert_eq!(dist.log_prob(2.0), f64::NEG_INFINITY);
    }

    #[test]
    fn test_in_support() {
        let dist = Uniform::new(0.0, 1.0);
        assert!(dist.in_support(0.0));
        assert!(dist.in_support(0.5));
        assert!(dist.in_support(0.999));
        assert!(!dist.in_support(1.0)); // exclusive upper bound
        assert!(!dist.in_support(-0.001));
    }
}
