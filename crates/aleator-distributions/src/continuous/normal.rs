use crate::{ContinuousDistribution, Distribution, DistributionError, DistributionInfo, type_ids};
use crate::macros::UniformSample;
use core::fmt::{self, Debug};
use num_traits::{Float, FloatConst, cast::FromPrimitive};

/// Normal (Gaussian) distribution generic over float types.
///
/// Design rationale: Making Normal generic over Float enables compatibility
/// with Context implementations that use different float precisions (f32, f64).
/// This follows Rust idioms like Vec<T> - the generic parameter is integral
/// to the type, not an afterthought.
///
/// Mathematical properties remain identical across float types, though
/// numerical precision varies. Use f64 for scientific computing, f32 for
/// memory-constrained environments.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Normal, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// // Type inference works naturally
/// let normal: Normal<f64> = Normal::new(100.0, 20.0);
///
/// // Or specify explicitly for f32
/// let normal_f32 = Normal::<f32>::new(100.0, 20.0);
///
/// let mut rng = new_rng();
/// let sample = normal.sample(&mut rng);
/// println!("Sampled: {}", sample);
/// ```
#[derive(Clone, Copy, PartialEq)]
pub struct Normal<F: Float = f64> {
    mean: F,
    std: F,
    /// Precomputed ln(std) for efficiency in log_prob
    log_std: F,
    /// Precomputed ln(2π) for efficiency
    log_2pi: F,
}

impl<F: Float + FloatConst> Normal<F> {
    /// Create a new normal distribution.
    ///
    /// Design choice: We panic on invalid parameters rather than returning Result
    /// because invalid parameters are programming errors, not runtime conditions.
    /// This keeps the API simple for the common case.
    ///
    /// # Panics
    ///
    /// Panics if `std <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(mean: F, std: F) -> Self {
        Self::try_new(mean, std).expect("Invalid Normal distribution parameters")
    }

    /// Try to create a new normal distribution.
    ///
    /// Use this when parameters come from external sources and might be invalid.
    ///
    /// # Errors
    ///
    /// Returns an error if `std <= 0`.
    pub fn try_new(mean: F, std: F) -> Result<Self, DistributionError> {
        if std <= F::zero() {
            return Err(DistributionError::InvalidParameter(
                "Standard deviation must be positive".to_string()
            ));
        }

        // Precompute constants for efficiency
        let log_std = std.ln();
        let log_2pi = (F::from(2.0).unwrap() * F::PI()).ln();

        Ok(Self {
            mean,
            std,
            log_std,
            log_2pi,
        })
    }

    /// Get the mean of the distribution.
    #[inline]
    pub fn mean(&self) -> F {
        self.mean
    }

    /// Get the standard deviation of the distribution.
    #[inline]
    pub fn std(&self) -> F {
        self.std
    }

    /// Get the variance of the distribution.
    #[inline]
    pub fn variance(&self) -> F {
        self.std * self.std
    }

    /// Standardize a value: (x - μ) / σ
    #[inline]
    pub fn standardize(&self, value: F) -> F {
        (value - self.mean) / self.std
    }
}

impl<F: Float + FloatConst + UniformSample> Distribution for Normal<F>
where
    F: Send + Sync + 'static,
{
    type Value = F;
    type Params = (F, F);
    type LogProb = F;

    fn sample(&self, rng: &mut fastrand::Rng) -> F {
        // Box-Muller transform for normal sampling
        // Design rationale: Box-Muller is simple, robust, and performs well
        // for single samples. More sophisticated methods like Ziggurat could
        // be added but complect the implementation unnecessarily.

        let u1 = F::uniform(rng);
        let u2 = F::uniform(rng);

        let two = F::from(2.0).unwrap();
        let z = (-two * u1.ln()).sqrt() * (two * F::PI() * u2).cos();

        self.mean + z * self.std
    }

    fn log_prob(&self, value: F) -> F {
        // Now returns F to avoid conversions
        let diff = value - self.mean;
        let neg_half = F::from(-0.5).unwrap();
        let two = F::from(2.0).unwrap();

        neg_half * (diff * diff) / (self.std * self.std) - self.log_std - self.log_2pi / two
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        Ok(DistributionInfo {
            type_name: "Normal",
            parameters: (self.mean, self.std),
            type_id: Some(type_ids::NORMAL),
        })
    }

    fn type_name(&self) -> &'static str {
        "Normal"
    }
}

impl<F: Float + FloatConst + FromPrimitive + UniformSample> ContinuousDistribution for Normal<F>
where
    F: Send + Sync + 'static,
{
    fn log_prob_grad(&self, value: f64) -> f64 {
        // Gradient of log normal PDF with respect to x
        // ∂log p(x|μ,σ) / ∂x = -(x - μ) / σ²
        let value_f = F::from(value).unwrap();
        let grad = -(value_f - self.mean) / (self.std * self.std);
        grad.to_f64().unwrap_or(0.0)
    }

    fn log_prob_and_grad(&self, value: f64) -> (f64, f64) {
        // Compute both efficiently together
        let value_f = F::from(value).unwrap();
        let diff = value_f - self.mean;
        let variance = self.std * self.std;

        // Log probability
        let neg_half = F::from(-0.5).unwrap();
        let two = F::from(2.0).unwrap();
        let log_p = neg_half * (diff * diff) / variance - self.log_std - self.log_2pi / two;

        // Gradient
        let grad = -diff / variance;

        (
            log_p.to_f64().unwrap_or(f64::NEG_INFINITY),
            grad.to_f64().unwrap_or(0.0),
        )
    }
}

impl<F: Float + FloatConst + UniformSample> Debug for Normal<F>
where
    F: Send + Sync + 'static,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Normal(μ={}, σ={})",
            self.mean.to_f64().unwrap_or(f64::NAN),
            self.std.to_f64().unwrap_or(f64::NAN)
        )
    }
}

// Default to f64 for backward compatibility
impl Default for Normal<f64> {
    /// Standard normal distribution N(0, 1)
    fn default() -> Self {
        Self::new(0.0, 1.0)
    }
}

/// Standard normal distribution N(0, 1) for any float type
impl<F: Float + FloatConst> Normal<F> {
    /// Create a standard normal distribution N(0, 1)
    pub fn standard() -> Self {
        Self::new(F::zero(), F::one())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::new_rng_seeded;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_normal_f64() {
        let dist: Normal<f64> = Normal::new(5.0, 2.0);
        assert_eq!(dist.mean(), 5.0);
        assert_eq!(dist.std(), 2.0);
        assert_eq!(dist.variance(), 4.0);
    }

    #[test]
    fn test_normal_f32() {
        let dist: Normal<f32> = Normal::new(5.0, 2.0);
        assert_eq!(dist.mean(), 5.0_f32);
        assert_eq!(dist.std(), 2.0_f32);
    }

    #[test]
    fn test_type_inference() {
        // Type inference should work naturally
        let dist = Normal::new(0.0_f64, 1.0_f64);
        assert_eq!(dist.mean(), 0.0);

        let dist32 = Normal::new(0.0_f32, 1.0_f32);
        assert_eq!(dist32.mean(), 0.0_f32);
    }

    #[test]
    fn test_standard_normal() {
        let dist: Normal<f64> = Normal::standard();
        assert_eq!(dist.mean(), 0.0);
        assert_eq!(dist.std(), 1.0);
    }

    #[test]
    #[should_panic(expected = "Invalid Normal distribution parameters")]
    fn test_invalid_std() {
        Normal::<f64>::new(0.0, 0.0); // Should panic
    }

    #[test]
    fn test_sampling() {
        let dist = Normal::new(0.0, 1.0);
        let mut rng = new_rng_seeded(42);

        // Generate many samples
        let samples: Vec<f64> = (0..10000).map(|_| dist.sample(&mut rng)).collect();

        // Check mean is approximately 0
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        assert_abs_diff_eq!(mean, 0.0, epsilon = 0.05);

        // Check standard deviation is approximately 1
        let variance = samples.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / samples.len() as f64;
        let std = variance.sqrt();
        assert_abs_diff_eq!(std, 1.0, epsilon = 0.05);
    }

    #[test]
    fn test_log_prob() {
        let dist = Normal::new(0.0, 1.0);

        // At mean, log prob should be -0.5 * ln(2π)
        let expected = -0.5 * (2.0 * std::f64::consts::PI).ln();
        assert_abs_diff_eq!(dist.log_prob(0.0), expected, epsilon = 1e-10);
    }

    #[test]
    fn test_gradient() {
        let dist = Normal::new(0.0, 1.0);

        // At mean, gradient should be 0
        assert_abs_diff_eq!(dist.log_prob_grad(0.0), 0.0, epsilon = 1e-10);

        // At x=1, gradient should be -1
        assert_abs_diff_eq!(dist.log_prob_grad(1.0), -1.0, epsilon = 1e-10);
    }
}
