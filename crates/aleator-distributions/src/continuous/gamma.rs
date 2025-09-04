use crate::{ContinuousDistribution, Distribution, DistributionError, DistributionInfo, type_ids};
use crate::macros::UniformSample;
use aleator_math::log_gamma;
use num_traits::{Float, FloatConst, cast::FromPrimitive};

/// Gamma distribution generic over float types.
///
/// Common for modeling positive real values like waiting times.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Gamma, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// // Shape=2, Rate=0.5 (mean=4, variance=8)
/// let gamma = Gamma::new(2.0, 0.5);
/// let mut rng = new_rng();
/// let sample = gamma.sample(&mut rng);
/// assert!(sample > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gamma<F: Float = f64> {
    shape: F,
    rate: F,
}

impl<F: Float> Gamma<F> {
    /// Create a new gamma distribution with shape and rate parameters.
    ///
    /// # Panics
    ///
    /// Panics if `shape <= 0` or `rate <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(shape: F, rate: F) -> Self {
        Self::try_new(shape, rate).expect("Invalid Gamma distribution parameters")
    }

    /// Try to create a new gamma distribution with shape and rate parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `shape <= 0` or `rate <= 0`.
    pub fn try_new(shape: F, rate: F) -> Result<Self, DistributionError> {
        if shape <= F::zero() {
            return Err(DistributionError::InvalidParameter(format!(
                "Shape must be positive, got {}",
                shape.to_f64().unwrap_or(f64::NAN)
            )));
        }
        if rate <= F::zero() {
            return Err(DistributionError::InvalidParameter(format!(
                "Rate must be positive, got {}",
                rate.to_f64().unwrap_or(f64::NAN)
            )));
        }
        Ok(Self { shape, rate })
    }

    /// Exponential distribution (Gamma(1, rate)).
    #[must_use]
    pub fn exponential(rate: F) -> Self {
        Self::new(F::one(), rate)
    }

    /// Try to create an exponential distribution (Gamma(1, rate)).
    ///
    /// # Errors
    ///
    /// Returns an error if `rate <= 0`.
    pub fn try_exponential(rate: F) -> Result<Self, DistributionError> {
        Self::try_new(F::one(), rate)
    }

    /// Get the shape parameter.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> F {
        self.shape
    }

    /// Get the rate parameter.
    #[must_use]
    #[inline]
    pub const fn rate(&self) -> F {
        self.rate
    }

    /// Get the scale parameter (1/rate).
    #[must_use]
    #[inline]
    pub fn scale(&self) -> F {
        F::one() / self.rate
    }
}

#[derive(Clone, Copy)]
pub struct GammaParams<F> {
    pub shape: F,
    pub rate: F,
}

impl<F: Float> GammaParams<F> {
    pub fn try_new(shape: F, rate: F) -> Result<Self, DistributionError> {
        if shape <= F::zero() {
            return Err(DistributionError::InvalidParameter(format!(
                "Shape must be positive, got {}",
                shape.to_f64().unwrap_or(f64::NAN)
            )));
        }
        if rate <= F::zero() {
            return Err(DistributionError::InvalidParameter(format!(
                "Rate must be positive, got {}",
                rate.to_f64().unwrap_or(f64::NAN)
            )));
        }
        Ok(Self { shape, rate })
    }
}

impl<F: Float + FloatConst + FromPrimitive + UniformSample> Distribution for Gamma<F>
where
    F: Send + Sync + 'static,
{
    type Value = F;
    type Params = GammaParams<F>;
    type LogProb = F;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> F {
        // For exponential (shape = 1), use simple inverse transform
        if self.shape == F::one() {
            return -F::uniform(rng).ln() / self.rate;
        }
        
        // For now, fall back to f64 conversion for general gamma
        // TODO: Implement native Marsaglia-Tsang for F
        let shape_f64 = self.shape.to_f64().expect("Shape should convert to f64");
        let scale_f64 = self.scale().to_f64().expect("Scale should convert to f64");
        let sample_f64 = crate::sampling::gamma_with_rng(shape_f64, scale_f64, rng);
        F::from_f64(sample_f64).expect("Sample should convert to Float type")
    }

    #[inline]
    fn log_prob(&self, value: F) -> F {
        if value <= F::zero() {
            return F::neg_infinity();
        }

        // Convert to f64 for log_gamma calculation
        let value_f64 = value.to_f64().expect("Value should convert to f64");
        let shape_f64 = self.shape.to_f64().expect("Shape should convert to f64");
        let rate_f64 = self.rate.to_f64().expect("Rate should convert to f64");

        let result = rate_f64.mul_add(
            -value_f64,
            shape_f64.mul_add(rate_f64.ln(), (shape_f64 - 1.0) * value_f64.ln()),
        ) - log_gamma(shape_f64);
        
        F::from_f64(result).unwrap_or(F::neg_infinity())
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = GammaParams::try_new(self.shape, self.rate)?;
        Ok(DistributionInfo {
            type_name: "Gamma",
            parameters,
            type_id: Some(type_ids::GAMMA),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Gamma"
    }
}

impl<F: Float + FloatConst + FromPrimitive + UniformSample> ContinuousDistribution for Gamma<F>
where
    F: Send + Sync + 'static,
{
    #[inline]
    fn log_prob_grad(&self, value: f64) -> f64 {
        if value <= 0.0 {
            return 0.0; // Gradient is 0 at boundary
        }

        let shape_f64 = self.shape.to_f64().expect("Shape should convert to f64");
        let rate_f64 = self.rate.to_f64().expect("Rate should convert to f64");

        // d/dx log p(x) where p(x) = Gamma(x | shape, rate)
        // log p(x) = shape * log(rate) - log_gamma(shape) + (shape - 1) * log(x) - rate * x
        // d/dx log p(x) = (shape - 1) / x - rate
        (shape_f64 - 1.0) / value - rate_f64
    }
}
