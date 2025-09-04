use crate::{Distribution, DistributionError, DistributionInfo};
use crate::macros::UniformSample;
use num_traits::{Float, FloatConst};

/// Cauchy distribution generic over float types.
///
/// The Cauchy distribution has extremely heavy tails and undefined mean and variance.
/// It's the distribution of the ratio of two independent standard normal variables.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Cauchy, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// let cauchy = Cauchy::new(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = cauchy.sample(&mut rng);
/// println!("Cauchy sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cauchy<F: Float = f64> {
    /// Location parameter (median)
    location: F,
    /// Scale parameter (must be positive)
    scale: F,
}

impl<F: Float> Cauchy<F> {
    /// Create a new Cauchy distribution.
    ///
    /// # Panics
    ///
    /// Panics if `scale <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(location: F, scale: F) -> Self {
        Self::try_new(location, scale).expect("Invalid Cauchy distribution parameters")
    }

    /// Try to create a new Cauchy distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `scale <= 0`.
    pub fn try_new(location: F, scale: F) -> Result<Self, DistributionError> {
        if scale <= F::zero() {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {}",
                scale.to_f64().unwrap_or(f64::NAN)
            )));
        }
        Ok(Self { location, scale })
    }

    /// Get the location parameter.
    #[must_use]
    #[inline]
    pub const fn location(&self) -> F {
        self.location
    }

    /// Get the scale parameter.
    #[must_use]
    #[inline]
    pub const fn scale(&self) -> F {
        self.scale
    }
}

#[derive(Clone, Copy)]
pub struct CauchyParams<F> {
    pub location: F,
    pub scale: F,
}

impl<F: Float> CauchyParams<F> {
    pub fn try_new(location: F, scale: F) -> Result<Self, DistributionError> {
        if scale <= F::zero() {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {}",
                scale.to_f64().unwrap_or(f64::NAN)
            )));
        }
        Ok(Self { location, scale })
    }
}

impl<F: Float + FloatConst + UniformSample> Distribution for Cauchy<F>
where
    F: Send + Sync + 'static,
{
    type Value = F;
    type Params = CauchyParams<F>;
    type LogProb = F;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> F {
        // Use inverse CDF method
        let u = F::uniform(rng);
        let half = F::from(0.5).unwrap();
        self.scale.mul_add((F::PI() * (u - half)).tan(), self.location)
    }

    #[inline]
    fn log_prob(&self, value: F) -> F {
        let z = (value - self.location) / self.scale;
        let one = F::one();
        -(F::PI().ln() + self.scale.ln() + (one + z * z).ln())
    }

    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = CauchyParams::try_new(self.location, self.scale)?;
        Ok(DistributionInfo {
            type_name: "Cauchy",
            parameters,
            type_id: Some(crate::type_ids::CAUCHY),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Cauchy"
    }
}

// Default to f64 for backward compatibility
impl Default for Cauchy<f64> {
    /// Standard Cauchy distribution (location=0, scale=1)
    fn default() -> Self {
        Self::new(0.0, 1.0)
    }
}

/// Standard Cauchy distribution for any float type
impl<F: Float> Cauchy<F> {
    /// Create a standard Cauchy distribution (location=0, scale=1)
    pub fn standard() -> Self {
        Self::new(F::zero(), F::one())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::new_rng_seeded;

    #[test]
    fn test_cauchy_creation() {
        let cauchy = Cauchy::new(0.0, 1.0);
        assert_eq!(cauchy.location(), 0.0);
        assert_eq!(cauchy.scale(), 1.0);
    }

    #[test]
    #[should_panic(expected = "Scale must be positive")]
    fn test_cauchy_invalid_scale() {
        let _ = Cauchy::new(0.0, -1.0);
    }

    #[test]
    fn test_cauchy_sampling() {
        let cauchy = Cauchy::new(0.0, 1.0);
        let mut rng = new_rng_seeded(42);
        
        // Generate samples
        let samples: Vec<f64> = (0..1000).map(|_| cauchy.sample(&mut rng)).collect();
        
        // Cauchy has heavy tails, so we can't check mean/variance
        // Just verify samples are finite
        assert!(samples.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_cauchy_log_prob() {
        let cauchy = Cauchy::new(0.0, 1.0);
        
        // Log prob at location should be maximum
        let log_p_at_location = cauchy.log_prob(0.0);
        let log_p_away = cauchy.log_prob(1.0);
        assert!(log_p_at_location > log_p_away);
    }

    #[test]
    fn test_cauchy_f32() {
        let cauchy: Cauchy<f32> = Cauchy::new(0.0_f32, 1.0_f32);
        let mut rng = new_rng_seeded(42);
        
        let sample: f32 = cauchy.sample(&mut rng);
        assert!(sample.is_finite());
        
        let log_p: f32 = cauchy.log_prob(0.0_f32);
        assert!(log_p.is_finite());
    }
}