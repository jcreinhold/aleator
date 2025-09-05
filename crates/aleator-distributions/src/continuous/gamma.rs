use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};
use aleator_math::log_gamma;

/// Gamma distribution.
///
/// Common for modeling positive real values like waiting times.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Gamma, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// // Shape=2, Rate=0.5 (mean=4, variance=8)
/// let gamma = Gamma::new(2.0, 0.5);
/// let mut rng = new_rng();
/// let sample = gamma.sample(&mut rng);
/// assert!(sample > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gamma {
    shape: f64,
    rate: f64,
}

impl Gamma {
    /// Create a new gamma distribution with shape and rate parameters.
    ///
    /// # Panics
    ///
    /// Panics if `shape <= 0` or `rate <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(shape: f64, rate: f64) -> Self {
        Self::try_new(shape, rate).expect("Invalid Gamma distribution parameters")
    }

    /// Try to create a new gamma distribution with shape and rate parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `shape <= 0` or `rate <= 0`.
    pub fn try_new(shape: f64, rate: f64) -> Result<Self, DistributionError> {
        if shape <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Shape must be positive, got {shape}"
            )));
        }
        if rate <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Rate must be positive, got {rate}"
            )));
        }
        Ok(Self { shape, rate })
    }

    /// Exponential distribution (Gamma(1, rate)).
    #[must_use]
    pub fn exponential(rate: f64) -> Self {
        Self::new(1.0, rate)
    }

    /// Try to create an exponential distribution (Gamma(1, rate)).
    ///
    /// # Errors
    ///
    /// Returns an error if `rate <= 0`.
    pub fn try_exponential(rate: f64) -> Result<Self, DistributionError> {
        Self::try_new(1.0, rate)
    }

    /// Get the shape parameter.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Get the rate parameter.
    #[must_use]
    #[inline]
    pub const fn rate(&self) -> f64 {
        self.rate
    }

    /// Get the scale parameter (1/rate).
    #[must_use]
    #[inline]
    pub fn scale(&self) -> f64 {
        1.0 / self.rate
    }
}

#[derive(Clone, Copy)]
pub struct GammaParams {
    pub shape: f64,
    pub rate: f64,
}

impl DistributionParams for GammaParams {
    fn to_array(&self) -> [f64; 4] {
        [self.shape, self.rate, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            shape: arr[0],
            rate: arr[1],
        }
    }
}

impl GammaParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `shape <= 0` or `rate <= 0`.
    pub fn try_new(shape: f64, rate: f64) -> Result<Self, DistributionError> {
        if shape <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Shape must be positive, got {shape}"
            )));
        }
        if rate <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Rate must be positive, got {rate}"
            )));
        }
        Ok(Self { shape, rate })
    }
}

impl Distribution for Gamma {
    type Value = f64;
    type Params = GammaParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        crate::sampling::gamma_with_rng(self.shape, self.scale(), rng)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value <= 0.0 {
            return f64::NEG_INFINITY;
        }

        self.rate.mul_add(
            -value,
            self.shape.mul_add(self.rate.ln(), (self.shape - 1.0) * value.ln()),
        ) - log_gamma(self.shape)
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
