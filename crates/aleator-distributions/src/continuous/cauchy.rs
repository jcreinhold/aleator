use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams};
use core::f64::consts::PI;

/// Cauchy distribution.
///
/// The Cauchy distribution has extremely heavy tails and undefined mean and variance.
/// It's the distribution of the ratio of two independent standard normal variables.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Cauchy, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// let cauchy = Cauchy::new(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = cauchy.sample(&mut rng);
/// println!("Cauchy sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cauchy {
    /// Location parameter (median)
    location: f64,
    /// Scale parameter (must be positive)
    scale: f64,
}

impl Cauchy {
    /// Create a new Cauchy distribution.
    ///
    /// # Panics
    ///
    /// Panics if `scale <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(location: f64, scale: f64) -> Self {
        Self::try_new(location, scale).expect("Invalid Cauchy distribution parameters")
    }

    /// Try to create a new Cauchy distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `scale <= 0`.
    pub fn try_new(location: f64, scale: f64) -> Result<Self, DistributionError> {
        if scale <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {scale}"
            )));
        }
        Ok(Self { location, scale })
    }

    /// Get the location parameter.
    #[must_use]
    #[inline]
    pub const fn location(&self) -> f64 {
        self.location
    }

    /// Get the scale parameter.
    #[must_use]
    #[inline]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

#[derive(Clone, Copy)]
pub struct CauchyParams {
    pub location: f64,
    pub scale: f64,
}

impl DistributionParams for CauchyParams {
    fn to_array(&self) -> [f64; 4] {
        [self.location, self.scale, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            location: arr[0],
            scale: arr[1],
        }
    }
}

impl CauchyParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `scale <= 0`.
    pub fn try_new(location: f64, scale: f64) -> Result<Self, DistributionError> {
        if scale <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {scale}"
            )));
        }
        Ok(Self { location, scale })
    }
}

impl Distribution for Cauchy {
    type Value = f64;
    type Params = CauchyParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Use inverse CDF method
        let u = rng.f64();
        self.scale.mul_add((PI * (u - 0.5)).tan(), self.location)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        // log PDF: -log(π * scale) - log(1 + ((x - location) / scale)^2)
        -(PI * self.scale).ln()
            - ((value - self.location) / self.scale)
                .mul_add((value - self.location) / self.scale, 1.0)
                .ln()
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<CauchyParams>, DistributionError> {
        let parameters = CauchyParams::try_new(self.location, self.scale)?;
        Ok(DistributionInfo {
            type_name: "Cauchy",
            parameters,
            type_id: None,
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Cauchy"
    }
}
