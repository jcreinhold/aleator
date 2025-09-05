use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};

/// Laplace (double exponential) distribution.
///
/// The Laplace distribution has heavier tails than the normal distribution
/// and is useful for modeling data with outliers or when you expect sharp peaks.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Laplace, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// let laplace = Laplace::new(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = laplace.sample(&mut rng);
/// println!("Laplace sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Laplace {
    /// Location parameter (median)
    location: f64,
    /// Scale parameter (must be positive)
    scale: f64,
    /// Precomputed log(2 * scale) for efficiency
    log_2scale: f64,
}

impl Laplace {
    /// Create a new Laplace distribution.
    ///
    /// # Panics
    ///
    /// Panics if `scale <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(location: f64, scale: f64) -> Self {
        Self::try_new(location, scale).expect("Invalid Laplace distribution parameters")
    }

    /// Try to create a new Laplace distribution.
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
        Ok(Self {
            location,
            scale,
            log_2scale: (2.0 * scale).ln(),
        })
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
pub struct LaplaceParams {
    pub location: f64,
    pub scale: f64,
}

impl DistributionParams for LaplaceParams {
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

impl LaplaceParams {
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

impl Distribution for Laplace {
    type Value = f64;
    type Params = LaplaceParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Use inverse CDF method
        let u = rng.f64() - 0.5;
        (self.scale * u.signum()).mul_add(-2.0f64.mul_add(-u.abs(), 1.0).ln(), self.location)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        // log PDF: -log(2 * scale) - |x - location| / scale
        -self.log_2scale - (value - self.location).abs() / self.scale
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = LaplaceParams::try_new(self.location, self.scale)?;
        Ok(DistributionInfo {
            type_name: "Laplace",
            parameters,
            type_id: Some(type_ids::LAPLACE),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Laplace"
    }
}
