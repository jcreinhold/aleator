use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};

/// Weibull distribution.
///
/// The Weibull distribution is commonly used in reliability engineering and
/// survival analysis. It can model both increasing and decreasing failure rates.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Weibull, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// let weibull = Weibull::new(2.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = weibull.sample(&mut rng);
/// println!("Weibull sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weibull {
    /// Shape parameter (k), must be positive
    shape: f64,
    /// Scale parameter (lambda), must be positive
    scale: f64,
}

impl Weibull {
    /// Create a new Weibull distribution.
    ///
    /// # Panics
    ///
    /// Panics if `shape <= 0` or `scale <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(shape: f64, scale: f64) -> Self {
        Self::try_new(shape, scale).expect("Invalid Weibull distribution parameters")
    }

    /// Try to create a new Weibull distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `shape <= 0` or `scale <= 0`.
    pub fn try_new(shape: f64, scale: f64) -> Result<Self, DistributionError> {
        if shape <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Shape must be positive, got {shape}"
            )));
        }
        if scale <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {scale}"
            )));
        }
        Ok(Self { shape, scale })
    }

    /// Get the shape parameter.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Get the scale parameter.
    #[must_use]
    #[inline]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

#[derive(Clone, Copy)]
pub struct WeibullParams {
    pub shape: f64,
    pub scale: f64,
}

impl DistributionParams for WeibullParams {
    fn to_array(&self) -> [f64; 4] {
        [self.shape, self.scale, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            shape: arr[0],
            scale: arr[1],
        }
    }
}

impl WeibullParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `shape <= 0` or `scale <= 0`.
    pub fn try_new(shape: f64, scale: f64) -> Result<Self, DistributionError> {
        if shape <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Shape must be positive, got {shape}"
            )));
        }
        if scale <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {scale}"
            )));
        }
        Ok(Self { shape, scale })
    }
}

impl Distribution for Weibull {
    type Value = f64;
    type Params = WeibullParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Use inverse transform sampling
        let u = rng.f64();
        self.scale * (-u.ln()).powf(1.0 / self.shape)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value < 0.0 {
            return f64::NEG_INFINITY;
        }
        // log PDF: log(k/λ) + (k-1)*log(x/λ) - (x/λ)^k
        let x_over_lambda = value / self.scale;
        (self.shape - 1.0).mul_add(x_over_lambda.ln(), (self.shape / self.scale).ln()) - x_over_lambda.powf(self.shape)
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = WeibullParams::try_new(self.shape, self.scale)?;
        Ok(DistributionInfo {
            type_name: "Weibull",
            parameters,
            type_id: Some(type_ids::WEIBULL),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Weibull"
    }
}
