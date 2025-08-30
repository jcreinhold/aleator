use crate::{Distribution, DistributionError, DistributionInfo};

/// Weibull distribution.
///
/// The Weibull distribution is commonly used in reliability engineering and
/// survival analysis. It can model both increasing and decreasing failure rates.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Weibull, Distribution};
/// use aleator_core::sampling::new_rng;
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

impl Distribution for Weibull {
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
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Weibull", [self.shape, self.scale, 0.0, 0.0], 2, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Weibull"
    }
}
