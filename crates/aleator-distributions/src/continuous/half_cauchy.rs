use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};

/// Half-Cauchy distribution.
///
/// The Half-Cauchy distribution is the positive half of the Cauchy distribution,
/// commonly used as a prior for scale parameters in Bayesian analysis.
/// It has heavier tails than the half-normal, making it more robust to outliers.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{HalfCauchy, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// let half_cauchy = HalfCauchy::new(1.0);
///
/// let mut rng = new_rng();
/// let sample = half_cauchy.sample(&mut rng);
/// println!("Half-Cauchy sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfCauchy {
    /// Scale parameter (must be positive)
    scale: f64,
    /// Precomputed log(2/π) for efficiency
    log_norm: f64,
}

impl HalfCauchy {
    /// Precomputed constant: log(2/π)
    const LOG_2_OVER_PI: f64 = -0.451_582_705_289_454_8;

    /// Create a new Half-Cauchy distribution with given scale.
    ///
    /// # Panics
    ///
    /// Panics if `scale <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(scale: f64) -> Self {
        Self::try_new(scale).expect("Invalid HalfCauchy distribution parameters")
    }

    /// Try to create a new Half-Cauchy distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `scale <= 0`.
    pub fn try_new(scale: f64) -> Result<Self, DistributionError> {
        if scale <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {scale}"
            )));
        }

        Ok(Self {
            scale,
            log_norm: Self::LOG_2_OVER_PI + scale.ln(),
        })
    }

    /// Get the scale parameter.
    #[must_use]
    #[inline]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Get the median of the distribution.
    ///
    /// For Half-Cauchy, the median is the scale parameter.
    #[must_use]
    #[inline]
    pub const fn median(&self) -> f64 {
        self.scale
    }

    /// Get the mode of the distribution.
    ///
    /// The mode is always 0 for the Half-Cauchy distribution.
    #[must_use]
    #[inline]
    pub const fn mode(&self) -> f64 {
        0.0
    }

    /// The mean does not exist for the Half-Cauchy distribution.
    #[must_use]
    #[inline]
    pub const fn mean(&self) -> Option<f64> {
        None
    }

    /// The variance does not exist for the Half-Cauchy distribution.
    #[must_use]
    #[inline]
    pub const fn variance(&self) -> Option<f64> {
        None
    }
}

#[derive(Clone, Copy)]
pub struct HalfCauchyParams {
    pub scale: f64,
}

impl DistributionParams for HalfCauchyParams {
    fn to_array(&self) -> [f64; 4] {
        [self.scale, 0.0, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self { scale: arr[0] }
    }
}

impl HalfCauchyParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `scale <= 0`.
    pub fn try_new(scale: f64) -> Result<Self, DistributionError> {
        if scale <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {scale}"
            )));
        }
        Ok(Self { scale })
    }
}

impl Distribution for HalfCauchy {
    type Value = f64;
    type Params = HalfCauchyParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Inverse transform method: F^(-1)(u) = scale * tan(π*u/2)
        let u = rng.f64();
        self.scale * (std::f64::consts::FRAC_PI_2 * u).tan()
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value < 0.0 {
            return f64::NEG_INFINITY;
        }
        // log PDF: log(2/π) + log(scale) - log(scale² + x²)
        self.log_norm - self.scale.mul_add(self.scale, value * value).ln()
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = HalfCauchyParams::try_new(self.scale)?;
        Ok(DistributionInfo {
            type_name: "HalfCauchy",
            parameters,
            type_id: Some(type_ids::HALF_CAUCHY),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "HalfCauchy"
    }
}
