use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};
use aleator_math::log_gamma;

/// Inverse Gamma distribution.
///
/// Conjugate prior for the variance of a normal distribution with known mean.
/// Uses shape-rate parameterization: IG(α, β).
///
/// # Mathematical Properties
///
/// - PDF: f(x; α, β) = (β^α / Γ(α)) × x^(-α-1) × exp(-β/x)
/// - Mean: β/(α-1) for α > 1
/// - Mode: β/(α+1)
/// - Variance: β²/((α-1)²(α-2)) for α > 2
///
/// # Relationship to Gamma
///
/// If X ~ Gamma(α, β), then 1/X ~ InverseGamma(α, β)
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{InverseGamma, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// // Common prior for variance: IG(2, 1)
/// let ig = InverseGamma::new(2.0, 1.0);
/// let mut rng = new_rng();
/// let variance_sample = ig.sample(&mut rng);
/// assert!(variance_sample > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InverseGamma {
    shape: f64, // α (alpha)
    rate: f64,  // β (beta)
}

impl InverseGamma {
    /// Create a new inverse gamma distribution with shape and rate parameters.
    ///
    /// This parameterization makes it the conjugate prior for the variance
    /// of a normal distribution with known mean.
    ///
    /// # Panics
    ///
    /// Panics if `shape <= 0` or `rate <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(shape: f64, rate: f64) -> Self {
        Self::try_new(shape, rate).expect("Invalid InverseGamma distribution parameters")
    }

    /// Try to create a new inverse gamma distribution.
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

    /// Get the shape parameter (α).
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> f64 {
        self.shape
    }

    /// Get the rate parameter (β).
    #[must_use]
    #[inline]
    pub const fn rate(&self) -> f64 {
        self.rate
    }

    /// Get the mean if it exists (requires shape > 1).
    #[must_use]
    pub fn mean(&self) -> Option<f64> {
        if self.shape > 1.0 {
            Some(self.rate / (self.shape - 1.0))
        } else {
            None
        }
    }

    /// Get the mode.
    #[must_use]
    #[inline]
    pub fn mode(&self) -> f64 {
        self.rate / (self.shape + 1.0)
    }

    /// Get the variance if it exists (requires shape > 2).
    #[must_use]
    pub fn variance(&self) -> Option<f64> {
        if self.shape > 2.0 {
            let diff = self.shape - 1.0;
            Some(self.rate * self.rate / (diff * diff * (self.shape - 2.0)))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
pub struct InverseGammaParams {
    pub shape: f64,
    pub rate: f64,
}

impl DistributionParams for InverseGammaParams {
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

impl InverseGammaParams {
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

impl Distribution for InverseGamma {
    type Value = f64;
    type Params = InverseGammaParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Use the relationship: if X ~ Gamma(α, β), then 1/X ~ InverseGamma(α, β)
        // Note: gamma_with_rng takes (shape, scale) where scale = 1/rate
        // So to sample from Gamma(shape, rate), we pass scale = 1/rate
        let scale = 1.0 / self.rate;
        let gamma_sample = crate::sampling::gamma_with_rng(self.shape, scale, rng);
        1.0 / gamma_sample
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value <= 0.0 {
            return f64::NEG_INFINITY;
        }

        // log PDF: α*log(β) - log(Γ(α)) - (α+1)*log(x) - β/x
        let log_normalizer = self.shape.mul_add(self.rate.ln(), -log_gamma(self.shape));
        (self.shape + 1.0).mul_add(-value.ln(), log_normalizer) - self.rate / value
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = InverseGammaParams::try_new(self.shape, self.rate)?;
        Ok(DistributionInfo {
            type_name: "InverseGamma",
            parameters,
            type_id: Some(type_ids::INVERSE_GAMMA),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "InverseGamma"
    }
}
