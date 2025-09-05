use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};
use aleator_math::log_gamma;

/// Beta distribution.
///
/// Common for modeling probabilities and proportions.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Beta, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// // Uniform prior over probabilities
/// let beta = Beta::new(1.0, 1.0);
/// let mut rng = new_rng();
/// let sample = beta.sample(&mut rng);
/// assert!((0.0..=1.0).contains(&sample));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beta {
    alpha: f64,
    beta: f64,
}

impl Beta {
    /// Create a new beta distribution.
    ///
    /// # Panics
    ///
    /// Panics if `alpha <= 0` or `beta <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(alpha: f64, beta: f64) -> Self {
        Self::try_new(alpha, beta).expect("Invalid Beta distribution parameters")
    }

    /// Try to create a new beta distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `alpha <= 0` or `beta <= 0`.
    pub fn try_new(alpha: f64, beta: f64) -> Result<Self, DistributionError> {
        if alpha <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Alpha must be positive, got {alpha}"
            )));
        }
        if beta <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Beta must be positive, got {beta}"
            )));
        }
        Ok(Self { alpha, beta })
    }

    /// Uniform distribution (Beta(1, 1)).
    #[must_use]
    pub const fn uniform() -> Self {
        Self { alpha: 1.0, beta: 1.0 }
    }

    /// Jeffreys prior (Beta(0.5, 0.5)).
    #[must_use]
    pub const fn jeffreys() -> Self {
        Self { alpha: 0.5, beta: 0.5 }
    }

    /// Get the alpha parameter.
    #[must_use]
    #[inline]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Get the beta parameter.
    #[must_use]
    #[inline]
    pub const fn beta(&self) -> f64 {
        self.beta
    }
}

#[derive(Clone, Copy)]
pub struct BetaParams {
    pub alpha: f64,
    pub beta: f64,
}

impl DistributionParams for BetaParams {
    fn to_array(&self) -> [f64; 4] {
        [self.alpha, self.beta, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            alpha: arr[0],
            beta: arr[1],
        }
    }
}

impl BetaParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `alpha <= 0` or `beta <= 0`.
    pub fn try_new(alpha: f64, beta: f64) -> Result<Self, DistributionError> {
        if alpha <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Alpha must be positive, got {alpha}"
            )));
        }
        if beta <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Beta must be positive, got {beta}"
            )));
        }
        Ok(Self { alpha, beta })
    }
}

impl Distribution for Beta {
    type Value = f64;
    type Params = BetaParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        crate::sampling::beta_with_rng(self.alpha, self.beta, rng)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value <= 0.0 || value >= 1.0 {
            return f64::NEG_INFINITY;
        }

        // Use lgamma for numerical stability
        let log_beta = log_gamma(self.alpha) + log_gamma(self.beta) - log_gamma(self.alpha + self.beta);

        (self.alpha - 1.0).mul_add(value.ln(), (self.beta - 1.0) * (1.0 - value).ln()) - log_beta
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = BetaParams::try_new(self.alpha, self.beta)?;
        Ok(DistributionInfo {
            type_name: "Beta",
            parameters,
            type_id: Some(type_ids::BETA),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Beta"
    }
}
