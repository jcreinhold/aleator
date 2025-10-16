use std::f64::consts::TAU;

use super::Normal;
use crate::{Distribution, DistributionError, DistributionInfo};

/// Lognormal distribution.
///
/// The lognormal distribution is the distribution of a random variable whose
/// logarithm is normally distributed. It's commonly used for modeling positive
/// values that grow multiplicatively.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Lognormal, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// let lognormal = Lognormal::new(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = lognormal.sample(&mut rng);
/// println!("Lognormal sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogNormal {
    /// Mean of the underlying normal distribution
    mu: f64,
    /// Standard deviation of the underlying normal distribution
    sigma: f64,
    /// Underlying normal distribution for efficient sampling
    normal: Normal,
}

impl LogNormal {
    /// Create a new lognormal distribution.
    ///
    /// # Arguments
    /// * `mu` - Mean of the underlying normal distribution
    /// * `sigma` - Standard deviation of the underlying normal distribution (must be > 0)
    ///
    /// # Panics
    ///
    /// Panics if `sigma <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(mu: f64, sigma: f64) -> Self {
        Self::try_new(mu, sigma).expect("Invalid Lognormal distribution parameters")
    }

    /// Try to create a new lognormal distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `sigma <= 0`.
    pub fn try_new(mu: f64, sigma: f64) -> Result<Self, DistributionError> {
        let normal = Normal::try_new(mu, sigma)?;
        Ok(Self { mu, sigma, normal })
    }

    /// Get the mu parameter.
    #[must_use]
    #[inline]
    pub const fn mu(&self) -> f64 {
        self.mu
    }

    /// Get the sigma parameter.
    #[must_use]
    #[inline]
    pub const fn sigma(&self) -> f64 {
        self.sigma
    }
}

impl Distribution for LogNormal {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Sample from normal and exponentiate
        self.normal.sample(rng).exp()
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value <= 0.0 {
            return f64::NEG_INFINITY;
        }
        // log PDF: -log(x) - log(sigma) - log(sqrt(2π)) - (log(x) - mu)^2 / (2 * sigma^2)
        let log_x = value.ln();
        0.5f64.mul_add(-(TAU).ln(), -log_x - self.sigma.ln()) - (log_x - self.mu).powi(2) / (2.0 * self.sigma.powi(2))
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Lognormal", [self.mu, self.sigma, 0.0, 0.0], 2, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Lognormal"
    }
}
