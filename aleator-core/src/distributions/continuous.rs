//! Continuous probability distributions optimized for scalar operations.
//!
//! All distributions work directly with f64 values, eliminating the 10-100x
//! overhead of tensor abstractions. For gradient-based inference requiring
//! autodiff, use the tensor-based distributions in `aleator-tensor` crate.

use super::{Distribution, DistributionError, DistributionInfo, type_ids};
use core::f64::consts::PI;

/// Normal (Gaussian) distribution.
///
/// The most common continuous distribution, arising from the central limit theorem.
/// This implementation works directly with f64 values for maximum performance.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Normal, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// let normal = Normal::new(100.0, 20.0);
///
/// let mut rng = new_rng();
/// let sample = normal.sample(&mut rng);
/// println!("Sampled: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Normal {
    mean: f64,
    std: f64,
    /// Precomputed log(std) for efficiency in `log_prob`
    log_std: f64,
    /// Precomputed log(2π * std²) for efficiency
    log_2pi_std_sq: f64,
}

impl Normal {
    /// Create a new normal distribution.
    ///
    /// # Panics
    ///
    /// Panics if `std <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(mean: f64, std: f64) -> Self {
        Self::try_new(mean, std).expect("Invalid Normal distribution parameters")
    }

    /// Try to create a new normal distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `std <= 0`.
    pub fn try_new(mean: f64, std: f64) -> Result<Self, DistributionError> {
        if std <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Standard deviation must be positive, got {std}"
            )));
        }
        Ok(Self {
            mean,
            std,
            log_std: std.ln(),
            log_2pi_std_sq: (2.0 * PI * std * std).ln(),
        })
    }

    /// Standard normal distribution (mean=0, std=1).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            mean: 0.0,
            std: 1.0,
            log_std: 0.0, // ln(1) = 0
            log_2pi_std_sq: (2.0 * PI).ln(),
        }
    }

    /// Get the mean parameter.
    #[must_use]
    #[inline]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Get the standard deviation parameter.
    #[must_use]
    #[inline]
    pub const fn std(&self) -> f64 {
        self.std
    }
}

impl Distribution for Normal {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        crate::profile_zone!("normal_sample", {
            // Use deterministic Ziggurat sampling with the provided RNG
            let z = crate::sampling::rng::ziggurat_normal(rng);
            z.mul_add(self.std, self.mean)
        })
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        crate::profile_zone!("normal_log_prob", {
            // Standardize: z = (x - μ) / σ
            let z = (value - self.mean) / self.std;

            // log(pdf) = -0.5 * z² - 0.5 * log(2π * σ²)
            (-0.5 * z).mul_add(z, -(0.5 * self.log_2pi_std_sq))
        })
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Normal", [self.mean, self.std, 0.0, 0.0], 2, Some(type_ids::NORMAL))
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Normal"
    }
}

/// Uniform distribution over [min, max).
///
/// Every value in the range has equal probability.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Uniform, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// let uniform = Uniform::new(0.0, 1.0);
/// let mut rng = new_rng();
/// let sample = uniform.sample(&mut rng);
/// assert!((0.0..1.0).contains(&sample));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Uniform {
    min: f64,
    max: f64,
    /// Precomputed width for efficiency
    width: f64,
    /// Precomputed -log(width) for `log_prob`
    neg_log_width: f64,
}

impl Uniform {
    /// Create a new uniform distribution.
    ///
    /// # Panics
    ///
    /// Panics if `min >= max`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(min: f64, max: f64) -> Self {
        Self::try_new(min, max).expect("Invalid Uniform distribution parameters")
    }

    /// Try to create a new uniform distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `min >= max`.
    pub fn try_new(min: f64, max: f64) -> Result<Self, DistributionError> {
        if min >= max {
            return Err(DistributionError::InvalidParameter(format!(
                "min must be less than max, got [{min}, {max})"
            )));
        }
        let width = max - min;
        Ok(Self {
            min,
            max,
            width,
            neg_log_width: -(width.ln()),
        })
    }

    /// Standard uniform distribution over [0, 1).
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            min: 0.0,
            max: 1.0,
            width: 1.0,
            neg_log_width: 0.0, // -ln(1) = 0
        }
    }

    /// Get the minimum parameter.
    #[must_use]
    #[inline]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// Get the maximum parameter.
    #[must_use]
    #[inline]
    pub const fn max(&self) -> f64 {
        self.max
    }
}

impl Distribution for Uniform {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Direct transformation: min + width * U(0,1)
        let u = rng.f64();
        u.mul_add(self.width, self.min)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value >= self.min && value < self.max {
            self.neg_log_width
        } else {
            f64::NEG_INFINITY
        }
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Uniform", [self.min, self.max, 0.0, 0.0], 2, Some(type_ids::UNIFORM))
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Uniform"
    }
}

/// Beta distribution.
///
/// Common for modeling probabilities and proportions.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Beta, Distribution};
/// use aleator_core::sampling::new_rng;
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

impl Distribution for Beta {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        crate::profile_zone!("beta_sample", {
            crate::sampling::beta_with_rng(self.alpha, self.beta, rng)
        })
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        crate::profile_zone!("beta_log_prob", {
            if value <= 0.0 || value >= 1.0 {
                return f64::NEG_INFINITY;
            }

            // Use lgamma for numerical stability
            let log_beta = crate::sampling::lgamma(self.alpha) + crate::sampling::lgamma(self.beta)
                - crate::sampling::lgamma(self.alpha + self.beta);

            (self.alpha - 1.0).mul_add(value.ln(), (self.beta - 1.0) * (1.0 - value).ln()) - log_beta
        })
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Beta", [self.alpha, self.beta, 0.0, 0.0], 2, Some(type_ids::BETA))
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Beta"
    }
}

/// Gamma distribution.
///
/// Common for modeling positive real values like waiting times.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Gamma, Distribution};
/// use aleator_core::sampling::new_rng;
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

impl Distribution for Gamma {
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
        ) - crate::sampling::lgamma(self.shape)
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Gamma", [self.shape, self.rate, 0.0, 0.0], 2, Some(type_ids::GAMMA))
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Gamma"
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::sampling::new_rng;

    #[test]
    fn test_normal_standard() {
        let dist = Normal::standard();
        assert!((dist.mean() - 0.0).abs() < f64::EPSILON);
        assert!((dist.std() - 1.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        let sample = dist.sample(&mut rng);
        assert!(sample.is_finite());

        // Log prob at mean should be highest
        let log_prob_mean = dist.log_prob(0.0);
        let log_prob_away = dist.log_prob(2.0);
        assert!(log_prob_mean > log_prob_away);
    }

    #[test]
    fn test_uniform_standard() {
        let dist = Uniform::standard();
        assert!((dist.min() - 0.0).abs() < f64::EPSILON);
        assert!((dist.max() - 1.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!(sample >= 0.0);
            assert!(sample < 1.0);
        }

        // Log prob inside range
        assert!((dist.log_prob(0.5) - 0.0).abs() < f64::EPSILON); // -ln(1) = 0

        // Log prob outside range
        assert!((dist.log_prob(-0.1)).is_infinite() && (dist.log_prob(-0.1)).is_sign_negative());
        assert!((dist.log_prob(1.0)).is_infinite() && (dist.log_prob(1.0)).is_sign_negative());
    }

    #[test]
    fn test_beta_uniform() {
        let dist = Beta::uniform();
        assert!((dist.alpha() - 1.0).abs() < f64::EPSILON);
        assert!((dist.beta() - 1.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!((0.0..=1.0).contains(&sample));
        }
    }

    #[test]
    fn test_gamma_exponential() {
        let dist = Gamma::exponential(2.0);
        assert!((dist.shape() - 1.0).abs() < f64::EPSILON);
        assert!((dist.rate() - 2.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!(sample > 0.0);
        }
    }

    #[test]
    #[should_panic(expected = "Standard deviation must be positive")]
    fn test_normal_invalid_std() {
        let _ = Normal::new(0.0, -1.0);
    }

    #[test]
    #[should_panic(expected = "min must be less than max")]
    fn test_uniform_invalid_range() {
        let _ = Uniform::new(1.0, 0.0);
    }

    #[test]
    #[should_panic(expected = "Alpha must be positive")]
    fn test_beta_invalid_alpha() {
        let _ = Beta::new(-1.0, 1.0);
    }

    #[test]
    #[should_panic(expected = "Shape must be positive")]
    fn test_gamma_invalid_shape() {
        let _ = Gamma::new(-1.0, 1.0);
    }
}
