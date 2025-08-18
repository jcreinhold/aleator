//! Continuous probability distributions optimized for scalar operations.
//!
//! All distributions work directly with f64 values, eliminating the 10-100x
//! overhead of tensor abstractions. For gradient-based inference requiring
//! autodiff, use the tensor-based distributions in `aleator-tensor` crate.

use super::{Distribution, DistributionError, DistributionInfo, type_ids};
use crate::math::log_gamma;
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
            let log_beta = log_gamma(self.alpha) + log_gamma(self.beta) - log_gamma(self.alpha + self.beta);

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
        ) - log_gamma(self.shape)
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
/// use aleator_core::distributions::{InverseGamma, Distribution};
/// use aleator_core::sampling::new_rng;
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

impl Distribution for InverseGamma {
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
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new(
            "InverseGamma",
            [self.shape, self.rate, 0.0, 0.0],
            2,
            None, // We'll add the type ID later
        )
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "InverseGamma"
    }
}

/// Half-Cauchy distribution.
///
/// The Half-Cauchy distribution is the positive half of the Cauchy distribution,
/// commonly used as a prior for scale parameters in Bayesian analysis.
/// It has heavier tails than the half-normal, making it more robust to outliers.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{HalfCauchy, Distribution};
/// use aleator_core::sampling::new_rng;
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

impl Distribution for HalfCauchy {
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
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new(
            "HalfCauchy",
            [self.scale, 0.0, 0.0, 0.0],
            1,
            None, // We'll add the type ID later
        )
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "HalfCauchy"
    }
}

/// Chi-square distribution.
///
/// The chi-square distribution is a special case of the gamma distribution
/// with shape = df/2 and rate = 1/2, where df is the degrees of freedom.
/// It arises naturally in hypothesis testing and confidence intervals.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{ChiSquare, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// let chi2 = ChiSquare::new(5);
///
/// let mut rng = new_rng();
/// let sample = chi2.sample(&mut rng);
/// println!("Chi-square sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChiSquare {
    /// Degrees of freedom (must be positive)
    df: u32,
    /// Internal gamma distribution for efficient sampling
    gamma: Gamma,
}

impl ChiSquare {
    /// Create a new chi-square distribution with given degrees of freedom.
    ///
    /// # Panics
    ///
    /// Panics if `df == 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(df: u32) -> Self {
        Self::try_new(df).expect("Invalid ChiSquare distribution parameters")
    }

    /// Try to create a new chi-square distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `df == 0`.
    pub fn try_new(df: u32) -> Result<Self, DistributionError> {
        if df == 0 {
            return Err(DistributionError::InvalidParameter(
                "Degrees of freedom must be positive".to_string(),
            ));
        }
        // Chi-square(df) = Gamma(df/2, 1/2)
        let gamma = Gamma::try_new(f64::from(df) / 2.0, 0.5)?;
        Ok(Self { df, gamma })
    }

    /// Get the degrees of freedom.
    #[must_use]
    #[inline]
    pub const fn df(&self) -> u32 {
        self.df
    }
}

impl Distribution for ChiSquare {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        self.gamma.sample(rng)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        self.gamma.log_prob(value)
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("ChiSquare", [f64::from(self.df), 0.0, 0.0, 0.0], 1, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "ChiSquare"
    }
}

/// Student's t-distribution.
///
/// The Student's t-distribution arises when estimating the mean of a normally
/// distributed population with unknown variance. It has heavier tails than
/// the normal distribution, making it robust to outliers.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{StudentT, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// let t_dist = StudentT::new(10.0);
///
/// let mut rng = new_rng();
/// let sample = t_dist.sample(&mut rng);
/// println!("Student's t sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudentT {
    /// Degrees of freedom (must be positive)
    df: f64,
    /// Precomputed log normalization constant for efficiency
    log_norm: f64,
}

impl StudentT {
    /// Create a new Student's t-distribution with given degrees of freedom.
    ///
    /// # Panics
    ///
    /// Panics if `df <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(df: f64) -> Self {
        Self::try_new(df).expect("Invalid StudentT distribution parameters")
    }

    /// Try to create a new Student's t-distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `df <= 0`.
    pub fn try_new(df: f64) -> Result<Self, DistributionError> {
        if df <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Degrees of freedom must be positive, got {df}"
            )));
        }

        // Precompute log normalization constant: log(Gamma((df + 1)/2) / (sqrt(df * pi) * Gamma(df/2)))
        let log_norm = 0.5f64.mul_add(-(df * PI).ln(), log_gamma(f64::midpoint(df, 1.0)) - log_gamma(df / 2.0));

        Ok(Self { df, log_norm })
    }

    /// Get the degrees of freedom.
    #[must_use]
    #[inline]
    pub const fn df(&self) -> f64 {
        self.df
    }
}

impl Distribution for StudentT {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Sample using the Normal-Gamma mixture representation:
        // t ~ N(0, 1) / sqrt(chi2(df) / df)
        let normal = crate::sampling::rng::ziggurat_normal(rng);
        let chi2 = crate::sampling::gamma_with_rng(self.df / 2.0, 2.0, rng);
        normal / (chi2 / self.df).sqrt()
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        // log PDF: log_norm - ((df + 1) / 2) * log(1 + x^2 / df)
        f64::midpoint(self.df, 1.0).mul_add(-(value * value / self.df).ln_1p(), self.log_norm)
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("StudentT", [self.df, 0.0, 0.0, 0.0], 1, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "StudentT"
    }
}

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
pub struct Lognormal {
    /// Mean of the underlying normal distribution
    mu: f64,
    /// Standard deviation of the underlying normal distribution
    sigma: f64,
    /// Underlying normal distribution for efficient sampling
    normal: Normal,
}

impl Lognormal {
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

impl Distribution for Lognormal {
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
        0.5f64.mul_add(-(2.0 * PI).ln(), -log_x - self.sigma.ln())
            - (log_x - self.mu).powi(2) / (2.0 * self.sigma.powi(2))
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

/// Laplace (double exponential) distribution.
///
/// The Laplace distribution has heavier tails than the normal distribution
/// and is useful for modeling data with outliers or when you expect sharp peaks.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Laplace, Distribution};
/// use aleator_core::sampling::new_rng;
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

impl Distribution for Laplace {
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
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Laplace", [self.location, self.scale, 0.0, 0.0], 2, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Laplace"
    }
}

/// Cauchy distribution.
///
/// The Cauchy distribution has extremely heavy tails and undefined mean and variance.
/// It's the distribution of the ratio of two independent standard normal variables.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Cauchy, Distribution};
/// use aleator_core::sampling::new_rng;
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

impl Distribution for Cauchy {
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
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Cauchy", [self.location, self.scale, 0.0, 0.0], 2, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Cauchy"
    }
}

/// Logistic distribution.
///
/// The logistic distribution is similar to the normal distribution but with
/// heavier tails. It's commonly used in logistic regression and neural networks.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Logistic, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// let logistic = Logistic::new(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = logistic.sample(&mut rng);
/// println!("Logistic sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Logistic {
    /// Location parameter (mean)
    location: f64,
    /// Scale parameter (must be positive)
    scale: f64,
}

impl Logistic {
    /// Create a new logistic distribution.
    ///
    /// # Panics
    ///
    /// Panics if `scale <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(location: f64, scale: f64) -> Self {
        Self::try_new(location, scale).expect("Invalid Logistic distribution parameters")
    }

    /// Try to create a new logistic distribution.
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

impl Distribution for Logistic {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Use inverse CDF method
        let u = rng.f64();
        self.scale.mul_add((u / (1.0 - u)).ln(), self.location)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        // log PDF: -(x - location)/scale - log(scale) - 2*log(1 + exp(-(x - location)/scale))
        let z = (value - self.location) / self.scale;
        2.0f64.mul_add(-(-z).exp().ln_1p(), -z - self.scale.ln())
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Logistic", [self.location, self.scale, 0.0, 0.0], 2, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Logistic"
    }
}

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

/// F-distribution.
///
/// The F-distribution arises in the testing of whether two observed samples
/// have the same variance. It's the ratio of two chi-square distributions.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{FDistribution, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// let f_dist = FDistribution::new(5.0, 10.0);
///
/// let mut rng = new_rng();
/// let sample = f_dist.sample(&mut rng);
/// println!("F-distribution sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FDistribution {
    /// Degrees of freedom for numerator
    df1: f64,
    /// Degrees of freedom for denominator
    df2: f64,
    /// Internal chi-square distributions for efficient sampling
    chi2_1: ChiSquare,
    chi2_2: ChiSquare,
    /// Precomputed log normalization constant
    log_norm: f64,
}

impl FDistribution {
    /// Create a new F-distribution.
    ///
    /// # Panics
    ///
    /// Panics if `df1 <= 0` or `df2 <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(df1: f64, df2: f64) -> Self {
        Self::try_new(df1, df2).expect("Invalid FDistribution parameters")
    }

    /// Try to create a new F-distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `df1 <= 0` or `df2 <= 0`.
    pub fn try_new(df1: f64, df2: f64) -> Result<Self, DistributionError> {
        if df1 <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "df1 must be positive, got {df1}"
            )));
        }
        if df2 <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "df2 must be positive, got {df2}"
            )));
        }

        // Create chi-square distributions for sampling
        let chi2_1 = ChiSquare::new(df1 as u32);
        let chi2_2 = ChiSquare::new(df2 as u32);

        // Precompute log normalization constant
        let log_norm = 0.5f64.mul_add(df1.mul_add(df1.ln(), df2 * df2.ln()), log_gamma(0.5 * (df1 + df2)))
            - log_gamma(0.5 * df1)
            - log_gamma(0.5 * df2);

        Ok(Self {
            df1,
            df2,
            chi2_1,
            chi2_2,
            log_norm,
        })
    }

    /// Get the first degrees of freedom parameter.
    #[must_use]
    #[inline]
    pub const fn df1(&self) -> f64 {
        self.df1
    }

    /// Get the second degrees of freedom parameter.
    #[must_use]
    #[inline]
    pub const fn df2(&self) -> f64 {
        self.df2
    }
}

impl Distribution for FDistribution {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // F ~ (chi2_1/df1) / (chi2_2/df2)
        let x1 = self.chi2_1.sample(rng) / self.df1;
        let x2 = self.chi2_2.sample(rng) / self.df2;
        x1 / x2
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value <= 0.0 {
            return f64::NEG_INFINITY;
        }
        // log PDF computation
        (0.5 * (self.df1 + self.df2)).mul_add(
            -(self.df1 * value / self.df2).ln_1p(),
            (0.5 * (self.df1 - 2.0)).mul_add(value.ln(), self.log_norm),
        )
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("FDistribution", [self.df1, self.df2, 0.0, 0.0], 2, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "FDistribution"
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
