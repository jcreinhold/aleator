//! Factory functions for creating distributions.
//!
//! This module provides convenient factory functions that are the primary
//! interface for creating distributions. All functions work directly with
//! f64 values, eliminating the overhead of tensor abstractions.

use super::{
    continuous::{Beta, Gamma, Normal, Uniform},
    discrete::{Bernoulli, Categorical},
};

// === Continuous Distributions ===

/// Create a normal (Gaussian) distribution.
///
/// # Arguments
///
/// * `mean` - The mean (μ) of the distribution
/// * `std` - The standard deviation (σ), must be > 0
///
/// # Panics
///
/// Panics if `std <= 0`.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::normal;
///
/// let dist = normal(100.0, 15.0);
/// ```
#[must_use]
#[inline]
pub fn normal(mean: f64, std: f64) -> Normal {
    Normal::new(mean, std)
}

/// Create a uniform distribution over [min, max).
///
/// # Arguments
///
/// * `min` - The minimum value (inclusive)
/// * `max` - The maximum value (exclusive)
///
/// # Panics
///
/// Panics if `min >= max`.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::uniform;
///
/// let dist = uniform(0.0, 1.0);
/// ```
#[must_use]
#[inline]
pub fn uniform(min: f64, max: f64) -> Uniform {
    Uniform::new(min, max)
}

/// Create a beta distribution.
///
/// # Arguments
///
/// * `alpha` - The alpha parameter, must be > 0
/// * `beta` - The beta parameter, must be > 0
///
/// # Panics
///
/// Panics if `alpha <= 0` or `beta <= 0`.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::beta;
///
/// // Uniform prior over probabilities
/// let dist = beta(1.0, 1.0);
/// ```
#[must_use]
#[inline]
pub fn beta(alpha: f64, beta: f64) -> Beta {
    Beta::new(alpha, beta)
}

/// Create a gamma distribution.
///
/// # Arguments
///
/// * `shape` - The shape parameter (k), must be > 0
/// * `rate` - The rate parameter (θ), must be > 0
///
/// # Panics
///
/// Panics if `shape <= 0` or `rate <= 0`.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::gamma;
///
/// // Shape=2, Rate=0.5 (mean=4, variance=8)
/// let dist = gamma(2.0, 0.5);
/// ```
#[must_use]
#[inline]
pub fn gamma(shape: f64, rate: f64) -> Gamma {
    Gamma::new(shape, rate)
}

// === Discrete Distributions ===

/// Create a Bernoulli distribution (coin flip).
///
/// # Arguments
///
/// * `p` - The probability of success, must be in [0, 1]
///
/// # Panics
///
/// Panics if `p` is not in [0, 1].
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::bernoulli;
///
/// // Fair coin
/// let dist = bernoulli(0.5);
/// ```
#[must_use]
#[inline]
pub fn bernoulli(p: f64) -> Bernoulli {
    Bernoulli::new(p)
}

/// Create a categorical distribution.
///
/// # Arguments
///
/// * `weights` - The weights for each category (automatically normalized)
///
/// # Panics
///
/// Panics if weights are empty or all non-positive.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::categorical;
///
/// // Biased die
/// let dist = categorical(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
/// ```
#[must_use]
#[inline]
pub fn categorical(weights: &[f64]) -> Categorical {
    Categorical::new(weights)
}

// === Specialized Constructors ===

/// Create a standard normal distribution N(0, 1).
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::standard_normal;
///
/// let dist = standard_normal();
/// ```
#[must_use]
#[inline]
pub fn standard_normal() -> Normal {
    Normal::standard()
}

/// Create a standard uniform distribution U(0, 1).
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::standard_uniform;
///
/// let dist = standard_uniform();
/// ```
#[must_use]
#[inline]
pub const fn standard_uniform() -> Uniform {
    Uniform::standard()
}

/// Create an exponential distribution.
///
/// # Arguments
///
/// * `rate` - The rate parameter (λ), must be > 0
///
/// # Panics
///
/// Panics if `rate <= 0`.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::exponential;
///
/// // Mean = 1/2 = 0.5
/// let dist = exponential(2.0);
/// ```
#[must_use]
#[inline]
pub fn exponential(rate: f64) -> Gamma {
    Gamma::exponential(rate)
}

/// Create a fair coin Bernoulli(0.5).
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::fair_coin;
///
/// let dist = fair_coin();
/// ```
#[must_use]
#[inline]
pub fn fair_coin() -> Bernoulli {
    Bernoulli::fair()
}

/// Create a uniform categorical distribution.
///
/// All categories have equal probability.
///
/// # Arguments
///
/// * `n` - The number of categories, must be > 0
///
/// # Panics
///
/// Panics if `n == 0`.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::uniform_categorical;
///
/// // Fair six-sided die
/// let dist = uniform_categorical(6);
/// ```
#[must_use]
#[inline]
pub fn uniform_categorical(n: usize) -> Categorical {
    Categorical::uniform(n)
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::distributions::Distribution;
    use crate::sampling::new_rng;

    #[test]
    fn test_factory_normal() {
        let dist = normal(5.0, 2.0);
        assert!((dist.mean() - 5.0).abs() < f64::EPSILON);
        assert!((dist.std() - 2.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        let sample = dist.sample(&mut rng);
        assert!(sample.is_finite());
    }

    #[test]
    fn test_factory_uniform() {
        let dist = uniform(-1.0, 1.0);
        assert!((dist.min() - (-1.0)).abs() < f64::EPSILON);
        assert!((dist.max() - 1.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        let sample = dist.sample(&mut rng);
        assert!((-1.0..1.0).contains(&sample));
    }

    #[test]
    fn test_factory_beta() {
        let dist = beta(2.0, 3.0);
        assert!((dist.alpha() - 2.0).abs() < f64::EPSILON);
        assert!((dist.beta() - 3.0).abs() < f64::EPSILON);

        let mut rng = new_rng();
        let sample = dist.sample(&mut rng);
        assert!((0.0..=1.0).contains(&sample));
    }

    #[test]
    fn test_factory_gamma() {
        let dist = gamma(2.0, 0.5);
        assert!((dist.shape() - 2.0).abs() < f64::EPSILON);
        assert!((dist.rate() - 0.5).abs() < f64::EPSILON);

        let mut rng = new_rng();
        let sample = dist.sample(&mut rng);
        assert!(sample > 0.0);
    }

    #[test]
    fn test_factory_bernoulli() {
        let dist = bernoulli(0.7);
        assert!((dist.p() - 0.7).abs() < f64::EPSILON);

        let mut rng = new_rng();
        let sample = dist.sample(&mut rng);
        assert!((sample - 0.0).abs() < f64::EPSILON || (sample - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_factory_categorical() {
        let dist = categorical(&[1.0, 2.0, 3.0]);
        assert!(dist.num_categories() == 3);

        let mut rng = new_rng();
        let sample = dist.sample(&mut rng);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let k = sample as usize;
        assert!(k < 3);
    }

    #[test]
    fn test_specialized_constructors() {
        let std_normal = standard_normal();
        assert!((std_normal.mean() - 0.0).abs() < f64::EPSILON);
        assert!((std_normal.std() - 1.0).abs() < f64::EPSILON);

        let std_uniform = standard_uniform();
        assert!((std_uniform.min() - 0.0).abs() < f64::EPSILON);
        assert!((std_uniform.max() - 1.0).abs() < f64::EPSILON);

        let exp = exponential(2.0);
        assert!((exp.shape() - 1.0).abs() < f64::EPSILON);
        assert!((exp.rate() - 2.0).abs() < f64::EPSILON);

        let fair = fair_coin();
        assert!((fair.p() - 0.5).abs() < f64::EPSILON);

        let uniform_cat = uniform_categorical(4);
        assert!(uniform_cat.num_categories() == 4);
    }
}
