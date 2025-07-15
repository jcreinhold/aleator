//! Result-based factory functions for creating distributions.
//!
//! These functions provide safe alternatives to the panic-based factory functions,
//! returning `Result` types instead of panicking on invalid inputs.

use crate::backend::{ComputationBackend, SimpleBackend};
use crate::distributions::{Bernoulli, Beta, Categorical, Gamma, Normal, Uniform};
use crate::types::{PositiveReal, Probability};
use thiserror::Error;

/// Error type for distribution factory functions.
#[derive(Debug, Error, PartialEq)]
pub enum FactoryError {
    /// Parameter is not positive when it should be.
    #[error("Parameter '{name}' must be positive, got {value}")]
    NotPositive { name: &'static str, value: f64 },

    /// Parameter is not finite.
    #[error("Parameter '{name}' must be finite, got {value}")]
    NotFinite { name: &'static str, value: f64 },

    /// Invalid range for uniform distribution.
    #[error("Uniform distribution requires min < max, got min={min}, max={max}")]
    InvalidRange { min: f64, max: f64 },

    /// Probability value is not in [0, 1].
    #[error("Probability must be in [0, 1], got {value}")]
    InvalidProbability { value: f64 },

    /// Empty probability vector.
    #[error("Categorical distribution requires at least one probability")]
    EmptyProbabilities,

    /// Probabilities don't sum to 1.
    #[error("Categorical probabilities must sum to 1.0, got {sum}")]
    InvalidProbabilitySum { sum: f64 },
}

/// Tries to create a normal (Gaussian) distribution.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::try_normal;
///
/// // Valid parameters
/// let dist = try_normal(0.0, 1.0).unwrap();
///
/// // Invalid standard deviation
/// assert!(try_normal(0.0, -1.0).is_err());
/// ```
///
/// # Errors
///
/// Returns an error if:
/// - `std` ≤ 0
/// - Either parameter is non-finite (NaN or infinite)
pub fn try_normal(mean: f64, std: f64) -> Result<Normal<SimpleBackend>, FactoryError> {
    if !mean.is_finite() {
        return Err(FactoryError::NotFinite {
            name: "mean",
            value: mean,
        });
    }

    let std_positive = PositiveReal::from_f64(std).ok_or_else(|| {
        if std.is_finite() {
            FactoryError::NotPositive {
                name: "std",
                value: std,
            }
        } else {
            FactoryError::NotFinite {
                name: "std",
                value: std,
            }
        }
    })?;

    Ok(Normal::new(
        <SimpleBackend as ComputationBackend>::from_f64(mean),
        std_positive,
    ))
}

/// Tries to create a uniform distribution over [min, max).
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::try_uniform;
///
/// // Valid range
/// let dist = try_uniform(0.0, 1.0).unwrap();
///
/// // Invalid range
/// assert!(try_uniform(1.0, 0.0).is_err());
/// ```
///
/// # Errors
///
/// Returns an error if:
/// - `min` ≥ `max`
/// - Either parameter is non-finite
pub fn try_uniform(min: f64, max: f64) -> Result<Uniform<SimpleBackend>, FactoryError> {
    if !min.is_finite() {
        return Err(FactoryError::NotFinite {
            name: "min",
            value: min,
        });
    }
    if !max.is_finite() {
        return Err(FactoryError::NotFinite {
            name: "max",
            value: max,
        });
    }
    if min >= max {
        return Err(FactoryError::InvalidRange { min, max });
    }

    Ok(Uniform::new(
        <SimpleBackend as ComputationBackend>::from_f64(min),
        <SimpleBackend as ComputationBackend>::from_f64(max),
    ))
}

/// Tries to create a gamma distribution.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::try_gamma;
///
/// // Valid parameters
/// let dist = try_gamma(2.0, 1.0).unwrap();
///
/// // Invalid shape
/// assert!(try_gamma(-1.0, 1.0).is_err());
/// ```
///
/// # Errors
///
/// Returns an error if:
/// - `shape` ≤ 0
/// - `rate` ≤ 0
/// - Either parameter is non-finite
pub fn try_gamma(shape: f64, rate: f64) -> Result<Gamma<SimpleBackend>, FactoryError> {
    let shape_positive = PositiveReal::from_f64(shape).ok_or_else(|| {
        if shape.is_finite() {
            FactoryError::NotPositive {
                name: "shape",
                value: shape,
            }
        } else {
            FactoryError::NotFinite {
                name: "shape",
                value: shape,
            }
        }
    })?;

    let rate_positive = PositiveReal::from_f64(rate).ok_or_else(|| {
        if rate.is_finite() {
            FactoryError::NotPositive {
                name: "rate",
                value: rate,
            }
        } else {
            FactoryError::NotFinite {
                name: "rate",
                value: rate,
            }
        }
    })?;

    Ok(Gamma::new(shape_positive, rate_positive))
}

/// Tries to create a beta distribution.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::try_beta;
///
/// // Valid parameters
/// let dist = try_beta(2.0, 2.0).unwrap();
///
/// // Invalid alpha
/// assert!(try_beta(0.0, 1.0).is_err());
/// ```
///
/// # Errors
///
/// Returns an error if:
/// - `alpha` ≤ 0
/// - `beta` ≤ 0
/// - Either parameter is non-finite
pub fn try_beta(alpha: f64, beta: f64) -> Result<Beta<SimpleBackend>, FactoryError> {
    let alpha_positive = PositiveReal::from_f64(alpha).ok_or_else(|| {
        if alpha.is_finite() {
            FactoryError::NotPositive {
                name: "alpha",
                value: alpha,
            }
        } else {
            FactoryError::NotFinite {
                name: "alpha",
                value: alpha,
            }
        }
    })?;

    let beta_positive = PositiveReal::from_f64(beta).ok_or_else(|| {
        if beta.is_finite() {
            FactoryError::NotPositive {
                name: "beta",
                value: beta,
            }
        } else {
            FactoryError::NotFinite {
                name: "beta",
                value: beta,
            }
        }
    })?;

    Ok(Beta::new(alpha_positive, beta_positive))
}

/// Tries to create a Bernoulli distribution.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::try_bernoulli;
///
/// // Valid probability
/// let dist = try_bernoulli(0.5).unwrap();
///
/// // Invalid probability
/// assert!(try_bernoulli(1.5).is_err());
/// ```
///
/// # Errors
///
/// Returns an error if:
/// - `p` is not in [0, 1]
/// - `p` is non-finite
pub fn try_bernoulli(p: f64) -> Result<Bernoulli<SimpleBackend>, FactoryError> {
    let prob = Probability::from_f64(p).ok_or_else(|| {
        if p.is_finite() {
            FactoryError::InvalidProbability { value: p }
        } else {
            FactoryError::NotFinite { name: "p", value: p }
        }
    })?;

    Ok(Bernoulli::new(prob))
}

/// Tries to create a categorical distribution.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::try_categorical;
///
/// // Valid probabilities
/// let dist = try_categorical(&[0.5, 0.3, 0.2]).unwrap();
///
/// // Invalid sum
/// assert!(try_categorical(&[0.5, 0.5, 0.5]).is_err());
/// ```
///
/// # Errors
///
/// Returns an error if:
/// - `probs` is empty
/// - Any probability is negative or non-finite
/// - Probabilities don't sum to approximately 1.0 (within 1e-6)
pub fn try_categorical(probs: &[f64]) -> Result<Categorical<SimpleBackend>, FactoryError> {
    if probs.is_empty() {
        return Err(FactoryError::EmptyProbabilities);
    }

    let sum: f64 = probs.iter().sum();
    if (sum - 1.0).abs() > 1e-6 {
        return Err(FactoryError::InvalidProbabilitySum { sum });
    }

    let probabilities: Result<Vec<_>, _> = probs
        .iter()
        .map(|&p| {
            Probability::from_f64(p).ok_or_else(|| {
                if p.is_finite() {
                    FactoryError::InvalidProbability { value: p }
                } else {
                    FactoryError::NotFinite {
                        name: "probability",
                        value: p,
                    }
                }
            })
        })
        .collect();

    let probabilities = probabilities?;

    Categorical::new(probabilities).map_err(|_| FactoryError::InvalidProbabilitySum { sum })
}

/// Tries to create an exponential distribution.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::try_exponential;
///
/// // Valid rate
/// let dist = try_exponential(0.5).unwrap();
///
/// // Invalid rate
/// assert!(try_exponential(-1.0).is_err());
/// ```
///
/// # Errors
///
/// Returns an error if:
/// - `rate` ≤ 0
/// - `rate` is non-finite
pub fn try_exponential(rate: f64) -> Result<Gamma<SimpleBackend>, FactoryError> {
    // Exponential is a special case of Gamma with shape = 1
    try_gamma(1.0, rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_try_normal() {
        // Valid cases
        assert!(try_normal(0.0, 1.0).is_ok());
        assert!(try_normal(-10.0, 0.1).is_ok());
        assert!(try_normal(100.0, 50.0).is_ok());

        // Invalid cases
        assert!(matches!(
            try_normal(0.0, 0.0),
            Err(FactoryError::NotPositive { name: "std", value }) if (value - 0.0).abs() < f64::EPSILON
        ));
        assert!(matches!(
            try_normal(0.0, -1.0),
            Err(FactoryError::NotPositive { name: "std", value }) if (value - (-1.0)).abs() < f64::EPSILON
        ));
        assert!(matches!(
            try_normal(f64::NAN, 1.0),
            Err(FactoryError::NotFinite { name: "mean", .. })
        ));
        assert!(matches!(
            try_normal(0.0, f64::INFINITY),
            Err(FactoryError::NotFinite { name: "std", .. })
        ));
    }

    #[test]
    fn test_try_uniform() {
        // Valid cases
        assert!(try_uniform(0.0, 1.0).is_ok());
        assert!(try_uniform(-10.0, 10.0).is_ok());

        // Invalid cases
        assert!(matches!(
            try_uniform(1.0, 0.0),
            Err(FactoryError::InvalidRange { min, max }) if (min - 1.0).abs() < f64::EPSILON && (max - 0.0).abs() < f64::EPSILON
        ));
        assert!(matches!(
            try_uniform(1.0, 1.0),
            Err(FactoryError::InvalidRange { min, max }) if (min - 1.0).abs() < f64::EPSILON && (max - 1.0).abs() < f64::EPSILON
        ));
        assert!(matches!(
            try_uniform(f64::NEG_INFINITY, 0.0),
            Err(FactoryError::NotFinite { name: "min", .. })
        ));
    }

    #[test]
    fn test_try_categorical() {
        // Valid cases
        assert!(try_categorical(&[1.0]).is_ok());
        assert!(try_categorical(&[0.5, 0.5]).is_ok());
        assert!(try_categorical(&[0.333_333_33, 0.333_333_33, 0.333_333_34]).is_ok());

        // Invalid cases
        assert!(matches!(try_categorical(&[]), Err(FactoryError::EmptyProbabilities)));
        assert!(matches!(
            try_categorical(&[0.5, 0.4]),
            Err(FactoryError::InvalidProbabilitySum { sum }) if (sum - 0.9).abs() < f64::EPSILON
        ));
        assert!(matches!(
            try_categorical(&[-0.5, 1.5]),
            Err(FactoryError::InvalidProbability { value }) if (value - (-0.5)).abs() < f64::EPSILON
        ));
    }
}
