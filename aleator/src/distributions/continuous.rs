use super::{Distribution, DistributionError};
use rand::Rng;
use rand_distr::{Distribution as RandDist, Normal as RandNormal, Uniform as RandUniform};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Normal (Gaussian) distribution.
///
/// # Examples
///
/// ```
/// use aleator::distributions::{Distribution, Normal};
/// use rand::thread_rng;
///
/// let dist = Normal::new(0.0, 1.0).unwrap();
/// let mut rng = thread_rng();
/// let sample = dist.sample(&mut rng);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Normal {
    mean: f64,
    std_dev: f64,
}

impl Normal {
    /// Creates a new normal distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `std_dev` is not positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::distributions::Normal;
    ///
    /// let dist = Normal::new(0.0, 1.0).unwrap();
    /// let invalid = Normal::new(0.0, -1.0);
    /// assert!(invalid.is_err());
    /// ```
    pub fn new(mean: f64, std_dev: f64) -> Result<Self, DistributionError> {
        if std_dev <= 0.0 {
            return Err(DistributionError::InvalidParameter(
                "Standard deviation must be positive".to_string(),
            ));
        }

        if !mean.is_finite() || !std_dev.is_finite() {
            return Err(DistributionError::InvalidParameter(
                "Parameters must be finite".to_string(),
            ));
        }

        Ok(Self { mean, std_dev })
    }

    /// Returns the mean of the distribution.
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Returns the standard deviation of the distribution.
    #[must_use]
    pub const fn std_dev(&self) -> f64 {
        self.std_dev
    }
}

impl Distribution for Normal {
    type Value = f64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Value {
        let dist = RandNormal::<f64>::new(self.mean, self.std_dev).expect("Valid parameters already checked");
        dist.sample(rng)
    }

    fn log_prob(&self, value: &Self::Value) -> f64 {
        if !value.is_finite() {
            return f64::NEG_INFINITY;
        }

        let z = (value - self.mean) / self.std_dev;
        -0.5 * 2.0f64.mul_add(self.std_dev.ln(), z.mul_add(z, TAU.ln()))
    }

    fn dist_type(&self) -> &'static str {
        "normal"
    }

    fn params(&self) -> Vec<f64> {
        vec![self.mean, self.std_dev]
    }
}

/// Uniform distribution over a continuous range.
///
/// # Examples
///
/// ```
/// use aleator::distributions::{Distribution, Uniform};
/// use rand::thread_rng;
///
/// let dist = Uniform::new(0.0, 1.0).unwrap();
/// let mut rng = thread_rng();
/// let sample = dist.sample(&mut rng);
/// assert!(sample >= 0.0 && sample < 1.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Uniform {
    low: f64,
    high: f64,
}

impl Uniform {
    /// Creates a new uniform distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `low >= high` or if parameters are not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::distributions::Uniform;
    ///
    /// let dist = Uniform::new(0.0, 1.0).unwrap();
    /// let invalid = Uniform::new(1.0, 0.0);
    /// assert!(invalid.is_err());
    /// ```
    pub fn new(low: f64, high: f64) -> Result<Self, DistributionError> {
        if low >= high {
            return Err(DistributionError::InvalidParameter(
                "Low must be less than high".to_string(),
            ));
        }

        if !low.is_finite() || !high.is_finite() {
            return Err(DistributionError::InvalidParameter(
                "Parameters must be finite".to_string(),
            ));
        }

        Ok(Self { low, high })
    }

    /// Returns the lower bound of the distribution.
    #[must_use]
    pub const fn low(&self) -> f64 {
        self.low
    }

    /// Returns the upper bound of the distribution.
    #[must_use]
    pub const fn high(&self) -> f64 {
        self.high
    }
}

impl Distribution for Uniform {
    type Value = f64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Value {
        let dist = RandUniform::new(self.low, self.high).expect("Valid parameters already checked");
        dist.sample(rng)
    }

    fn log_prob(&self, value: &Self::Value) -> f64 {
        if !value.is_finite() || *value < self.low || *value >= self.high {
            f64::NEG_INFINITY
        } else {
            -(self.high - self.low).ln()
        }
    }

    fn dist_type(&self) -> &'static str {
        "uniform"
    }

    fn params(&self) -> Vec<f64> {
        vec![self.low, self.high]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::rng;

    #[test]
    fn test_normal_distribution() {
        let dist = Normal::new(0.0, 1.0).unwrap();
        let mut rng = rng();

        // Test sampling
        let samples: Vec<f64> = (0..1000).map(|_| dist.sample(&mut rng)).collect();
        #[allow(clippy::cast_precision_loss)]
        let mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;
        assert_relative_eq!(mean, 0.0, epsilon = 0.1);

        // Test log probability
        let log_prob_at_mean = dist.log_prob(&0.0);
        let expected = -0.5 * TAU.ln();
        assert_relative_eq!(log_prob_at_mean, expected, epsilon = 1e-10);

        // Test that log prob decreases away from mean
        assert!(dist.log_prob(&0.0) > dist.log_prob(&1.0));
        assert!(dist.log_prob(&0.0) > dist.log_prob(&-1.0));
    }

    #[test]
    fn test_normal_validation() {
        assert!(Normal::new(0.0, -1.0).is_err());
        assert!(Normal::new(0.0, 0.0).is_err());
        assert!(Normal::new(f64::INFINITY, 1.0).is_err());
        assert!(Normal::new(0.0, f64::NAN).is_err());
    }

    #[test]
    fn test_uniform_distribution() {
        let dist = Uniform::new(0.0, 1.0).unwrap();
        let mut rng = rng();

        // Test sampling
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!((0.0..1.0).contains(&sample));
        }

        // Test log probability
        let log_prob = dist.log_prob(&0.5);
        assert_relative_eq!(log_prob, 0.0, epsilon = 1e-10); // ln(1) = 0

        // Test out of bounds
        assert!(dist.log_prob(&-0.1).is_infinite() && dist.log_prob(&-0.1).is_sign_negative());
        assert!(dist.log_prob(&1.1).is_infinite() && dist.log_prob(&1.1).is_sign_negative());
    }

    #[test]
    fn test_uniform_validation() {
        assert!(Uniform::new(1.0, 0.0).is_err());
        assert!(Uniform::new(0.0, 0.0).is_err());
        assert!(Uniform::new(f64::NEG_INFINITY, 0.0).is_err());
        assert!(Uniform::new(0.0, f64::NAN).is_err());
    }
}
