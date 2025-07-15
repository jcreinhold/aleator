use super::{Distribution, DistributionError};
use rand::Rng;
use rand_distr::{Bernoulli as RandBernoulli, Distribution as RandDist};
use serde::{Deserialize, Serialize};

/// Bernoulli distribution for binary outcomes.
///
/// # Examples
///
/// ```
/// use aleator::distributions::{Distribution, Bernoulli};
/// use rand::thread_rng;
///
/// let dist = Bernoulli::new(0.7).unwrap();
/// let mut rng = thread_rng();
/// let sample = dist.sample(&mut rng);
/// assert!(sample == 0.0 || sample == 1.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bernoulli {
    p: f64,
}

impl Bernoulli {
    /// Creates a new Bernoulli distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `p` is not in [0, 1].
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::distributions::Bernoulli;
    ///
    /// let dist = Bernoulli::new(0.5).unwrap();
    /// let invalid = Bernoulli::new(1.5);
    /// assert!(invalid.is_err());
    /// ```
    pub fn new(p: f64) -> Result<Self, DistributionError> {
        if !(0.0..=1.0).contains(&p) {
            return Err(DistributionError::InvalidParameter(
                "Probability must be in [0, 1]".to_string(),
            ));
        }

        if !p.is_finite() {
            return Err(DistributionError::InvalidParameter(
                "Probability must be finite".to_string(),
            ));
        }

        Ok(Self { p })
    }

    /// Returns the probability of success.
    #[must_use]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl Distribution for Bernoulli {
    type Value = f64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Value {
        let dist = RandBernoulli::new(self.p).expect("Valid p already checked");
        if dist.sample(rng) { 1.0 } else { 0.0 }
    }

    fn log_prob(&self, value: &Self::Value) -> f64 {
        if (*value - 1.0).abs() < f64::EPSILON {
            self.p.ln()
        } else if (*value - 0.0).abs() < f64::EPSILON {
            (1.0 - self.p).ln()
        } else {
            f64::NEG_INFINITY
        }
    }

    fn dist_type(&self) -> &'static str {
        "bernoulli"
    }

    fn params(&self) -> Vec<f64> {
        vec![self.p]
    }
}

/// Categorical distribution over discrete outcomes.
///
/// # Examples
///
/// ```
/// use aleator::distributions::{Distribution, Categorical};
/// use rand::thread_rng;
///
/// let dist = Categorical::new(vec![0.3, 0.5, 0.2]).unwrap();
/// let mut rng = thread_rng();
/// let sample = dist.sample(&mut rng);
/// assert!((0.0..3.0).contains(&sample));
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Categorical {
    probs: Vec<f64>,
    log_probs: Vec<f64>,
}

impl Categorical {
    /// Creates a new categorical distribution.
    ///
    /// The probabilities are automatically normalized to sum to 1.
    ///
    /// # Errors
    ///
    /// Returns an error if probabilities are empty, all zero, or contain invalid values.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::distributions::Categorical;
    ///
    /// let dist = Categorical::new(vec![1.0, 2.0, 1.0]).unwrap();
    /// // Probabilities are normalized to [0.25, 0.5, 0.25]
    /// ```
    #[allow(clippy::needless_pass_by_value)]
    pub fn new(probs: Vec<f64>) -> Result<Self, DistributionError> {
        if probs.is_empty() {
            return Err(DistributionError::InvalidParameter(
                "Probabilities cannot be empty".to_string(),
            ));
        }

        if probs.iter().any(|&p| p < 0.0 || !p.is_finite()) {
            return Err(DistributionError::InvalidParameter(
                "Probabilities must be non-negative and finite".to_string(),
            ));
        }

        let sum: f64 = probs.iter().sum();
        if sum == 0.0 {
            return Err(DistributionError::InvalidParameter(
                "Probabilities cannot all be zero".to_string(),
            ));
        }

        // Normalize probabilities
        let normalized: Vec<f64> = probs.iter().map(|&p| p / sum).collect();
        let log_probs: Vec<f64> = normalized.iter().map(|&p| p.ln()).collect();

        Ok(Self {
            probs: normalized,
            log_probs,
        })
    }

    /// Returns the normalized probabilities.
    #[must_use]
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }

    /// Returns the number of categories.
    #[must_use]
    pub const fn num_categories(&self) -> usize {
        self.probs.len()
    }
}

impl Distribution for Categorical {
    type Value = f64;

    #[allow(clippy::cast_precision_loss)]
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Value {
        let u: f64 = rng.random();
        let mut cumsum = 0.0;

        for (i, &p) in self.probs.iter().enumerate() {
            cumsum += p;
            if u < cumsum {
                return i as f64;
            }
        }

        // Should not reach here due to normalization, but handle rounding errors
        #[allow(clippy::arithmetic_side_effects, clippy::cast_precision_loss)]
        let result = (self.probs.len() - 1) as f64;
        result
    }

    fn log_prob(&self, value: &Self::Value) -> f64 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let index = *value as usize;
        if index < self.log_probs.len() && *value >= 0.0 && value.fract() == 0.0 {
            #[allow(clippy::indexing_slicing)]
            let result = self.log_probs[index];
            result
        } else {
            f64::NEG_INFINITY
        }
    }

    fn dist_type(&self) -> &'static str {
        "categorical"
    }

    fn params(&self) -> Vec<f64> {
        self.probs.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::rng;

    #[test]
    fn test_bernoulli_distribution() {
        let dist = Bernoulli::new(0.7).unwrap();
        let mut rng = rng();

        // Test sampling
        let mut successes = 0;
        let n_samples = 10000;
        for _ in 0..n_samples {
            #[allow(clippy::float_cmp)]
            if dist.sample(&mut rng) == 1.0 {
                successes += 1;
            }
        }
        let empirical_p = f64::from(successes) / f64::from(n_samples);
        assert_relative_eq!(empirical_p, 0.7, epsilon = 0.02);

        // Test log probability
        assert_relative_eq!(dist.log_prob(&1.0), 0.7_f64.ln());
        assert_relative_eq!(dist.log_prob(&0.0), 0.3_f64.ln());
        assert!(dist.log_prob(&0.5).is_infinite() && dist.log_prob(&0.5).is_sign_negative());
    }

    #[test]
    fn test_bernoulli_validation() {
        assert!(Bernoulli::new(-0.1).is_err());
        assert!(Bernoulli::new(1.1).is_err());
        assert!(Bernoulli::new(f64::NAN).is_err());
    }

    #[test]
    fn test_categorical_distribution() {
        let dist = Categorical::new(vec![1.0, 2.0, 1.0]).unwrap();
        let mut rng = rng();

        // Check normalization
        let probs = dist.probs();
        #[allow(clippy::indexing_slicing)]
        {
            assert_relative_eq!(probs[0], 0.25);
            assert_relative_eq!(probs[1], 0.5);
            assert_relative_eq!(probs[2], 0.25);
        }

        // Test sampling
        let mut counts = [0; 3];
        let n_samples = 10000;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        for _ in 0..n_samples {
            let sample = dist.sample(&mut rng) as usize;
            if sample < counts.len() {
                #[allow(clippy::indexing_slicing)]
                {
                    counts[sample] += 1;
                }
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let empirical_probs: Vec<f64> = counts.iter().map(|&c| f64::from(c) / f64::from(n_samples)).collect();

        for (emp, expected) in empirical_probs.iter().zip(dist.probs()) {
            assert_relative_eq!(emp, expected, epsilon = 0.02);
        }

        // Test log probability
        assert_relative_eq!(dist.log_prob(&0.0), 0.25_f64.ln());
        assert_relative_eq!(dist.log_prob(&1.0), 0.5_f64.ln());
        assert!(dist.log_prob(&3.0).is_infinite() && dist.log_prob(&3.0).is_sign_negative());
        assert!(dist.log_prob(&-1.0).is_infinite() && dist.log_prob(&-1.0).is_sign_negative());
    }

    #[test]
    fn test_categorical_validation() {
        assert!(Categorical::new(vec![]).is_err());
        assert!(Categorical::new(vec![0.0, 0.0]).is_err());
        assert!(Categorical::new(vec![-1.0, 1.0]).is_err());
        assert!(Categorical::new(vec![1.0, f64::INFINITY]).is_err());
    }
}
