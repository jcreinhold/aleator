//! Discrete probability distributions.

use crate::backend::ComputationBackend;
use crate::distributions::Distribution;
use crate::types::Probability;
use rand::Rng;
use rand::distr::weighted::WeightedIndex;
use rand_distr::Bernoulli as RandBernoulli;
use thiserror::Error;

/// Errors that can occur when creating discrete distributions.
#[derive(Debug, Error)]
pub enum DiscreteError {
    /// No probabilities provided for categorical distribution
    #[error("Categorical distribution requires at least one probability")]
    EmptyProbabilities,

    /// Probabilities don't sum to 1
    #[error("Probabilities must sum to 1.0, got sum: {0}")]
    InvalidProbabilitySum(f64),
}

/// Bernoulli distribution (binary outcomes).
///
/// Models yes/no events with fixed probability.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::discrete::Bernoulli;
/// use aleator_core::distributions::Distribution;
/// use aleator_core::types::Probability;
/// use aleator_core::backend::NativeBackend;
/// use rand::rng;
///
/// // 30% chance of success
/// let p = Probability::<NativeBackend>::from_f64(0.3).unwrap();
/// let bernoulli = Bernoulli::new(p);
///
/// let mut rng = rng();
/// let outcome = bernoulli.sample(&mut rng);
/// // Returns 1.0 with probability 0.3, 0.0 with probability 0.7
/// ```
#[derive(Debug, Clone)]
pub struct Bernoulli<B: ComputationBackend = crate::backend::NativeBackend> {
    p: Probability<B>,
}

impl<B: ComputationBackend> Bernoulli<B> {
    /// Create a new Bernoulli distribution.
    #[must_use]
    pub const fn new(p: Probability<B>) -> Self {
        Self { p }
    }

    /// Create a fair coin flip (p = 0.5).
    ///
    /// # Panics
    ///
    /// This function should never panic as 0.5 is always a valid probability.
    #[must_use]
    pub fn fair_coin() -> Self {
        // 0.5 is always a valid probability, so this is safe
        let p = Probability::from_f64(0.5).expect("0.5 is always a valid probability");
        Self { p }
    }

    /// Get the probability parameter.
    #[must_use]
    pub const fn p(&self) -> &Probability<B> {
        &self.p
    }
}

impl<B: ComputationBackend> Distribution<B> for Bernoulli<B> {
    /// Sample from the Bernoulli distribution.
    ///
    /// # Panics
    ///
    /// This should never panic as the Probability type guarantees valid values.
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar {
        // Since p is a Probability type, it's guaranteed to be in [0, 1]
        // RandBernoulli::new only fails if p is not in [0, 1], so this is safe
        let dist = RandBernoulli::new(self.p.to_f64()).expect("Probability type guarantees value in [0, 1]");
        if rng.sample(dist) {
            B::from_f64(1.0)
        } else {
            B::from_f64(0.0)
        }
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        let value_f64 = B::to_f64(value);

        if (value_f64 - 1.0).abs() < f64::EPSILON {
            B::log(self.p.value())
        } else if value_f64.abs() < f64::EPSILON {
            B::log(self.p.complement().value())
        } else {
            B::from_f64(f64::NEG_INFINITY)
        }
    }
}

/// Categorical distribution (discrete outcomes with probabilities).
///
/// Models selection from a finite set of options.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::discrete::Categorical;
/// use aleator_core::distributions::Distribution;
/// use aleator_core::types::Probability;
/// use aleator_core::backend::NativeBackend;
/// use rand::rng;
///
/// // Three outcomes with probabilities [0.5, 0.3, 0.2]
/// let probs = vec![
///     Probability::<NativeBackend>::from_f64(0.5).unwrap(),
///     Probability::<NativeBackend>::from_f64(0.3).unwrap(),
///     Probability::<NativeBackend>::from_f64(0.2).unwrap(),
/// ];
/// let categorical = Categorical::new(probs).unwrap();
///
/// let mut rng = rng();
/// let outcome = categorical.sample(&mut rng);
/// // Returns 0.0, 1.0, or 2.0 based on probabilities
/// ```
#[derive(Debug, Clone)]
pub struct Categorical<B: ComputationBackend = crate::backend::NativeBackend> {
    probabilities: Vec<Probability<B>>,
    /// Precomputed log probabilities for efficiency
    log_probs: Vec<B::Scalar>,
}

impl<B: ComputationBackend> Categorical<B> {
    /// Create a new categorical distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The probability vector is empty
    /// - Probabilities don't sum to approximately 1.0
    pub fn new(probabilities: Vec<Probability<B>>) -> Result<Self, DiscreteError> {
        if probabilities.is_empty() {
            return Err(DiscreteError::EmptyProbabilities);
        }

        // Check sum
        let sum: f64 = probabilities.iter().map(Probability::to_f64).sum();
        if (sum - 1.0).abs() > 1e-6 {
            return Err(DiscreteError::InvalidProbabilitySum(sum));
        }

        // Precompute log probabilities
        let log_probs: Vec<_> = probabilities.iter().map(|p| B::log(p.value())).collect();

        Ok(Self {
            probabilities,
            log_probs,
        })
    }

    /// Create a uniform categorical distribution over n outcomes.
    ///
    /// # Errors
    ///
    /// Returns `DiscreteError::EmptyProbabilities` if `n` is 0.
    ///
    /// # Panics
    ///
    /// This function should never panic as 1/n is always a valid probability for n >= 1.
    pub fn uniform(n: usize) -> Result<Self, DiscreteError> {
        if n == 0 {
            return Err(DiscreteError::EmptyProbabilities);
        }

        #[allow(clippy::cast_precision_loss)]
        let p = 1.0 / n as f64;
        // For n >= 1, p will be in (0, 1], so this is always valid
        let prob = Probability::from_f64(p).expect("Uniform probability 1/n is always valid for n >= 1");
        let probabilities = vec![prob; n];

        Self::new(probabilities)
    }

    /// Get the number of categories.
    #[must_use]
    pub const fn num_categories(&self) -> usize {
        self.probabilities.len()
    }

    /// Get the probability parameters.
    #[must_use]
    pub fn probabilities(&self) -> &[Probability<B>] {
        &self.probabilities
    }
}

impl<B: ComputationBackend> Distribution<B> for Categorical<B> {
    /// Sample from the Categorical distribution.
    ///
    /// # Panics
    ///
    /// This should never panic as the constructor ensures non-empty valid probabilities.
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar {
        let weights: Vec<f64> = self.probabilities.iter().map(Probability::to_f64).collect();
        // WeightedIndex::new only fails if weights are empty or all zero
        // We ensure probabilities is non-empty in new() and all are valid probabilities
        let dist = WeightedIndex::new(&weights).expect("Categorical guarantees non-empty probabilities that sum to 1");
        #[allow(clippy::cast_precision_loss)]
        let idx = rng.sample(dist) as f64;
        B::from_f64(idx)
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        let value_f64 = B::to_f64(value);

        // Check if value is a valid non-negative integer
        if value_f64 < 0.0 || value_f64.is_nan() {
            return B::from_f64(f64::NEG_INFINITY);
        }

        let rounded = value_f64.round();
        // Check if value is close enough to an integer
        if (value_f64 - rounded).abs() > 1e-10 {
            return B::from_f64(f64::NEG_INFINITY);
        }

        // Safe conversion and bounds check
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let index = rounded as usize;

        // Safe indexing with Option
        self.log_probs
            .get(index)
            .cloned()
            .unwrap_or_else(|| B::from_f64(f64::NEG_INFINITY))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::NativeBackend;
    use approx::assert_relative_eq;

    #[test]
    fn test_bernoulli_distribution() {
        let p = Probability::from_f64(0.3).unwrap();
        let bernoulli = Bernoulli::<NativeBackend>::new(p);

        // Test log probabilities
        let log_p_success = bernoulli.log_prob(&NativeBackend::from_f64(1.0));
        assert_relative_eq!(NativeBackend::to_f64(&log_p_success), 0.3_f64.ln(), epsilon = 1e-10);

        let log_p_failure = bernoulli.log_prob(&NativeBackend::from_f64(0.0));
        assert_relative_eq!(NativeBackend::to_f64(&log_p_failure), 0.7_f64.ln(), epsilon = 1e-10);

        // Test invalid value
        let log_p_invalid = bernoulli.log_prob(&NativeBackend::from_f64(0.5));
        assert!(NativeBackend::to_f64(&log_p_invalid).is_infinite() && NativeBackend::to_f64(&log_p_invalid) < 0.0);
    }

    #[test]
    fn test_fair_coin() {
        let coin = Bernoulli::<NativeBackend>::fair_coin();

        let log_p = coin.log_prob(&NativeBackend::from_f64(1.0));
        assert_relative_eq!(NativeBackend::to_f64(&log_p), 0.5_f64.ln(), epsilon = 1e-10);
    }

    #[test]
    fn test_categorical_distribution() {
        let probs = vec![
            Probability::<NativeBackend>::from_f64(0.5).unwrap(),
            Probability::<NativeBackend>::from_f64(0.3).unwrap(),
            Probability::<NativeBackend>::from_f64(0.2).unwrap(),
        ];
        let categorical = Categorical::<NativeBackend>::new(probs).unwrap();

        // Test log probabilities
        let log_p0 = categorical.log_prob(&NativeBackend::from_f64(0.0));
        assert_relative_eq!(NativeBackend::to_f64(&log_p0), 0.5_f64.ln(), epsilon = 1e-10);

        let log_p1 = categorical.log_prob(&NativeBackend::from_f64(1.0));
        assert_relative_eq!(NativeBackend::to_f64(&log_p1), 0.3_f64.ln(), epsilon = 1e-10);

        let log_p2 = categorical.log_prob(&NativeBackend::from_f64(2.0));
        assert_relative_eq!(NativeBackend::to_f64(&log_p2), 0.2_f64.ln(), epsilon = 1e-10);

        // Test out of bounds
        let log_p_invalid = categorical.log_prob(&NativeBackend::from_f64(3.0));
        assert!(NativeBackend::to_f64(&log_p_invalid).is_infinite() && NativeBackend::to_f64(&log_p_invalid) < 0.0);
    }

    #[test]
    fn test_categorical_errors() {
        // Empty probabilities
        let empty: Vec<Probability<NativeBackend>> = vec![];
        assert!(matches!(
            Categorical::new(empty),
            Err(DiscreteError::EmptyProbabilities)
        ));

        // Probabilities don't sum to 1
        let bad_probs = vec![
            Probability::<NativeBackend>::from_f64(0.5).unwrap(),
            Probability::<NativeBackend>::from_f64(0.4).unwrap(),
        ];
        assert!(matches!(
            Categorical::new(bad_probs),
            Err(DiscreteError::InvalidProbabilitySum(_))
        ));
    }

    #[test]
    fn test_uniform_categorical() {
        let uniform = Categorical::<NativeBackend>::uniform(4).unwrap();
        assert_eq!(uniform.num_categories(), 4);

        // All log probabilities should be log(0.25)
        for i in 0..4 {
            let log_p = uniform.log_prob(&NativeBackend::from_f64(f64::from(i)));
            assert_relative_eq!(NativeBackend::to_f64(&log_p), 0.25_f64.ln(), epsilon = 1e-10);
        }
    }

    #[test]
    fn test_sampling() {
        let mut rng = rand::rng();

        // Test Bernoulli sampling
        let bernoulli = Bernoulli::<NativeBackend>::new(Probability::from_f64(0.7).unwrap());
        for _ in 0..100 {
            let sample = NativeBackend::to_f64(&bernoulli.sample(&mut rng));
            assert!(sample.abs() < f64::EPSILON || (sample - 1.0).abs() < f64::EPSILON);
        }

        // Test Categorical sampling
        let probs = vec![
            Probability::<NativeBackend>::from_f64(0.4).unwrap(),
            Probability::<NativeBackend>::from_f64(0.6).unwrap(),
        ];
        let categorical = Categorical::<NativeBackend>::new(probs).unwrap();
        for _ in 0..100 {
            let sample = NativeBackend::to_f64(&categorical.sample(&mut rng));
            assert!(sample.abs() < f64::EPSILON || (sample - 1.0).abs() < f64::EPSILON);
        }
    }
}
