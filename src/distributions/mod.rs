//! Statistical distributions for probabilistic programming.
//!
//! This module provides traits and implementations for probability distributions
//! used in probabilistic programs.

mod continuous;
mod discrete;

pub use continuous::{Normal, Uniform};
pub use discrete::{Bernoulli, Categorical};

use rand::Rng;
use serde::{Deserialize, Serialize};

/// Trait for probability distributions.
///
/// All distributions must support sampling and computing log probabilities.
pub trait Distribution: Send + Sync {
    /// The type of values this distribution produces.
    type Value: Clone + Send + Sync;

    /// Samples a value from the distribution.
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
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Value;

    /// Computes the log probability of a value under this distribution.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator::distributions::{Distribution, Normal};
    ///
    /// let dist = Normal::new(0.0, 1.0).unwrap();
    /// let log_prob = dist.log_prob(&0.0);
    /// assert!(log_prob < 0.0); // Log of probability is negative
    /// ```
    fn log_prob(&self, value: &Self::Value) -> f64;

    /// Returns a string identifying the distribution type.
    fn dist_type(&self) -> &'static str;

    /// Returns the parameters of the distribution as a vector.
    fn params(&self) -> Vec<f64>;
}

/// Error type for distribution operations.
#[derive(Debug, Clone, thiserror::Error, Serialize, Deserialize)]
pub enum DistributionError {
    /// Invalid parameter value.
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    /// Invalid value for distribution.
    #[error("Invalid value: {0}")]
    InvalidValue(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::thread_rng;

    #[test]
    fn test_distribution_trait() {
        let dist = Normal::new(0.0, 1.0).unwrap();
        let mut rng = thread_rng();

        let sample = dist.sample(&mut rng);
        let log_prob = dist.log_prob(&sample);

        assert!(log_prob.is_finite());
        assert_eq!(dist.dist_type(), "normal");
        assert_eq!(dist.params(), vec![0.0, 1.0]);
    }
}
