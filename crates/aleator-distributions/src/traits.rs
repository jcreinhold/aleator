//! Core distribution traits for aleator-distributions.
//!
//! This module defines the fundamental traits that all probability distributions
//! must implement. Using `fastrand::Rng` directly for performance.

use crate::error::DistributionError;
use crate::info::DistributionInfo;
use crate::params::DistributionParams;

/// Base trait for all probability distributions.
///
/// This trait defines the minimal interface that all distributions must implement.
/// It works directly with `fastrand::Rng` for maximum performance.
pub trait Distribution: Send + Sync {
    type Value;
    type Params: Copy + Send + Sync + DistributionParams;

    /// Sample a value from this distribution.
    ///
    /// Returns an f64 value directly with no tensor overhead.
    fn sample(&self, rng: &mut fastrand::Rng) -> Self::Value;

    /// Compute the log probability density/mass at the given value.
    ///
    /// For continuous distributions, this is log(PDF).
    /// For discrete distributions, this is log(PMF).
    fn log_prob(&self, value: Self::Value) -> Self::Value;

    /// Get information about this distribution for tracing and transforms.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution parameters are invalid or cannot be represented.
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError>;

    /// Get the type name of this distribution.
    ///
    /// Returns a compile-time constant string, eliminating allocation overhead.
    fn type_name(&self) -> &'static str;

    /// Sample multiple values from this distribution.
    ///
    /// Default implementation calls `sample` repeatedly.
    /// Distributions may override for better performance.
    fn sample_n(&self, rng: &mut fastrand::Rng, n: usize) -> Vec<Self::Value> {
        (0..n).map(|_| self.sample(rng)).collect()
    }
}

/// Trait for discrete distributions with finite support.
///
/// This trait extends the base `Distribution` trait with methods specific to
/// discrete distributions, enabling advanced inference techniques.
pub trait DiscreteDistribution: Distribution {
    /// Returns all possible values this distribution can produce.
    ///
    /// Values should be returned in ascending order for consistency.
    fn support(&self) -> Vec<Self::Value>;

    /// Returns the number of possible values.
    ///
    /// Default implementation uses `support().len()` but distributions
    /// may override for efficiency.
    fn support_size(&self) -> usize {
        self.support().len()
    }

    /// Checks if support is small enough for exact inference methods.
    ///
    /// Returns true if the support size is ≤ 10. This threshold balances
    /// computational cost with the benefits of exact methods.
    fn has_tractable_support(&self) -> bool {
        self.support_size() <= 10
    }
}
