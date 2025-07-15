//! Probability distributions for Aleator.
//!
//! This module provides a comprehensive set of probability distributions
//! that are generic over computation backends, enabling future autodiff
//! integration while keeping the current API simple.
//!
//! # Examples
//!
//! Basic usage with the default backend:
//!
//! ```
//! use aleator_core::distributions::{Distribution, normal, uniform, gamma};
//! use rand::rng;
//!
//! let mut rng = rng();
//!
//! // Response time modeling
//! let response_time = normal(100.0, 20.0);
//! let sample = response_time.sample(&mut rng);
//!
//! // Load balancer weight selection
//! let weight = uniform(0.0, 1.0);
//!
//! // Request rate modeling (events per second)
//! let request_rate = gamma(2.0, 0.5);
//! ```

use crate::backend::ComputationBackend;
use rand::Rng;

pub mod continuous;
pub mod discrete;
pub mod factory;
pub mod try_factory;

#[cfg(test)]
mod proptest;

pub use continuous::{Beta, Gamma, Normal, Uniform};
pub use discrete::{Bernoulli, Categorical};
pub use factory::*;
pub use try_factory::{
    FactoryError, try_bernoulli, try_beta, try_categorical, try_exponential, try_gamma, try_normal, try_uniform,
};

/// Error type for distribution operations.
#[derive(Debug, Clone, thiserror::Error)]
pub enum DistributionError {
    /// Invalid parameter value.
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    /// Invalid value for distribution.
    #[error("Invalid value: {0}")]
    InvalidValue(String),
}

/// Trait for probability distributions.
///
/// This trait defines the core interface that all probability distributions
/// must implement. It is generic over computation backends to support
/// future autodiff integration.
///
/// # Type Parameters
///
/// - `B`: The computation backend to use (defaults to `SimpleBackend`)
///
/// # Examples
///
/// Implementing a custom distribution:
///
/// ```
/// use aleator_core::distributions::Distribution;
/// use aleator_core::backend::{ComputationBackend, SimpleBackend};
/// use rand::Rng;
///
/// struct Exponential<B: ComputationBackend = SimpleBackend> {
///     rate: B::Scalar,
/// }
///
/// impl<B: ComputationBackend> Distribution<B> for Exponential<B> {
///     fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar {
///         let u: f64 = rng.random();
///         B::div(B::neg(B::log(B::from_f64(u))), self.rate)
///     }
///
///     fn log_prob(&self, value: B::Scalar) -> B::Scalar {
///         let rate_f64 = B::to_f64(self.rate);
///         let value_f64 = B::to_f64(value);
///
///         if value_f64 < 0.0 {
///             B::from_f64(f64::NEG_INFINITY)
///         } else {
///             B::sub(
///                 B::log(self.rate),
///                 B::mul(self.rate, value)
///             )
///         }
///     }
/// }
/// ```
pub trait Distribution<B: ComputationBackend = crate::backend::SimpleBackend>: Send + Sync {
    /// Sample a value from this distribution.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator_core::distributions::{Distribution, normal};
    /// use rand::rng;
    ///
    /// let dist = normal(0.0, 1.0);
    /// let mut rng = rng();
    /// let sample = dist.sample(&mut rng);
    /// ```
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar;

    /// Compute the log probability density/mass at the given value.
    ///
    /// For continuous distributions, this is log(PDF).
    /// For discrete distributions, this is log(PMF).
    ///
    /// # Numerical Stability
    ///
    /// Returns log probabilities to avoid underflow. May return
    /// negative infinity for zero probability events.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator_core::distributions::{Distribution, normal};
    /// use aleator_core::backend::{SimpleBackend, ComputationBackend};
    /// use approx::assert_relative_eq;
    ///
    /// let dist = normal(0.0, 1.0);
    /// let log_p = dist.log_prob(SimpleBackend::from_f64(0.0));
    ///
    /// // At mean, standard normal has log(1/√(2π)) ≈ -0.9189
    /// assert_relative_eq!(
    ///     SimpleBackend::to_f64(log_p),
    ///     -0.9189385332046727,
    ///     epsilon = 1e-10
    /// );
    /// ```
    fn log_prob(&self, value: B::Scalar) -> B::Scalar;

    /// Sample multiple values from this distribution.
    ///
    /// Default implementation calls `sample` repeatedly.
    /// Distributions may override for better performance.
    ///
    /// # Examples
    ///
    /// ```
    /// use aleator_core::distributions::{Distribution, normal};
    /// use aleator_core::backend::SimpleBackend;
    /// use rand::rng;
    ///
    /// let dist = normal(0.0, 1.0);
    /// let mut rng = rng();
    /// let samples = dist.sample_n(&mut rng, 1000);
    /// // For SimpleBackend, Vector is Vec<f64>
    /// assert_eq!(samples.len(), 1000);
    /// ```
    fn sample_n<R: Rng>(&self, rng: &mut R, n: usize) -> Vec<B::Scalar> {
        let mut samples = Vec::with_capacity(n);
        for _ in 0..n {
            samples.push(self.sample(rng));
        }
        samples
    }
}
