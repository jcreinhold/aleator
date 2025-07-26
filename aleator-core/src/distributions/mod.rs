//! Probability distributions for Aleator using the new unified backend.
//!
//! This module provides a comprehensive set of probability distributions
//! that use the new `ComputeBackend` trait with unified tensor operations.
//!
//! # Design Philosophy
//!
//! All distributions work with tensors internally, where scalars are
//! represented as 0D tensors. This provides a clean, unified API that
//! naturally supports broadcasting and gradient computation.
//!
//! # Examples
//!
//! Basic usage with the new backend:
//!
//! ```rust
//! use aleator_core::distributions::{Distribution, normal, uniform, gamma};
//! use aleator_core::backend::{NativeBackend, TensorOps};
//! use aleator_core::rng::thread_rng;
//!
//! let backend = NativeBackend::<f64>::new();
//! let mut rng = thread_rng();
//!
//! // Response time modeling
//! let response_time = normal(&backend, 100.0, 20.0);
//! let sample = response_time.sample(&mut rng);
//! println!("Response time: {:.2}ms", sample.as_scalar());
//!
//! // Load balancer weight selection
//! let weight = uniform(&backend, 0.0, 1.0);
//! let _w = weight.sample(&mut rng);
//!
//! // Request rate modeling (events per second)
//! let request_rate = gamma(&backend, 2.0, 0.5);
//! let _rate = request_rate.sample(&mut rng);
//! ```

use crate::backend::ComputeBackend;

/// Information about a distribution for tracing and transforms.
#[derive(Debug, Clone)]
pub struct DistributionInfo {
    /// Type name of the distribution (e.g., "Normal", "Beta").
    pub type_name: String,
    /// Parameters of the distribution as f64 values.
    pub parameters: Vec<f64>,
}

impl DistributionInfo {
    /// Creates new distribution info.
    pub fn new(type_name: impl Into<String>, parameters: Vec<f64>) -> Self {
        Self {
            type_name: type_name.into(),
            parameters,
        }
    }
}

pub mod continuous;
pub mod discrete;
pub mod factory;

// Export all distributions
pub use continuous::{Beta, Gamma, Normal, Uniform};
pub use discrete::{Bernoulli, Categorical};
pub use factory::*;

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

/// Trait for probability distributions using the unified backend.
///
/// This trait defines the core interface that all probability distributions
/// must implement. It uses the new `ComputeBackend` trait where everything
/// is a tensor (scalars are 0D tensors).
///
/// # Type Parameters
///
/// - `B`: The computation backend (must implement `ComputeBackend`)
///
/// # Examples
///
/// Using distributions:
///
/// ```rust
/// use aleator_core::distributions::{Distribution, normal};
/// use aleator_core::backend::{NativeBackend, TensorOps};
/// use aleator_core::rng::thread_rng;
///
/// let backend = NativeBackend::<f64>::new();
/// let dist = normal(&backend, 0.0, 1.0);
///
/// let mut rng = thread_rng();
/// let sample = dist.sample(&mut rng);
/// println!("Sampled: {}", sample.as_scalar());
///
/// let log_p = dist.log_prob(&sample);
/// println!("Log probability: {}", log_p.as_scalar());
/// ```
pub trait Distribution<B: ComputeBackend>: Send + Sync {
    /// Sample a value from this distribution.
    ///
    /// Returns a 0D tensor (scalar).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::distributions::{Distribution, normal};
    /// use aleator_core::backend::NativeBackend;
    /// use aleator_core::rng::thread_rng;
    ///
    /// let backend = NativeBackend::<f64>::new();
    /// let dist = normal(&backend, 0.0, 1.0);
    /// let mut rng = thread_rng();
    /// let sample = dist.sample(&mut rng);
    /// ```
    fn sample(&self, rng: &mut fastrand::Rng) -> B::Tensor;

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
    /// ```rust
    /// use aleator_core::distributions::{Distribution, normal};
    /// use aleator_core::backend::{NativeBackend, TensorOps};
    ///
    /// let backend = NativeBackend::<f64>::new();
    /// let dist = normal(&backend, 0.0, 1.0);
    /// let value = backend.scalar(0.0);
    /// let log_p = dist.log_prob(&value);
    ///
    /// // At mean, standard normal has log(1/√(2π)) ≈ -0.9189
    /// assert!((log_p.as_scalar() - (-0.9189385332046727)).abs() < 1e-10);
    /// ```
    fn log_prob(&self, value: &B::Tensor) -> B::Tensor;

    /// Get distribution information for tracing and transforms.
    ///
    /// Returns the distribution type name and parameters.
    fn dist_info(&self) -> DistributionInfo;

    /// Sample multiple values from this distribution.
    ///
    /// Default implementation calls `sample` repeatedly.
    /// Distributions may override for better performance.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::distributions::{Distribution, normal};
    /// use aleator_core::backend::NativeBackend;
    /// use aleator_core::rng::thread_rng;
    ///
    /// let backend = NativeBackend::<f64>::new();
    /// let dist = normal(&backend, 0.0, 1.0);
    /// let mut rng = thread_rng();
    /// let samples = dist.sample_n(&mut rng, 1000);
    /// assert_eq!(samples.len(), 1000);
    /// ```
    fn sample_n(&self, rng: &mut fastrand::Rng, n: usize) -> Vec<B::Tensor> {
        (0..n).map(|_| self.sample(rng)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{TensorOps, native::NativeBackend};
    use crate::sampling::new_rng;

    #[test]
    fn test_distribution_trait() {
        let backend = NativeBackend::<f64>::new();
        let dist = normal(&backend, 0.0, 1.0);
        let mut rng = new_rng();

        // Test single sample
        let sample = dist.sample(&mut rng);
        assert!(sample.is_scalar());

        // Test log_prob
        let log_p = dist.log_prob(&sample);
        assert!(log_p.is_scalar());
        assert!(log_p.as_scalar() <= 0.0); // Log probability should be <= 0

        // Test sample_n
        let samples = dist.sample_n(&mut rng, 10);
        assert_eq!(samples.len(), 10);
        for s in &samples {
            assert!(s.is_scalar());
        }
    }
}
