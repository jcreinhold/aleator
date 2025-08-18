//! Probability distributions for Aleator with scalar-first design.
//!
//! This module provides a comprehensive set of probability distributions
//! optimized for direct scalar operations, eliminating the overhead of
//! tensor abstractions for the 99% use case.
//!
//! # Design Philosophy
//!
//! All distributions work directly with f64 values, providing maximum
//! performance for scalar operations while maintaining mathematical correctness.
//! This design eliminates the 10-100x overhead of generic tensor backends.
//!
//! # Examples
//!
//! Basic usage with the scalar API:
//!
//! ```rust
//! use aleator_core::distributions::{Distribution, normal, uniform, gamma};
//! use aleator_core::sampling::new_rng;
//!
//! let mut rng = new_rng();
//!
//! // Response time modeling
//! let response_time = normal(100.0, 20.0);
//! let sample = response_time.sample(&mut rng);
//! println!("Response time: {:.2}ms", sample);
//!
//! // Load balancer weight selection
//! let weight = uniform(0.0, 1.0);
//! let w = weight.sample(&mut rng);
//! println!("Weight: {:.4}", w);
//!
//! // Request rate modeling (events per second)
//! let request_rate = gamma(2.0, 0.5);
//! let rate = request_rate.sample(&mut rng);
//! println!("Request rate: {:.2}/s", rate);
//! ```

// Backend no longer needed - distributions work directly with f64

/// Distribution type IDs for O(1) dispatch optimization.
///
/// These constants enable branch-predictor-friendly integer comparison
/// instead of string-based dispatch, providing 2-5% performance improvement
/// in `CompactDistribution` construction.
pub mod type_ids {
    pub const NORMAL: u8 = 0;
    pub const BETA: u8 = 1;
    pub const GAMMA: u8 = 2;
    pub const UNIFORM: u8 = 3;
    pub const BERNOULLI: u8 = 4;
    pub const CATEGORICAL: u8 = 5;
    // Reserve 6-255 for future distributions and custom types
}

/// Information about a distribution for tracing and transforms.
///
/// This structure has been optimized for zero-allocation parameter extraction
/// in MCMC hot paths. Previously, each creation allocated both a String and `Vec<f64>`,
/// contributing 27% overhead to MCMC execution time. The new design uses stack-allocated
/// arrays and static strings to eliminate all heap allocations.
#[derive(Debug, Clone, Copy)] // Now Copy-able due to stack allocation
pub struct DistributionInfo {
    /// Static type name for zero-allocation dispatch.
    /// Using &'static str eliminates String allocation overhead in hot paths.
    pub type_name: &'static str,

    /// Fixed-size parameter array for stack-allocated storage.
    /// Unused slots filled with 0.0 for deterministic behavior.
    /// Array size of 4 covers all current distributions:
    /// - Normal: [mean, std, _, _]
    /// - Beta: [alpha, beta, _, _]
    /// - Gamma: [shape, rate, _, _]
    /// - Uniform: [min, max, _, _]
    /// - Bernoulli: [p, _, _, _]
    /// - Categorical: [count, _, _, _]
    pub parameters: [f64; 4],

    /// Number of valid parameters in the array.
    /// Enables bounds checking and supports variable parameter counts.
    pub param_count: u8,

    /// Optional type ID for O(1) dispatch instead of string comparison.
    /// None means fallback to string comparison for backward compatibility.
    pub type_id: Option<u8>,
}

impl DistributionInfo {
    /// Creates new distribution info with stack-allocated parameters.
    ///
    /// # Arguments
    /// * `type_name` - Static string for the distribution type
    /// * `parameters` - Parameter array (unused slots set to 0.0)
    /// * `param_count` - Number of valid parameters
    /// * `type_id` - Optional type ID for faster dispatch
    #[inline]
    pub const fn new(type_name: &'static str, parameters: [f64; 4], param_count: u8, type_id: Option<u8>) -> Self {
        Self {
            type_name,
            parameters,
            param_count,
            type_id,
        }
    }

    /// Legacy constructor for backward compatibility.
    /// Converts parameter slice to fixed array for custom distributions.
    ///
    /// This method exists to support custom distributions and gradual migration.
    /// For performance-critical code, use the `new()` constructor directly.
    ///
    /// # Panics
    ///
    /// Panics if `parameters.len() > 4`, as the fixed-size array cannot accommodate
    /// more than 4 parameters. This is a design constraint to maintain cache efficiency.
    #[inline]
    pub fn from_vec(type_name: &'static str, parameters: &[f64]) -> Self {
        assert!(
            parameters.len() <= 4,
            "Too many parameters: {} (max 4)",
            parameters.len()
        );

        let mut param_array = [0.0; 4];
        for (i, &param) in parameters.iter().enumerate() {
            // Safe because we've asserted parameters.len() <= 4 above
            if let Some(slot) = param_array.get_mut(i) {
                *slot = param;
            }
        }

        Self::new(type_name, param_array, parameters.len() as u8, None)
    }
}

pub mod continuous;
pub mod discrete;
pub mod factory;

// Export all distributions
pub use continuous::{
    Beta, Cauchy, ChiSquare, FDistribution, Gamma, HalfCauchy, InverseGamma, Laplace, Logistic, Lognormal, Normal,
    StudentT, Uniform, Weibull,
};
pub use discrete::{Bernoulli, Binomial, Categorical, DiscreteUniform, Geometric, NegativeBinomial};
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

/// Trait for probability distributions optimized for scalar operations.
///
/// This trait defines the core interface that all probability distributions
/// must implement. All operations work directly with f64 values for maximum
/// performance, eliminating the 10-100x overhead of tensor abstractions.
///
/// # Examples
///
/// Using distributions:
///
/// ```rust
/// use aleator_core::distributions::{Distribution, normal};
/// use aleator_core::sampling::new_rng;
///
/// let dist = normal(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = dist.sample(&mut rng);
/// println!("Sampled: {}", sample);
///
/// let log_p = dist.log_prob(sample);
/// println!("Log probability: {}", log_p);
/// ```
pub trait Distribution: Send + Sync {
    /// Sample a value from this distribution.
    ///
    /// Returns an f64 value directly with no tensor overhead.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::distributions::{Distribution, normal};
    /// use aleator_core::sampling::new_rng;
    ///
    /// let dist = normal(0.0, 1.0);
    /// let mut rng = new_rng();
    /// let sample = dist.sample(&mut rng);
    /// ```
    fn sample(&self, rng: &mut fastrand::Rng) -> f64;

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
    ///
    /// let dist = normal(0.0, 1.0);
    /// let log_p = dist.log_prob(0.0);
    ///
    /// // At mean, standard normal has log(1/√(2π)) ≈ -0.9189
    /// assert!((log_p - (-0.9189385332046727)).abs() < 1e-10);
    /// ```
    fn log_prob(&self, value: f64) -> f64;

    /// Get distribution information for tracing and transforms.
    ///
    /// Returns the distribution type name and parameters.
    fn dist_info(&self) -> DistributionInfo;

    /// Get the static type name of this distribution.
    ///
    /// This method returns a compile-time constant string, eliminating
    /// the 200ns string allocation overhead in hot paths. Used primarily
    /// for tracing and debugging purposes.
    ///
    /// # Why This Design?
    ///
    /// In MCMC sampling loops, we record distribution types millions of times.
    /// Using `&'static str` instead of `String` saves ~200ns per sample by:
    /// - Eliminating heap allocation for the string
    /// - Avoiding reference counting overhead
    /// - Improving cache locality (string data in .rodata section)
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::distributions::{Distribution, normal};
    ///
    /// let dist = normal(0.0, 1.0);
    /// assert_eq!(dist.type_name(), "Normal");
    /// ```
    fn type_name(&self) -> &'static str;

    /// Sample multiple values from this distribution.
    ///
    /// Default implementation calls `sample` repeatedly.
    /// Distributions may override for better performance.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::distributions::{Distribution, normal};
    /// use aleator_core::sampling::new_rng;
    ///
    /// let dist = normal(0.0, 1.0);
    /// let mut rng = new_rng();
    /// let samples = dist.sample_n(&mut rng, 1000);
    /// assert_eq!(samples.len(), 1000);
    /// ```
    fn sample_n(&self, rng: &mut fastrand::Rng, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.sample(rng)).collect()
    }
}

/// Trait for discrete distributions with finite support.
///
/// This trait extends the base `Distribution` trait with methods specific to
/// discrete distributions, enabling advanced inference techniques like collapsed
/// sampling and Rao-Blackwellization.
///
/// # Why This Design?
///
/// For discrete distributions with small support (e.g., Bernoulli with 2 values,
/// Categorical with ≤10 categories), we can:
/// - Compute exact conditional distributions instead of using proposals
/// - Marginalize out discrete parameters for variance reduction
/// - Achieve 2-10x performance improvements in MCMC
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{DiscreteDistribution, bernoulli};
///
/// let dist = bernoulli(0.7);
/// let support = dist.support(); // vec![0.0, 1.0]
/// assert_eq!(support.len(), 2);
/// assert!(dist.has_tractable_support());
/// ```
pub trait DiscreteDistribution: Distribution {
    /// Returns all possible values this distribution can produce.
    ///
    /// Values should be returned in ascending order for consistency.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::distributions::{DiscreteDistribution, bernoulli, categorical};
    ///
    /// let binary = bernoulli(0.5);
    /// assert_eq!(binary.support(), vec![0.0, 1.0]);
    ///
    /// let three_way = categorical(&[0.2, 0.5, 0.3]);
    /// assert_eq!(three_way.support(), vec![0.0, 1.0, 2.0]);
    /// ```
    fn support(&self) -> Vec<f64>;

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
    ///
    /// # Rationale
    ///
    /// For K support values, exact methods require K model evaluations.
    /// With K ≤ 10, this is typically faster than rejection-based MCMC
    /// which has acceptance rate ≈ 1/K for uniform proposals.
    fn has_tractable_support(&self) -> bool {
        self.support_size() <= 10
    }

    /// Computes normalized probabilities from log probabilities.
    ///
    /// Uses numerically stable log-sum-exp trick to avoid overflow/underflow.
    ///
    /// # Arguments
    ///
    /// * `log_probs` - Log probabilities for each support value (same order as `support()`)
    ///
    /// # Returns
    ///
    /// Normalized probabilities that sum to 1.0
    ///
    /// # Panics
    ///
    /// Panics if `log_probs.len() != self.support_size()`
    fn normalize_log_probs(&self, log_probs: &[f64]) -> Vec<f64> {
        assert_eq!(
            log_probs.len(),
            self.support_size(),
            "log_probs length must match support size"
        );

        // Find maximum for numerical stability
        let max_log_prob = log_probs.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        // If all probabilities are -∞, return uniform
        if max_log_prob.is_infinite() {
            let n = log_probs.len();
            return vec![1.0 / n as f64; n];
        }

        // Compute exp(log_prob - max) for stability
        let mut probs: Vec<f64> = log_probs.iter().map(|&lp| (lp - max_log_prob).exp()).collect();

        // Normalize
        let sum: f64 = probs.iter().sum();
        if sum > 0.0 {
            for p in &mut probs {
                *p /= sum;
            }
        } else {
            // Numerical underflow - default to uniform
            let n = probs.len();
            probs = vec![1.0 / n as f64; n];
        }

        probs
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::sampling::new_rng;

    #[test]
    fn test_distribution_trait() {
        let dist = normal(0.0, 1.0);
        let mut rng = new_rng();

        // Test single sample
        let sample = dist.sample(&mut rng);
        assert!(sample.is_finite());

        // Test log_prob
        let log_p = dist.log_prob(sample);
        assert!(log_p.is_finite());
        assert!(log_p <= 0.0); // Log probability should be <= 0

        // Test sample_n
        let samples = dist.sample_n(&mut rng, 10);
        assert_eq!(samples.len(), 10);
        for s in &samples {
            assert!(s.is_finite());
        }
    }
}
