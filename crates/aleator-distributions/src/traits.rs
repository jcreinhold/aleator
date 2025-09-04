//! Core distribution traits for aleator-distributions.
//!
//! Design rationale: These traits define a minimal yet complete interface for
//! probability distributions. We separate discrete from continuous distributions
//! to enable specialized inference algorithms while maintaining a unified base.
//!
//! The trait hierarchy avoids complecting concerns - Distribution handles sampling
//! and probability, DiscreteDistribution adds finite support, ContinuousDistribution
//! adds gradients. Each trait has one clear responsibility.

use crate::error::DistributionError;
use crate::info::DistributionInfo;
use num_traits::{Float, ToPrimitive, cast::FromPrimitive};

/// Base trait for all probability distributions.
///
/// Design choice: We use associated types rather than generic parameters to
/// keep the trait object-safe when Value and Params are known. The Value type
/// can be any type (bool, integers, floats) enabling both discrete and continuous
/// distributions under one trait.
pub trait Distribution: Send + Sync {
    /// The type of values this distribution produces
    type Value: Copy + Send + Sync;

    /// The type of parameters for this distribution
    type Params: Copy + Send + Sync;
    
    /// The type used for log probabilities (f32 for f32 distributions, f64 otherwise)
    type LogProb: Float;

    /// Sample a value from this distribution.
    ///
    /// Design rationale: Takes `&mut fastrand::Rng` directly rather than a trait
    /// object for performance. This avoids virtual dispatch on the hot path.
    fn sample(&self, rng: &mut fastrand::Rng) -> Self::Value;

    /// Compute the log probability density/mass at the given value.
    ///
    /// Design evolution: Returns Self::LogProb which matches Value for float
    /// distributions (f32→f32, f64→f64) avoiding conversions. Discrete distributions
    /// use f64 for precision.
    fn log_prob(&self, value: Self::Value) -> Self::LogProb;

    /// Get information about this distribution for tracing and transforms.
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError>;

    /// Get the type name of this distribution.
    ///
    /// Returns a compile-time constant string, eliminating allocation overhead.
    fn type_name(&self) -> &'static str;

    /// Sample multiple values from this distribution.
    ///
    /// Default implementation calls `sample` repeatedly.
    /// Distributions may override for better vectorized performance.
    fn sample_n(&self, rng: &mut fastrand::Rng, n: usize) -> Vec<Self::Value> {
        (0..n).map(|_| self.sample(rng)).collect()
    }
}

/// Trait for discrete distributions with finite support.
///
/// Design rationale: Discrete distributions enable exact inference methods
/// like enumeration and belief propagation. By separating this trait, we
/// avoid complecting continuous distributions with discrete-only concepts.
pub trait DiscreteDistribution: Distribution {
    /// Returns all possible values this distribution can produce.
    ///
    /// Values should be returned in ascending order for consistency.
    fn support(&self) -> Vec<Self::Value>;

    /// Returns the number of possible values.
    ///
    /// Default implementation uses `support().len()` but distributions
    /// may override for efficiency (e.g., Categorical knows its size).
    fn support_size(&self) -> usize {
        self.support().len()
    }

    /// Checks if support is small enough for exact inference methods.
    ///
    /// Design choice: Returns true if support size ≤ 10. This threshold
    /// balances computational cost with benefits of exact methods based
    /// on empirical testing with belief propagation algorithms.
    fn has_tractable_support(&self) -> bool {
        self.support_size() <= 10
    }
}

/// Trait for continuous distributions that support gradient computation.
///
/// Design evolution: Previously required Value = f64, but now we support
/// any Float type. This enables memory-efficient f32 inference while
/// maintaining gradient computation capabilities.
///
/// The trait is generic over Float types but gradient methods still return
/// f64 for compatibility with automatic differentiation systems.
pub trait ContinuousDistribution: Distribution
where
    Self::Value: Float + FromPrimitive,
{
    /// Compute gradient of log probability density with respect to the value.
    ///
    /// Mathematical correspondence: ∂log p(x) / ∂x
    ///
    /// Design choice: Returns f64 even for f32 distributions because:
    /// 1. Gradients need high precision for numerical stability
    /// 2. Autodiff systems typically accumulate in f64
    /// 3. The performance cost is negligible compared to the gradient computation
    fn log_prob_grad(&self, value: f64) -> f64;

    /// Compute both log probability and its gradient efficiently.
    ///
    /// Some distributions can compute both more efficiently together
    /// (e.g., Normal computes the difference once). Default implementation
    /// calls both methods separately.
    fn log_prob_and_grad(&self, value: f64) -> (f64, f64) {
        // Note: Implementations should override this if they can compute
        // both more efficiently together. The default just calls both methods.
        // Convert f64 to the distribution's Value type (which is constrained to Float)
        let v = match Self::Value::from_f64(value) {
            Some(val) => val,
            None => return (f64::NEG_INFINITY, 0.0), // Invalid conversion returns -inf log prob
        };
        // Convert LogProb to f64 for compatibility
        (self.log_prob(v).to_f64().unwrap_or(f64::NEG_INFINITY), self.log_prob_grad(value))
    }

    /// Check if value is in the distribution's support.
    ///
    /// For continuous distributions, this typically checks bounds.
    /// Default implementation returns true (unbounded support).
    fn in_support(&self, _value: Self::Value) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test that our traits are object-safe when needed
    #[test]
    fn test_distribution_object_safety() {
        // This should compile, proving Distribution is object-safe
        // when Value, Params, and LogProb are specified
        fn _takes_distribution(_d: &dyn Distribution<Value = f64, Params = (f64, f64), LogProb = f64>) {}
    }
}
