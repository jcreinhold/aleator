//! Context implementation for forward sampling.
//!
//! This provides a minimal context that tracks log probability
//! for forward sampling without the overhead of MCMC-specific features.

use aleator_address::{Address, IntoAddress};
use aleator_distributions::{Distribution, sampling::new_rng_seeded};
use aleator_model::{Context, ContextError};
use fxhash::FxHashMap;

/// Simple context for forward sampling.
///
/// This context only tracks the cumulative log probability and samples
/// directly from distributions without any trace storage or replay capability.
pub struct ForwardSamplingContext {
    /// Random number generator.
    rng: fastrand::Rng,
    /// Cumulative log probability.
    log_prob: f64,
    /// Optional storage of sampled values (for debugging).
    samples: Option<FxHashMap<Address, f64>>,
}

impl ForwardSamplingContext {
    /// Create a new forward sampling context with a seeded RNG.
    pub fn new() -> Self {
        Self::with_seed(42)
    }

    /// Create a new forward sampling context with a specific seed.
    pub fn with_seed(seed: u64) -> Self {
        Self {
            rng: new_rng_seeded(seed),
            log_prob: 0.0,
            samples: None,
        }
    }

    /// Enable sample storage for debugging.
    pub fn enable_sample_storage(&mut self) {
        self.samples = Some(FxHashMap::default());
    }

    /// Get the cumulative log probability.
    pub const fn log_prob(&self) -> f64 {
        self.log_prob
    }

    /// Get stored samples if enabled.
    pub const fn samples(&self) -> Option<&FxHashMap<Address, f64>> {
        self.samples.as_ref()
    }

    /// Reset the context for a new run.
    pub fn reset(&mut self) {
        self.log_prob = 0.0;
        if let Some(samples) = &mut self.samples {
            samples.clear();
        }
    }
}

impl Default for ForwardSamplingContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Context for ForwardSamplingContext {
    fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        // Sample from the distribution
        let value = distribution.sample(&mut self.rng);

        // Add log probability
        self.log_prob += distribution.log_prob(value);

        // Optionally store the sample
        if let Some(samples) = &mut self.samples {
            samples.insert(address.into_address(), value);
        }

        Ok(value)
    }

    fn observe<A, D>(&mut self, _address: A, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        // For forward sampling, observations just contribute to log probability
        self.log_prob += distribution.log_prob(value);
        Ok(())
    }

    fn factor<A>(&mut self, _address: A, log_prob: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
    {
        // Validate input for numerical stability
        if !log_prob.is_finite() {
            return Err(ContextError::Custom(format!(
                "Factor log probability must be finite, got: {log_prob}"
            )));
        }

        // In forward sampling, factors simply contribute to the joint log probability
        // This is mathematically equivalent to multiplying the probability by exp(log_prob)
        //
        // Note: Factor has limited utility in pure forward sampling since we're
        // generating samples from the model rather than performing inference.
        // However, it's included for API consistency and to track the complete
        // log probability of the generated sample under the model.
        self.log_prob += log_prob;

        Ok(())
    }
}
