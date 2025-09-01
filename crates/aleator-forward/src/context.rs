//! Context implementation for forward sampling.
//!
//! This provides a minimal context that tracks log probability
//! for forward sampling without the overhead of MCMC-specific features.

use aleator_address::Address;
use aleator_distributions::{Distribution, sampling::new_rng_seeded};
use aleator_model::{Context, ContextError};
use fxhash::FxHashMap;

/// Simple context for forward sampling.
///
/// This context only tracks the cumulative log probability and samples
/// directly from distributions without any trace storage or replay capability.
pub struct ForwardContext {
    /// Random number generator.
    rng: fastrand::Rng,
    /// Cumulative log probability.
    log_prob: f64,
    /// Optional storage of sampled values (for debugging).
    samples: Option<FxHashMap<Address, f64>>,
    /// Maps parameter names to addresses for result access.
    /// Only populated when using named sampling methods.
    /// Each name can map to multiple addresses (e.g., in loops).
    name_map: FxHashMap<String, Vec<Address>>,
    /// Counter for generating unique addresses.
    address_counter: usize,
}

impl ForwardContext {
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
            name_map: FxHashMap::default(),
            address_counter: 0,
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

    /// Get the name mapping for result construction.
    pub fn name_map(&self) -> &FxHashMap<String, Vec<Address>> {
        &self.name_map
    }

    /// Internal: generate next address.
    #[allow(clippy::arithmetic_side_effects)]
    fn next_address(&mut self) -> Address {
        let addr = Address::encode(aleator_address::SiteType::Sample, 255, self.address_counter);
        self.address_counter += 1;
        addr
    }

    /// Reset the context for a new run.
    pub fn reset(&mut self) {
        self.log_prob = 0.0;
        if let Some(samples) = &mut self.samples {
            samples.clear();
        }
        self.name_map.clear();
        self.address_counter = 0;
    }
}

impl Default for ForwardContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Context for ForwardContext {
    type Output = f64;

    fn sample<D>(&mut self, distribution: &D) -> Result<f64, ContextError>
    where
        D: Distribution,
    {
        // Generate a unique address for this sample
        let address = self.next_address();

        // Sample from the distribution
        let value = distribution.sample(&mut self.rng);

        // Add log probability
        self.log_prob += distribution.log_prob(value);

        // Optionally store the sample
        if let Some(samples) = &mut self.samples {
            samples.insert(address, value);
        }

        Ok(value)
    }

    fn observe<D>(&mut self, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        D: Distribution,
    {
        // For forward sampling, observations just contribute to log probability
        self.log_prob += distribution.log_prob(value);
        Ok(())
    }

    fn sample_named<D>(&mut self, name: &str, distribution: &D) -> Result<f64, ContextError>
    where
        D: Distribution,
    {
        // Generate address
        let address = self.next_address();

        // Store the name-to-address mapping
        // Allow multiple samples with the same name (e.g., in loops)
        self.name_map.entry(name.to_string()).or_default().push(address);

        // Sample from the distribution
        let value = distribution.sample(&mut self.rng);

        // Add log probability
        self.log_prob += distribution.log_prob(value);

        // Optionally store the sample
        if let Some(samples) = &mut self.samples {
            samples.insert(address, value);
        }

        Ok(value)
    }

    fn observe_named<D>(&mut self, _name: &str, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        D: Distribution,
    {
        // For forward sampling, named observations just contribute to log probability
        // Names aren't stored since observations aren't retrieved from results
        self.log_prob += distribution.log_prob(value);
        Ok(())
    }

    #[track_caller]
    fn factor(&mut self, log_prob: f64) -> Result<(), ContextError> {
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

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::float_cmp)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_distributions::{bernoulli, beta, normal, uniform};
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_new_context_defaults() {
        let ctx = ForwardContext::new();
        assert_eq!(ctx.log_prob(), 0.0);
        assert!(ctx.samples().is_none());
        assert!(ctx.name_map().is_empty());
    }

    #[test]
    fn test_context_with_seed() {
        let ctx = ForwardContext::with_seed(123);
        assert_eq!(ctx.log_prob(), 0.0);
        assert!(ctx.samples().is_none());
    }

    #[test]
    fn test_default_trait() {
        let ctx = ForwardContext::default();
        assert_eq!(ctx.log_prob(), 0.0);
    }

    #[test]
    fn test_enable_sample_storage() {
        let mut ctx = ForwardContext::new();
        assert!(ctx.samples().is_none());

        ctx.enable_sample_storage();
        assert!(ctx.samples().is_some());
        assert!(ctx.samples().unwrap().is_empty());
    }

    #[test]
    fn test_sample_updates_log_prob() {
        let mut ctx = ForwardContext::with_seed(42);

        // Sample from a normal distribution
        let dist = normal(0.0, 1.0);
        let value = ctx.sample(&dist).unwrap();

        // Log probability should be updated
        let expected_log_prob = dist.log_prob(value);
        assert_abs_diff_eq!(ctx.log_prob(), expected_log_prob, epsilon = 1e-10);
    }

    #[test]
    fn test_multiple_samples_accumulate_log_prob() {
        let mut ctx = ForwardContext::with_seed(42);

        // Sample multiple times
        let dist1 = normal(0.0, 1.0);
        let value1 = ctx.sample(&dist1).unwrap();
        let log_prob1 = dist1.log_prob(value1);

        let dist2 = uniform(0.0, 1.0);
        let value2 = ctx.sample(&dist2).unwrap();
        let log_prob2 = dist2.log_prob(value2);

        // Log probabilities should accumulate
        assert_abs_diff_eq!(ctx.log_prob(), log_prob1 + log_prob2, epsilon = 1e-10);
    }

    #[test]
    fn test_sample_with_storage() {
        let mut ctx = ForwardContext::with_seed(42);
        ctx.enable_sample_storage();

        // Sample from distributions
        let dist1 = normal(0.0, 1.0);
        let _value1 = ctx.sample(&dist1).unwrap();

        let dist2 = beta(2.0, 3.0);
        let _value2 = ctx.sample(&dist2).unwrap();

        // Should have stored both samples
        assert_eq!(ctx.samples().unwrap().len(), 2);
    }

    #[test]
    fn test_observe_updates_log_prob() {
        let mut ctx = ForwardContext::new();

        // Observe a value
        let dist = normal(0.0, 1.0);
        let observed_value = 0.5;
        ctx.observe(&dist, observed_value).unwrap();

        // Log probability should be updated
        let expected_log_prob = dist.log_prob(observed_value);
        assert_abs_diff_eq!(ctx.log_prob(), expected_log_prob, epsilon = 1e-10);
    }

    #[test]
    fn test_sample_named_stores_mapping() {
        let mut ctx = ForwardContext::with_seed(42);

        // Sample with a name
        let dist = normal(0.0, 1.0);
        let _value = ctx.sample_named("theta", &dist).unwrap();

        // Name should be mapped
        assert!(ctx.name_map().contains_key("theta"));
        assert_eq!(ctx.name_map()["theta"].len(), 1);
    }

    #[test]
    fn test_sample_named_allows_duplicates_in_loops() {
        let mut ctx = ForwardContext::with_seed(42);

        // Sample multiple times with same name (simulating a loop)
        let dist = normal(0.0, 1.0);
        for _ in 0..3 {
            ctx.sample_named("x", &dist).unwrap();
        }

        // Should have multiple addresses for the same name
        assert!(ctx.name_map().contains_key("x"));
        assert_eq!(ctx.name_map()["x"].len(), 3);
    }

    #[test]
    fn test_sample_named_with_storage() {
        let mut ctx = ForwardContext::with_seed(42);
        ctx.enable_sample_storage();

        // Sample with names
        let dist = normal(0.0, 1.0);
        let value1 = ctx.sample_named("mu", &dist).unwrap();
        let value2 = ctx.sample_named("sigma", &dist).unwrap();

        // Should have stored samples
        assert_eq!(ctx.samples().unwrap().len(), 2);

        // Values should be different (with high probability given different addresses)
        assert_ne!(value1, value2);
    }

    #[test]
    fn test_observe_named_updates_log_prob() {
        let mut ctx = ForwardContext::new();

        // Observe with a name
        let dist = bernoulli(0.7);
        ctx.observe_named("outcome", &dist, 1.0).unwrap();

        // Log probability should be updated
        let expected_log_prob = dist.log_prob(1.0);
        assert_abs_diff_eq!(ctx.log_prob(), expected_log_prob, epsilon = 1e-10);

        // Name should NOT be stored (observations aren't retrieved)
        assert!(!ctx.name_map().contains_key("outcome"));
    }

    #[test]
    fn test_factor_adds_to_log_prob() {
        let mut ctx = ForwardContext::new();

        // Add factors
        ctx.factor(2.0).unwrap();
        ctx.factor(-1.5).unwrap();

        assert_abs_diff_eq!(ctx.log_prob(), 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_factor_rejects_non_finite() {
        let mut ctx = ForwardContext::new();

        // Should reject infinity
        assert!(ctx.factor(f64::INFINITY).is_err());
        assert!(ctx.factor(f64::NEG_INFINITY).is_err());
        assert!(ctx.factor(f64::NAN).is_err());
    }

    #[test]
    fn test_reset_clears_state() {
        let mut ctx = ForwardContext::with_seed(42);
        ctx.enable_sample_storage();

        // Add some state
        let dist = normal(0.0, 1.0);
        ctx.sample_named("param", &dist).unwrap();
        ctx.observe(&dist, 1.0).unwrap();

        // Verify state exists
        assert_ne!(ctx.log_prob(), 0.0);
        assert!(!ctx.name_map().is_empty());
        assert!(!ctx.samples().unwrap().is_empty());

        // Reset
        ctx.reset();

        // Everything should be cleared
        assert_eq!(ctx.log_prob(), 0.0);
        assert!(ctx.name_map().is_empty());
        assert!(ctx.samples().unwrap().is_empty());
    }

    #[test]
    fn test_deterministic_seeding() {
        // Two contexts with same seed should produce same samples
        let mut ctx1 = ForwardContext::with_seed(999);
        let mut ctx2 = ForwardContext::with_seed(999);

        let dist = normal(0.0, 1.0);

        let value1 = ctx1.sample(&dist).unwrap();
        let value2 = ctx2.sample(&dist).unwrap();

        assert_eq!(value1, value2);
    }

    #[test]
    fn test_different_seeds_produce_different_samples() {
        // Two contexts with different seeds should produce different samples
        let mut ctx1 = ForwardContext::with_seed(123);
        let mut ctx2 = ForwardContext::with_seed(456);

        let dist = normal(0.0, 1.0);

        let value1 = ctx1.sample(&dist).unwrap();
        let value2 = ctx2.sample(&dist).unwrap();

        // With very high probability, these should be different
        assert_ne!(value1, value2);
    }

    #[test]
    fn test_complex_model_execution() {
        let mut ctx = ForwardContext::with_seed(42);
        ctx.enable_sample_storage();

        // Simulate a hierarchical model
        let prior_mean = ctx.sample_named("prior_mean", &normal(0.0, 10.0)).unwrap();
        let prior_std = ctx.sample_named("prior_std", &uniform(0.1, 5.0)).unwrap();

        // Sample parameters
        ctx.sample_named("param_0", &normal(prior_mean, prior_std)).unwrap();
        ctx.sample_named("param_1", &normal(prior_mean, prior_std)).unwrap();
        ctx.sample_named("param_2", &normal(prior_mean, prior_std)).unwrap();

        // Add observations
        ctx.observe(&normal(prior_mean, 1.0), 0.5).unwrap();
        ctx.observe(&normal(prior_mean, 1.0), -0.3).unwrap();

        // Add a factor
        ctx.factor(-0.5).unwrap();

        // Verify state
        assert!(ctx.log_prob() != 0.0);
        assert_eq!(ctx.name_map().len(), 5); // prior_mean, prior_std, param_0, param_1, param_2
        assert_eq!(ctx.samples().unwrap().len(), 5);
    }

    #[test]
    fn test_address_generation_is_unique() {
        let mut ctx = ForwardContext::new();
        ctx.enable_sample_storage();

        // Sample multiple times
        let dist = normal(0.0, 1.0);
        for _ in 0..10 {
            ctx.sample(&dist).unwrap();
        }

        // All addresses should be unique
        let samples = ctx.samples().unwrap();
        let unique_count = samples.keys().count();
        assert_eq!(unique_count, 10);
    }
}
