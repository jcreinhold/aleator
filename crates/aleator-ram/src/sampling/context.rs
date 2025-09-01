//! RAM-specific execution context for probabilistic programs.
//!
//! Provides a context implementation optimized for Robust Adaptive Metropolis sampling,
//! closely following the design of `MCMCContext`.

use crate::distributions::compact::CompactDistribution;
use crate::parameters::trace::ExecutionTrace;
use crate::parameters::types::SampleSite;
use aleator_address::{Address, AddressCounter, SiteType};
use aleator_distributions::Distribution;
use aleator_distributions::sampling::{new_rng, new_rng_seeded};
use aleator_model::{Context, ContextError};
use fxhash::{FxHashMap, FxHashSet};
use tracing::{debug, trace};

/// Execution context for RAM sampling.
///
/// Similar to `MCMCContext` but optimized for multivariate proposals
/// and full covariance adaptation. Tracks parameters with addresses
/// for retrieval by name or index.
pub struct RAMContext {
    /// Execution trace using the same design as MCMC.
    trace: ExecutionTrace,

    /// Random number generator.
    rng: fastrand::Rng,

    /// Context-local address counter for deterministic addressing.
    address_counter: AddressCounter,

    /// Maps parameter names to addresses for result access.
    /// Only populated when using named sampling methods.
    name_to_addresses: FxHashMap<&'static str, Vec<Address>>,

    /// Order in which parameters first appear in the model.
    /// Used for position-based access in `RAMResult`.
    parameter_order: Vec<Address>,

    /// Track which addresses we've seen to maintain parameter order.
    seen_addresses: FxHashSet<Address>,
}

impl RAMContext {
    /// Creates a new RAM context.
    #[must_use]
    pub fn new() -> Self {
        Self {
            trace: ExecutionTrace::new(),
            rng: new_rng(),
            address_counter: AddressCounter::new(),
            name_to_addresses: FxHashMap::default(),
            parameter_order: Vec::new(),
            seen_addresses: FxHashSet::default(),
        }
    }

    /// Creates a new RAM context with a seeded RNG.
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        Self {
            trace: ExecutionTrace::new(),
            rng: new_rng_seeded(seed),
            address_counter: AddressCounter::new(),
            name_to_addresses: FxHashMap::default(),
            parameter_order: Vec::new(),
            seen_addresses: FxHashSet::default(),
        }
    }

    /// Creates a new RAM context with capacity hint for pre-allocation.
    #[must_use]
    pub fn with_capacity_hint(estimated_sites: usize) -> Self {
        debug!(
            estimated_sites = estimated_sites,
            "Creating RAMContext with pre-allocation"
        );

        Self {
            trace: ExecutionTrace::with_estimated_capacity(estimated_sites),
            rng: new_rng(),
            address_counter: AddressCounter::with_capacity(estimated_sites),
            name_to_addresses: FxHashMap::default(),
            parameter_order: Vec::new(),
            seen_addresses: FxHashSet::default(),
        }
    }

    /// Creates a new RAM context with both seed and capacity hint.
    #[must_use]
    pub fn with_seed_and_capacity(seed: u64, estimated_sites: usize) -> Self {
        debug!(
            seed = seed,
            estimated_sites = estimated_sites,
            "Creating seeded RAMContext with pre-allocation"
        );

        Self {
            trace: ExecutionTrace::with_estimated_capacity(estimated_sites),
            rng: new_rng_seeded(seed),
            address_counter: AddressCounter::with_capacity(estimated_sites),
            name_to_addresses: FxHashMap::default(),
            parameter_order: Vec::new(),
            seen_addresses: FxHashSet::default(),
        }
    }

    /// Sample with an explicit address - used internally for trace replay.
    pub(crate) fn sample_with_address(
        &mut self,
        address: Address,
        distribution: &dyn Distribution,
    ) -> Result<f64, ContextError> {
        // Check if we're replaying and have an existing value
        if let Some(existing_site) = self.trace.get(address) {
            // During replay: reuse value, update log probability
            let value = existing_site.value;
            let log_prob = distribution.log_prob(value);

            debug!(
                "RAM REPLAY: Found stored value for address {:?}, value={}",
                address, value
            );

            // Update the site with new log probability
            self.trace.update_value(address, value, log_prob)?;
            return Ok(value);
        }

        // Sample new value
        let value = distribution.sample(&mut self.rng);
        let log_prob = distribution.log_prob(value);

        debug!(
            address = %address,
            distribution = distribution.type_name(),
            value = value,
            log_prob = log_prob,
            "RAM sampling new value"
        );

        // Record in trace
        let site = SampleSite {
            address,
            value,
            log_prob,
            distribution: CompactDistribution::from_distribution(distribution),
            is_observed: false,
        };

        self.trace.add(site);
        Ok(value)
    }

    /// Observe with an explicit address - used internally.
    pub(crate) fn observe_with_address(
        &mut self,
        address: Address,
        distribution: &dyn Distribution,
        observed_value: f64,
    ) -> Result<(), ContextError> {
        let log_prob = distribution.log_prob(observed_value);

        trace!(
            address = %address,
            distribution = distribution.type_name(),
            observed_value = observed_value,
            log_prob = log_prob,
            "RAM observing"
        );

        let site = SampleSite {
            address,
            value: observed_value,
            log_prob,
            distribution: CompactDistribution::from_distribution(distribution),
            is_observed: true,
        };

        self.trace.add(site);
        Ok(())
    }

    /// Get current log probability.
    pub const fn log_prob(&self) -> f64 {
        self.trace.total_log_prob()
    }

    /// Direct access to the execution trace.
    pub(crate) const fn trace(&self) -> &ExecutionTrace {
        &self.trace
    }

    /// Set the trace (used when accepting MCMC proposals).
    pub(crate) fn set_trace(&mut self, trace: ExecutionTrace) {
        self.trace = trace;
    }

    /// Clear the trace.
    pub fn clear_trace(&mut self) {
        self.trace = ExecutionTrace::new();
        self.name_to_addresses.clear();
        self.parameter_order.clear();
        self.seen_addresses.clear();
    }

    /// Extract the name-to-address mapping.
    pub fn name_to_addresses(&self) -> &FxHashMap<&'static str, Vec<Address>> {
        &self.name_to_addresses
    }

    /// Get the parameter order for result construction.
    pub(crate) fn parameter_order(&self) -> &[Address] {
        &self.parameter_order
    }

    /// Reset context for new evaluation (preserves name mappings).
    pub fn reset(&mut self) {
        self.trace = ExecutionTrace::new();
        self.address_counter = AddressCounter::new();
        self.parameter_order.clear();
        self.seen_addresses.clear();
        // Don't clear name_to_addresses as structure remains same
    }

    /// Execute a function with trace replay for proposal evaluation.
    pub(crate) fn replay_with_trace<F, R>(
        &mut self,
        trace: ExecutionTrace,
        f: F,
    ) -> Result<(ExecutionTrace, R), ContextError>
    where
        F: FnOnce(&mut Self) -> Result<R, ContextError>,
    {
        // Reset address counter for deterministic replay
        self.address_counter.clear();

        // Temporarily replace the current trace with the replay trace
        let mut replay_trace = trace;

        // Reset observations to avoid double-counting during replay
        replay_trace.reset_observations();

        let original_trace = std::mem::replace(&mut self.trace, replay_trace);

        // Execute the function with the replay trace
        let result = f(self)?;

        // Extract the modified trace and restore the original
        let modified_trace = std::mem::replace(&mut self.trace, original_trace);

        Ok((modified_trace, result))
    }
}

impl Default for RAMContext {
    fn default() -> Self {
        Self::new()
    }
}

// RAMContext is automatically Send and Sync because all its fields are Send and Sync.

impl Context for RAMContext {
    type Output = f64;

    /// Sample from a distribution with context-owned addressing.
    fn sample<D>(&mut self, distribution: &D) -> Result<f64, ContextError>
    where
        D: Distribution,
    {
        // Get type_id from distribution info
        let info = distribution.dist_info();
        let type_id = info.type_id.unwrap_or(255);

        // Generate address using context's counter
        let address = self.address_counter.next_address(SiteType::Sample, type_id);

        // Track parameter order (only first occurrence of each address)
        #[allow(clippy::set_contains_or_insert)]
        if !self.seen_addresses.contains(&address) {
            self.parameter_order.push(address);
            self.seen_addresses.insert(address);
        }

        trace!(
            address = %address,
            distribution = distribution.type_name(),
            "RAM generated sample address"
        );

        self.sample_with_address(address, distribution)
    }

    /// Observe a value with context-owned addressing.
    fn observe<D>(&mut self, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        D: Distribution,
    {
        let info = distribution.dist_info();
        let type_id = info.type_id.unwrap_or(255);

        let address = self.address_counter.next_address(SiteType::Observe, type_id);

        trace!(
            address = %address,
            distribution = distribution.type_name(),
            value = value,
            "RAM generated observe address"
        );

        self.observe_with_address(address, distribution, value)
    }

    /// Add a custom log probability factor.
    fn factor(&mut self, log_prob: f64) -> Result<(), ContextError> {
        // Validate input
        if !log_prob.is_finite() {
            return Err(ContextError::Custom(format!(
                "Factor log probability must be finite, got: {log_prob}"
            )));
        }

        // Factors don't have distributions, use type_id 0
        let address = self.address_counter.next_address(SiteType::Factor, 0);

        trace!(
            address = %address,
            log_prob = log_prob,
            "RAM generated factor address"
        );

        // Add factor as a special sample site
        let site = SampleSite {
            address,
            value: 0.0, // Factors don't have values
            log_prob,
            distribution: CompactDistribution::factor(),
            is_observed: false,
        };

        self.trace.add(site);
        Ok(())
    }

    /// Sample from a distribution with an explicit name.
    fn sample_named<D>(&mut self, name: &'static str, distribution: &D) -> Result<f64, ContextError>
    where
        D: Distribution,
    {
        // Get type_id from distribution info
        let info = distribution.dist_info();
        let type_id = info.type_id.unwrap_or(255);

        // Generate address using context's counter
        let address = self.address_counter.next_address(SiteType::Sample, type_id);

        // Store the name-to-address mapping
        self.name_to_addresses.entry(name).or_default().push(address);

        // Track parameter order (only first occurrence of each address)
        #[allow(clippy::set_contains_or_insert)]
        if !self.seen_addresses.contains(&address) {
            self.parameter_order.push(address);
            self.seen_addresses.insert(address);
        }

        trace!(
            address = %address,
            name = name,
            distribution = distribution.type_name(),
            "RAM generated named sample address"
        );

        self.sample_with_address(address, distribution)
    }

    /// Observe a value from a distribution with an optional name.
    fn observe_named<D>(&mut self, name: &'static str, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        D: Distribution,
    {
        let info = distribution.dist_info();
        let type_id = info.type_id.unwrap_or(255);

        let address = self.address_counter.next_address(SiteType::Observe, type_id);

        trace!(
            address = %address,
            name = name,
            distribution = distribution.type_name(),
            value = value,
            "RAM generated named observe address"
        );

        self.observe_with_address(address, distribution, value)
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
    use aleator_distributions::{beta, gamma, normal, uniform};
    use approx::assert_relative_eq;

    /// Verify basic context creation
    #[test]
    fn test_context_creation() {
        let ctx = RAMContext::new();
        assert_eq!(ctx.log_prob(), 0.0, "Initial log prob should be 0");
        assert!(ctx.trace().sites().is_empty(), "Initial trace should be empty");
    }

    /// Verify seeded context creation for reproducibility
    #[test]
    fn test_context_with_seed() {
        let mut ctx1 = RAMContext::with_seed(42);
        let mut ctx2 = RAMContext::with_seed(42);

        let dist = normal(0.0, 1.0);
        let x1 = ctx1.sample(&dist).unwrap();
        let x2 = ctx2.sample(&dist).unwrap();

        assert_eq!(x1, x2, "Same seed should produce same samples");
    }

    /// Test capacity pre-allocation
    #[test]
    fn test_context_with_capacity() {
        let ctx = RAMContext::with_capacity_hint(100);
        let stats = ctx.trace().allocation_stats();

        // Verify pre-allocation occurred
        assert!(stats.sites_capacity >= 100, "Should have pre-allocated capacity");
        assert_eq!(stats.sites_length, 0, "Should be empty initially");
    }

    /// Test combined seed and capacity
    #[test]
    fn test_context_with_seed_and_capacity() {
        let mut ctx1 = RAMContext::with_seed_and_capacity(42, 50);
        let mut ctx2 = RAMContext::with_seed_and_capacity(42, 50);

        // Test reproducibility
        let dist = uniform(0.0, 1.0);
        let x1 = ctx1.sample(&dist).unwrap();
        let x2 = ctx2.sample(&dist).unwrap();
        assert_eq!(x1, x2, "Same seed should produce same samples");

        let stats = ctx1.trace().allocation_stats();
        assert_eq!(stats.sites_length, 1, "Should have one sampled site");
    }

    /// Test basic sampling functionality
    #[test]
    fn test_sample() {
        let mut ctx = RAMContext::new();
        let dist = normal(0.0, 1.0);

        let x = ctx.sample(&dist).unwrap();
        assert!(x.is_finite(), "Sample should be finite");

        // Verify trace was updated
        let sites = ctx.trace().sites();
        assert_eq!(sites.len(), 1, "Should have one site");
        assert_eq!(sites[0].value, x, "Site value should match sample");
        assert!(!sites[0].is_observed, "Sample should not be marked as observed");

        // Verify log probability was computed
        let expected_log_prob = dist.log_prob(x);
        assert_relative_eq!(ctx.log_prob(), expected_log_prob, epsilon = 1e-10);
    }

    /// Test observation functionality
    #[test]
    fn test_observe() {
        let mut ctx = RAMContext::new();
        let dist = normal(0.0, 1.0);
        let observed_value = 1.5;

        ctx.observe(&dist, observed_value).unwrap();

        // Observations are stored in trace for RAM (unlike MCMC optimization)
        let sites = ctx.trace().sites();
        assert_eq!(sites.len(), 0, "Observations not stored in trace for efficiency");

        // Verify log probability was accumulated
        let expected_log_prob = dist.log_prob(observed_value);
        assert_relative_eq!(ctx.log_prob(), expected_log_prob, epsilon = 1e-10);
    }

    /// Test factor functionality
    #[test]
    fn test_factor() {
        let mut ctx = RAMContext::new();
        let factor_value = -2.5;

        ctx.factor(factor_value).unwrap();

        // Verify log probability was added
        assert_relative_eq!(ctx.log_prob(), factor_value, epsilon = 1e-10);

        // Verify trace contains factor
        let sites = ctx.trace().sites();
        assert_eq!(sites.len(), 1, "Should have one site");
        assert_eq!(sites[0].log_prob, factor_value, "Factor log prob should match");
    }

    /// Test invalid factor (NaN)
    #[test]
    fn test_factor_nan() {
        let mut ctx = RAMContext::new();
        let result = ctx.factor(f64::NAN);
        assert!(result.is_err(), "Should reject NaN factor");
    }

    /// Test invalid factor (infinity)
    #[test]
    fn test_factor_infinity() {
        let mut ctx = RAMContext::new();
        let result = ctx.factor(f64::INFINITY);
        assert!(result.is_err(), "Should reject infinite factor");
    }

    /// Test named sampling for parameter tracking
    #[test]
    fn test_sample_named() {
        let mut ctx = RAMContext::new();
        let dist1 = normal(0.0, 1.0);
        let dist2 = beta(2.0, 2.0);

        let x = ctx.sample_named("mu", &dist1).unwrap();
        let y = ctx.sample_named("theta", &dist2).unwrap();

        // Verify name map was populated
        let name_map = ctx.name_to_addresses();
        assert!(name_map.contains_key("mu"), "Should have mu in name map");
        assert!(name_map.contains_key("theta"), "Should have theta in name map");

        // Verify values match
        let mu_addresses = &name_map["mu"];
        let theta_addresses = &name_map["theta"];
        assert_eq!(mu_addresses.len(), 1, "Should have one mu sample");
        assert_eq!(theta_addresses.len(), 1, "Should have one theta sample");

        // Verify trace contains correct values
        let sites = ctx.trace().sites();
        assert_eq!(sites[0].value, x, "First site should be mu");
        assert_eq!(sites[1].value, y, "Second site should be theta");
    }

    /// Test multiple samples with same name (e.g., in loops)
    #[test]
    fn test_sample_named_multiple() {
        let mut ctx = RAMContext::new();
        let dist = normal(0.0, 1.0);

        // Simulate sampling in a loop
        let mut samples = Vec::new();
        for _ in 0..3 {
            let x = ctx.sample_named("x", &dist).unwrap();
            samples.push(x);
        }

        // Verify name map has all addresses
        let name_map = ctx.name_to_addresses();
        let x_addresses = &name_map["x"];
        assert_eq!(x_addresses.len(), 3, "Should have three x samples");

        // Verify all samples are in trace
        let sites = ctx.trace().sites();
        for (i, &sample) in samples.iter().enumerate() {
            assert_eq!(sites[i].value, sample, "Site {i} should match sample");
        }
    }

    /// Test `observe_named`
    #[test]
    fn test_observe_named() {
        let mut ctx = RAMContext::new();
        let dist = normal(0.0, 1.0);

        ctx.observe_named("data", &dist, 1.0).unwrap();

        // Observations not stored in trace for efficiency
        let sites = ctx.trace().sites();
        assert_eq!(sites.len(), 0, "Observations not stored in trace");

        // Verify log probability was accumulated
        let expected_log_prob = dist.log_prob(1.0);
        assert_relative_eq!(ctx.log_prob(), expected_log_prob, epsilon = 1e-10);
    }

    /// Test trace replay - core RAM functionality
    #[test]
    fn test_trace_replay() {
        let mut ctx = RAMContext::new();

        // Initial execution
        let dist = normal(0.0, 1.0);
        let x1 = ctx.sample(&dist).unwrap();
        ctx.observe(&dist, 1.0).unwrap();
        let initial_log_prob = ctx.log_prob();

        // Clone trace for replay
        let trace = ctx.trace().clone();

        // Clear and replay with same model
        ctx.clear_trace();
        let (updated_trace, _) = ctx
            .replay_with_trace(trace, |ctx| {
                let x2 = ctx.sample(&dist)?;
                ctx.observe(&dist, 1.0)?;
                Ok(x2)
            })
            .unwrap();

        // Verify replay used same value
        let sites = updated_trace.sites();
        assert!(
            (sites[0].value - x1).abs() < f64::EPSILON,
            "Replay should use same sample value"
        );

        // Log prob should be same since we used same model
        assert_relative_eq!(updated_trace.total_log_prob(), initial_log_prob, epsilon = 1e-10);
    }

    /// Test trace replay with different distribution parameters
    #[test]
    fn test_trace_replay_different_params() {
        let mut ctx = RAMContext::new();

        // Initial execution with one distribution
        let dist1 = normal(0.0, 1.0);
        let x = ctx.sample(&dist1).unwrap();
        let initial_log_prob = dist1.log_prob(x);

        // Clone trace
        let trace = ctx.trace().clone();

        // Replay with different distribution parameters
        let dist2 = normal(0.5, 1.5); // Different mean and std
        ctx.clear_trace();
        let (updated_trace, ()) = ctx
            .replay_with_trace(trace, |ctx| {
                ctx.sample(&dist2)?;
                Ok(())
            })
            .unwrap();

        // Value should be same (replay), but log prob different
        let sites = updated_trace.sites();
        assert!((sites[0].value - x).abs() <= f64::EPSILON, "Should replay same value");

        let new_log_prob = dist2.log_prob(x);
        assert_relative_eq!(updated_trace.total_log_prob(), new_log_prob, epsilon = 1e-10);
        assert!(
            (new_log_prob - initial_log_prob).abs() >= f64::EPSILON,
            "Log prob should change with different params"
        );
    }

    /// Test `clear_trace` functionality
    #[test]
    fn test_clear_trace() {
        let mut ctx = RAMContext::new();

        // Add some samples
        let dist = normal(0.0, 1.0);
        ctx.sample_named("x", &dist).unwrap();
        ctx.observe(&dist, 1.0).unwrap();

        // Verify trace has content
        assert!(!ctx.trace().sites().is_empty());
        assert!(!ctx.name_to_addresses().is_empty());
        assert!(!ctx.parameter_order().is_empty());

        // Clear trace
        ctx.clear_trace();

        // Verify everything was cleared
        assert!(ctx.trace().sites().is_empty(), "Trace should be empty");
        assert!(ctx.name_to_addresses().is_empty(), "Name map should be empty");
        assert!(ctx.parameter_order().is_empty(), "Parameter order should be empty");
        assert!((ctx.log_prob() - 0.0).abs() < f64::EPSILON, "Log prob should be reset");
    }

    /// Test parameter order tracking
    #[test]
    fn test_parameter_order() {
        let mut ctx = RAMContext::new();

        // Sample in specific order
        let dist1 = normal(0.0, 1.0);
        let dist2 = beta(2.0, 2.0);
        let dist3 = gamma(1.0, 1.0);

        ctx.sample(&dist1).unwrap();
        ctx.sample(&dist2).unwrap();
        ctx.sample(&dist3).unwrap();

        // Parameter order should match sampling order
        let order = ctx.parameter_order();
        assert_eq!(order.len(), 3, "Should have three parameters");

        // Verify addresses are unique
        let unique: std::collections::HashSet<_> = order.iter().collect();
        assert_eq!(unique.len(), 3, "All addresses should be unique");
    }

    /// Test deterministic addressing
    #[test]
    fn test_deterministic_addressing() {
        // Two contexts with same seed should generate same addresses
        let mut ctx1 = RAMContext::with_seed(42);
        let mut ctx2 = RAMContext::with_seed(42);

        let dist = normal(0.0, 1.0);

        ctx1.sample(&dist).unwrap();
        ctx2.sample(&dist).unwrap();

        let sites1 = ctx1.trace().sites();
        let sites2 = ctx2.trace().sites();

        assert_eq!(
            sites1[0].address, sites2[0].address,
            "Addresses should be deterministic"
        );
    }

    /// Test mathematical correctness of log probability accumulation
    #[test]
    fn test_log_probability_accumulation() {
        let mut ctx = RAMContext::new();

        // Sample parameters
        let prior1 = normal(0.0, 1.0);
        let prior2 = beta(2.0, 2.0);
        let theta1 = ctx.sample(&prior1).unwrap();
        let theta2 = ctx.sample(&prior2).unwrap();

        // Observe data
        let likelihood = normal(theta1, 0.5);
        ctx.observe(&likelihood, 1.0).unwrap();

        // Compute expected log probability
        let expected = prior1.log_prob(theta1) + prior2.log_prob(theta2) + likelihood.log_prob(1.0);

        // Log probability should equal sum of all contributions
        assert_relative_eq!(ctx.log_prob(), expected, epsilon = 1e-10);
    }

    /// Test that replay preserves Markov chain detailed balance
    #[test]
    fn test_replay_preserves_detailed_balance() {
        let mut ctx = RAMContext::with_seed(42);

        // Define a simple model
        let prior = normal(0.0, 1.0);
        let theta = ctx.sample(&prior).unwrap();
        let likelihood = normal(theta, 0.5);
        ctx.observe(&likelihood, 1.0).unwrap();

        let initial_log_prob = ctx.log_prob();
        let trace = ctx.trace().clone();

        // Replay should give same log probability for same model
        ctx.clear_trace();
        let (updated_trace, ()) = ctx
            .replay_with_trace(trace, |ctx| {
                ctx.sample(&prior)?;
                let theta_replay = ctx.trace().sites()[0].value;
                let likelihood_replay = normal(theta_replay, 0.5);
                ctx.observe(&likelihood_replay, 1.0)?;
                Ok(())
            })
            .unwrap();

        // Replay should preserve log probability for detailed balance
        assert_relative_eq!(updated_trace.total_log_prob(), initial_log_prob, epsilon = 1e-10);
    }

    /// Test reset functionality (preserves name mappings)
    #[test]
    fn test_reset() {
        let mut ctx = RAMContext::new();

        // Add some data with names
        ctx.sample_named("x", &normal(0.0, 1.0)).unwrap();
        ctx.observe(&normal(0.0, 1.0), 1.0).unwrap();

        // Reset
        ctx.reset();

        // Check everything was cleared except name mappings
        assert_eq!(ctx.log_prob(), 0.0);
        assert!(ctx.trace().sites().is_empty());
        assert!(ctx.parameter_order().is_empty());
        assert!(ctx.seen_addresses.is_empty());
        // name_to_addresses should be preserved for structure consistency
        assert!(!ctx.name_to_addresses.is_empty());
    }

    /// Test that Context trait is properly implemented
    #[test]
    fn test_context_trait_implementation() {
        let mut ctx = RAMContext::new();

        // Test Context trait methods directly
        let dist = normal(0.0, 1.0);
        let x = <RAMContext as Context>::sample(&mut ctx, &dist).unwrap();
        assert!(x.is_finite());

        <RAMContext as Context>::observe(&mut ctx, &dist, 1.0).unwrap();
        <RAMContext as Context>::factor(&mut ctx, -1.0).unwrap();

        // Named versions
        let y = <RAMContext as Context>::sample_named(&mut ctx, "param", &dist).unwrap();
        assert!(y.is_finite());

        <RAMContext as Context>::observe_named(&mut ctx, "data", &dist, 2.0).unwrap();
    }

    /// Test Send + Sync bounds for parallel RAM
    #[test]
    fn test_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}

        assert_send::<RAMContext>();
        assert_sync::<RAMContext>();
    }

    /// Test empty model
    #[test]
    fn test_empty_model() {
        let mut ctx = RAMContext::new();
        let trace = ctx.trace().clone();

        // Replay empty model
        let (updated_trace, ()) = ctx.replay_with_trace(trace, |_ctx| Ok(())).unwrap();

        assert!(
            (updated_trace.total_log_prob() - 0.0).abs() < f64::EPSILON,
            "Empty model should have 0 log prob"
        );
        assert!(updated_trace.sites().is_empty(), "Should have no sites");
    }

    /// Test numerical stability with extreme values
    #[test]
    fn test_numerical_stability() {
        let mut ctx = RAMContext::new();

        // Test with very small probabilities (large negative log probs)
        let dist = normal(0.0, 0.01); // Very narrow distribution
        ctx.observe(&dist, 10.0).unwrap(); // Very unlikely observation

        let log_prob = ctx.log_prob();
        assert!(log_prob.is_finite(), "Should handle extreme log probs");
        assert!(log_prob < -100.0, "Should be very negative");
    }
}
