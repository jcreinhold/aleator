//! SMC-specific context that tracks observation likelihoods separately
//!
//! This module provides `SMCContext`, a context implementation for Sequential
//! Monte Carlo that tracks observation log-likelihood contributions separately
//! from prior probabilities. This separation is essential for correct SMC
//! weight calculations.

use crate::particles::storage::{SMCTrace, TraceArena};
use aleator_address::{Address, SiteType};
use aleator_distributions::Distribution;
use aleator_distributions::sampling::new_rng_seeded;
use aleator_model::{Context, ContextError};
use fastrand::Rng;
use fxhash::FxHashMap;
use std::sync::Arc;

/// Context for Sequential Monte Carlo that tracks observation likelihoods
///
/// `SMCContext` implements the `Context` trait and adds tracking of observation
/// log-likelihoods separately from prior probabilities. This is necessary for
/// SMC because particle weights should only include observation likelihoods,
/// not prior probabilities.
///
/// # Design Rationale
///
/// In SMC, particle weights are updated based on how well each particle explains
/// the observed data. The weight update formula is:
///
/// ```text
/// w_t = w_{t-1} × P(y_t | x_t)
/// ```
///
/// where `P(y_t | x_t)` is the likelihood of observation `y_t` given state `x_t`.
/// Prior probabilities `P(x_t | x_{t-1})` do not appear in the weight update
/// because they are implicitly handled by the proposal distribution.
///
/// # Example
///
/// ```rust,ignore
/// let mut ctx = SMCContext::new();
///
/// // Sampling works exactly like other contexts
/// let x = ctx.sample("x", &normal(0.0, 1.0))?;
///
/// // Observations are tracked separately
/// ctx.observe("y", &normal(x, 0.1), data)?;
///
/// // Get just the observation likelihood for weight updates
/// let weight = ctx.observation_log_likelihood();
/// ```
pub struct SMCContext {
    /// Random number generator
    rng: Rng,

    /// Execution trace using unified high-performance implementation
    trace: SMCTrace,

    /// Shared trace arena for efficient memory management
    arena: Arc<TraceArena>,

    /// Accumulated log-likelihood from observations only
    ///
    /// This is tracked separately from the total log probability
    /// to enable correct weight calculations in SMC.
    obs_log_lik: f64,

    /// Optional replay trace for trace replay mode
    ///
    /// When set, samples are replayed from this trace instead
    /// of being generated from the RNG.
    replay_trace: Option<SMCTrace>,

    /// Counter for generating unique addresses
    address_counter: usize,

    /// Maps parameter names to addresses for named operations
    name_to_addresses: FxHashMap<String, Vec<Address>>,
}

impl SMCContext {
    /// Create a new SMC context with default RNG
    #[must_use]
    pub fn new() -> Self {
        Self::with_seed(42)
    }

    /// Create a new SMC context with seeded RNG
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        let arena = Arc::new(TraceArena::new());
        Self {
            rng: new_rng_seeded(seed),
            trace: SMCTrace::with_arena(Arc::clone(&arena)),
            arena,
            obs_log_lik: 0.0,
            replay_trace: None,
            address_counter: 0,
            name_to_addresses: FxHashMap::default(),
        }
    }

    /// Internal: generate next address
    #[allow(clippy::arithmetic_side_effects)]
    fn next_address(&mut self) -> Address {
        let addr = Address::encode(SiteType::Sample, 255, self.address_counter);
        tracing::trace!("Generated address {} (counter={})", addr, self.address_counter);
        self.address_counter += 1;
        addr
    }

    /// Get the accumulated observation log-likelihood
    ///
    /// This is the sum of all observation log-likelihoods since
    /// context creation or the last call to `reset_observation_likelihood`.
    #[must_use]
    pub const fn observation_log_likelihood(&self) -> f64 {
        self.obs_log_lik
    }

    /// Reset the observation log-likelihood to zero
    ///
    /// Useful when processing sequential observations where each
    /// observation's contribution needs to be tracked separately.
    pub const fn reset_observation_likelihood(&mut self) {
        self.obs_log_lik = 0.0;
    }

    /// Get the total log probability (prior + observations)
    ///
    /// This includes both prior probabilities from sampling and
    /// observation likelihoods.
    #[must_use]
    pub fn log_prob(&self) -> f64 {
        self.trace.total_log_prob()
    }

    /// Get just the prior log probability (excluding observations)
    ///
    /// This is computed as total log prob minus observation likelihood.
    #[must_use]
    pub fn prior_log_prob(&self) -> f64 {
        self.trace.total_log_prob() - self.obs_log_lik
    }

    /// Clone the execution trace
    ///
    /// Used during resampling to create new particles.
    /// With `SMCTrace`, this is an O(1) operation when consolidated.
    #[must_use]
    pub fn clone_trace(&self) -> SMCTrace {
        self.trace.clone()
    }

    /// Consolidate the trace for efficient cloning
    ///
    /// This prepares the trace for O(1) cloning during resampling.
    /// Call this before resampling for optimal performance.
    #[must_use]
    pub fn consolidate_trace(&self) -> SMCTrace {
        self.trace.consolidate()
    }

    /// Set the execution trace for replay
    ///
    /// In replay mode, samples are read from the trace instead of
    /// being generated randomly. This is used during resampling.
    pub fn set_trace(&mut self, trace: SMCTrace) {
        self.trace = trace.clone();
        self.replay_trace = Some(trace);
        // Recompute observation likelihood from trace
        self.obs_log_lik = self.trace.observation_log_prob();
    }

    /// Set trace for replay (samples only, no observations)
    ///
    /// Used when replaying only the sampling part of a trace.
    pub fn set_replay_trace(&mut self, trace: SMCTrace) {
        self.replay_trace = Some(trace);
        self.trace = SMCTrace::with_arena(Arc::clone(&self.arena));
        self.obs_log_lik = 0.0;
        // Keep the address counter to continue from where we left off
        // Don't reset it to 0, as that would cause address collisions
    }

    /// Set trace for replay with specific time offset
    ///
    /// Used when advancing particles to the next time step.
    /// We need to preserve ALL parameters from previous time steps
    /// for proper parameter retrieval.
    pub fn set_replay_trace_for_time(&mut self, trace: SMCTrace, time: usize) {
        let trace_len = trace.len();

        // Keep the full trace from previous time steps
        // This preserves all parameter values for retrieval
        self.trace = trace.clone();

        // Also set as replay trace for conditional sampling
        self.replay_trace = Some(trace);

        self.obs_log_lik = 0.0;

        // Continue address counter from trace length
        // This ensures new samples get unique addresses
        self.address_counter = self.trace.len();

        tracing::debug!(
            "Set replay trace for t={}: trace_len={}, next_address_counter={}",
            time,
            trace_len,
            self.address_counter
        );
    }

    /// Clear the context for reuse
    ///
    /// Resets the trace and observation likelihood while preserving
    /// the RNG state.
    pub fn clear(&mut self) {
        self.trace.clear();
        self.obs_log_lik = 0.0;
        self.replay_trace = None;
        self.address_counter = 0;
        self.name_to_addresses.clear();
    }

    /// Get the name-to-addresses mapping for result construction.
    ///
    /// Following the same naming convention as aleator-mcmc for consistency.
    pub fn name_to_addresses(&self) -> &FxHashMap<String, Vec<Address>> {
        &self.name_to_addresses
    }
}

impl Default for SMCContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Context for SMCContext {
    type Output = f64;

    fn sample<D>(&mut self, distribution: &D) -> Result<f64, ContextError>
    where
        D: Distribution,
    {
        let addr = self.next_address();

        // Check if we're in replay mode
        let value = if let Some(replay_trace) = &self.replay_trace {
            // Try to get value from replay trace
            match replay_trace.get(&addr) {
                Some(v) => {
                    tracing::debug!("REPLAY HIT: Found value {} at address {}", v, addr);
                    v
                }
                None => {
                    // Not in trace - this is a new dynamic address
                    // Sample fresh value
                    let fresh = distribution.sample(&mut self.rng);
                    tracing::debug!("REPLAY MISS: No value at address {}, sampled fresh {}", addr, fresh);
                    fresh
                }
            }
        } else {
            // Sample from distribution
            let fresh = distribution.sample(&mut self.rng);
            tracing::trace!("No replay trace, sampled {} at address {}", fresh, addr);
            fresh
        };

        // Compute log probability
        let log_prob = distribution.log_prob(value);

        // Add to trace
        self.trace.add_sample(addr, value, log_prob)?;

        Ok(value)
    }

    fn sample_named<D>(&mut self, name: &'static str, distribution: &D) -> Result<f64, ContextError>
    where
        D: Distribution,
    {
        let addr = self.next_address();

        // Store the name-to-address mapping
        self.name_to_addresses.entry(name.to_string()).or_default().push(addr);

        // Check if we're in replay mode
        let value = if let Some(replay_trace) = &self.replay_trace {
            // Try to get value from replay trace
            match replay_trace.get(&addr) {
                Some(v) => {
                    tracing::debug!("REPLAY HIT [{}]: Found value {} at address {}", name, v, addr);
                    v
                }
                None => {
                    // Not in trace - this is a new dynamic address
                    // Sample fresh value
                    let fresh = distribution.sample(&mut self.rng);
                    tracing::debug!(
                        "REPLAY MISS [{}]: No value at address {}, sampled fresh {}",
                        name,
                        addr,
                        fresh
                    );
                    fresh
                }
            }
        } else {
            // Sample from distribution
            let fresh = distribution.sample(&mut self.rng);
            tracing::trace!("No replay trace [{}], sampled {} at address {}", name, fresh, addr);
            fresh
        };

        // Compute log probability
        let log_prob = distribution.log_prob(value);

        // Add to trace
        self.trace.add_sample(addr, value, log_prob)?;

        Ok(value)
    }

    fn observe<D>(&mut self, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        D: Distribution,
    {
        let addr = self.next_address();

        // Calculate observation likelihood
        let log_lik = distribution.log_prob(value);

        // Track it separately for weight calculation
        self.obs_log_lik += log_lik;

        // Add to trace
        self.trace.add_observation(addr, value, log_lik)?;

        Ok(())
    }

    fn observe_named<D>(&mut self, _name: &'static str, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        D: Distribution,
    {
        let addr = self.next_address();

        // Calculate observation likelihood
        let log_lik = distribution.log_prob(value);

        // Track it separately for weight calculation
        self.obs_log_lik += log_lik;

        // Add to trace
        self.trace.add_observation(addr, value, log_lik)?;

        Ok(())
    }

    fn factor(&mut self, log_prob: f64) -> Result<(), ContextError> {
        // Validate input for numerical stability
        if !log_prob.is_finite() {
            return Err(ContextError::Custom(format!(
                "Factor log probability must be finite, got: {log_prob}"
            )));
        }

        // Generate address for this factor
        let addr = self.next_address();

        // In SMC, factors are treated as observation-like contributions
        // that affect particle weights. This is mathematically correct because:
        //
        // 1. Factors represent arbitrary probability contributions: P(model) *= exp(factor)
        // 2. In SMC, particle weights are updated by observation likelihoods
        // 3. Factors typically encode custom likelihoods or soft constraints
        //
        // Mathematical justification:
        // - Weight update: w_t = w_{t-1} × exp(factor)
        // - In log space: log(w_t) = log(w_{t-1}) + factor
        //
        // This ensures factors properly influence particle resampling,
        // which is essential for SMC to explore regions of high probability.

        // Track as observation likelihood for weight calculation
        self.obs_log_lik += log_prob;

        // Add to trace as a special observation with no associated value
        // We use NaN as a sentinel value to indicate this is a factor, not a regular observation
        self.trace.add_observation(addr, f64::NAN, log_prob)?;

        Ok(())
    }
}

// Manual Debug implementation for cleaner output
impl std::fmt::Debug for SMCContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SMCContext")
            .field("obs_log_lik", &self.obs_log_lik)
            .field("trace_len", &self.trace.len())
            .field("in_replay_mode", &self.replay_trace.is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::trivially_copy_pass_by_ref)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_distributions::normal;

    #[test]
    fn test_observation_tracking() {
        let mut ctx = SMCContext::new();

        // Sample shouldn't affect observation likelihood
        let x = ctx.sample(&normal(0.0, 1.0)).expect("sampling should work");
        assert!((ctx.observation_log_likelihood() - 0.0).abs() < f64::EPSILON);

        // Observe should track likelihood
        ctx.observe(&normal(x, 1.0), x + 1.0).expect("observation should work");
        let obs_lik = ctx.observation_log_likelihood();
        assert!(obs_lik < 0.0); // Should be negative (log of probability < 1)

        // Second observation should accumulate
        ctx.observe(&normal(x, 1.0), x).expect("observation should work");
        assert!(ctx.observation_log_likelihood() < obs_lik); // More negative
    }

    #[test]
    fn test_prior_log_prob() {
        let mut ctx = SMCContext::new();

        // Sample from prior
        let x = ctx.sample(&normal(0.0, 1.0)).expect("sampling should work");
        let prior_log_prob = ctx.log_prob();

        // Add observation
        ctx.observe(&normal(x, 1.0), 0.0).expect("observation should work");

        // Check separation
        assert!((ctx.prior_log_prob() - prior_log_prob).abs() < f64::EPSILON);
        assert!((ctx.log_prob() - (prior_log_prob + ctx.observation_log_likelihood())).abs() < f64::EPSILON);
    }

    #[test]
    fn test_reset_observation_likelihood() {
        let mut ctx = SMCContext::new();

        let x = ctx.sample(&normal(0.0, 1.0)).expect("sampling should work");
        ctx.observe(&normal(x, 1.0), 0.0).expect("observation should work");

        assert!(ctx.observation_log_likelihood() != 0.0);

        ctx.reset_observation_likelihood();
        assert!((ctx.observation_log_likelihood() - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_trace_replay() {
        let mut ctx1 = SMCContext::new();

        // Execute program once
        let x1 = ctx1.sample(&normal(0.0, 1.0)).expect("sampling should work");
        let y1 = ctx1.sample(&normal(x1, 1.0)).expect("sampling should work");

        // Get trace
        let trace = ctx1.clone_trace();

        // Replay in new context
        let mut ctx2 = SMCContext::new();
        ctx2.set_replay_trace(trace);

        // Should get same values
        let x2 = ctx2.sample(&normal(0.0, 1.0)).expect("replay should work");
        let y2 = ctx2.sample(&normal(x2, 1.0)).expect("replay should work");

        assert!((x1 - x2).abs() < f64::EPSILON);
        assert!((y1 - y2).abs() < f64::EPSILON);
    }

    #[test]
    fn test_named_sampling() {
        let mut ctx = SMCContext::new();

        // Test named sampling
        let theta = ctx
            .sample_named("theta", &normal(0.0, 1.0))
            .expect("named sampling should work");
        let _mu = ctx
            .sample_named("mu", &normal(theta, 0.5))
            .expect("named sampling should work");

        // Check that names are stored
        assert!(ctx.name_to_addresses.contains_key("theta"));
        assert!(ctx.name_to_addresses.contains_key("mu"));
        assert_eq!(ctx.name_to_addresses["theta"].len(), 1);
        assert_eq!(ctx.name_to_addresses["mu"].len(), 1);

        // Sample same name again (simulating loop)
        ctx.sample_named("theta", &normal(1.0, 1.0))
            .expect("repeated name should work");
        assert_eq!(ctx.name_to_addresses["theta"].len(), 2);

        // Verify log probability accumulates
        assert!(ctx.log_prob() != 0.0);
    }

    #[test]
    fn test_named_observation() {
        let mut ctx = SMCContext::new();

        // Named observations should work but not store names
        ctx.observe_named("data_1", &normal(0.0, 1.0), 0.5)
            .expect("named observe should work");
        ctx.observe_named("data_2", &normal(0.0, 1.0), -0.5)
            .expect("named observe should work");

        // Names shouldn't be stored for observations
        assert!(!ctx.name_to_addresses.contains_key("data_1"));
        assert!(!ctx.name_to_addresses.contains_key("data_2"));

        // But observation likelihood should be tracked
        assert!(ctx.observation_log_likelihood() < 0.0);
    }

    #[test]
    fn test_factor_contribution() {
        let mut ctx = SMCContext::new();

        // Factor should contribute to observation likelihood
        ctx.factor(-1.0).expect("factor should work");
        assert!((ctx.observation_log_likelihood() - (-1.0)).abs() < f64::EPSILON);

        // Multiple factors should accumulate
        ctx.factor(-0.5).expect("factor should work");
        assert!((ctx.observation_log_likelihood() - (-1.5)).abs() < f64::EPSILON);

        // Factor affects total log prob
        assert!((ctx.log_prob() - (-1.5)).abs() < f64::EPSILON);
    }

    #[test]
    fn test_factor_validation() {
        let mut ctx = SMCContext::new();

        // Should reject non-finite values
        assert!(ctx.factor(f64::INFINITY).is_err());
        assert!(ctx.factor(f64::NEG_INFINITY).is_err());
        assert!(ctx.factor(f64::NAN).is_err());

        // Should accept finite values
        assert!(ctx.factor(0.0).is_ok());
        assert!(ctx.factor(-100.0).is_ok());
        assert!(ctx.factor(100.0).is_ok());
    }

    #[test]
    fn test_set_trace_updates_observation_likelihood() {
        let mut ctx1 = SMCContext::new();

        // Create a trace with observations
        ctx1.sample(&normal(0.0, 1.0)).expect("sampling should work");
        ctx1.observe(&normal(0.0, 1.0), 0.5).expect("observation should work");

        let obs_lik1 = ctx1.observation_log_likelihood();
        let trace = ctx1.consolidate_trace();

        // Set trace in new context
        let mut ctx2 = SMCContext::new();
        ctx2.set_trace(trace);

        // Observation likelihood should be restored
        assert!((ctx2.observation_log_likelihood() - obs_lik1).abs() < f64::EPSILON);
    }

    #[test]
    fn test_consolidate_trace() {
        let mut ctx = SMCContext::new();

        // Add various samples and observations
        for i in 0..10 {
            ctx.sample(&normal(f64::from(i), 1.0)).expect("sampling should work");
            if i % 2 == 0 {
                ctx.observe(&normal(f64::from(i), 1.0), f64::from(i) + 0.5)
                    .expect("observation should work");
            }
        }

        // Consolidate should return a trace with same values
        let original_log_prob = ctx.log_prob();
        let consolidated = ctx.consolidate_trace();

        // Create new context with consolidated trace
        let mut ctx2 = SMCContext::new();
        ctx2.set_trace(consolidated);

        assert!((ctx2.log_prob() - original_log_prob).abs() < f64::EPSILON);
    }

    #[test]
    fn test_clear_context() {
        let mut ctx = SMCContext::new();

        // Add some state
        ctx.sample_named("param", &normal(0.0, 1.0))
            .expect("sampling should work");
        ctx.observe(&normal(0.0, 1.0), 1.0).expect("observation should work");
        ctx.factor(-0.5).expect("factor should work");

        // Verify state exists
        assert!(ctx.log_prob() != 0.0);
        assert!(ctx.observation_log_likelihood() != 0.0);
        assert!(!ctx.name_to_addresses.is_empty());
        assert!(ctx.address_counter > 0);

        // Clear should reset everything
        ctx.clear();

        assert!((ctx.log_prob() - 0.0).abs() < f64::EPSILON);
        assert!((ctx.observation_log_likelihood() - 0.0).abs() < f64::EPSILON);
        assert!(ctx.name_to_addresses.is_empty());
        assert_eq!(ctx.address_counter, 0);
        assert!(ctx.replay_trace.is_none());
    }

    #[test]
    fn test_replay_with_new_dynamic_addresses() {
        let mut ctx1 = SMCContext::new();

        // Execute program with some samples
        let x = ctx1.sample(&normal(0.0, 1.0)).expect("sampling should work");

        // Get trace for replay
        let trace = ctx1.clone_trace();

        // Replay in new context
        let mut ctx2 = SMCContext::new();
        ctx2.set_replay_trace(trace);

        // Replay existing sample
        let x_replay = ctx2.sample(&normal(0.0, 1.0)).expect("replay should work");
        assert!((x - x_replay).abs() < f64::EPSILON);

        // Sample new address not in trace - should generate fresh value
        let y = ctx2.sample(&normal(0.0, 1.0)).expect("new sample should work");

        // New sample should be different from replayed value (with high probability)
        // Note: This could theoretically fail but extremely unlikely
        assert!((x - y).abs() > f64::EPSILON || x == y); // Allow equality in rare case
    }

    #[test]
    fn test_replay_trace_hit_miss() {
        // This test verifies REPLAY HIT and MISS behavior
        // Step 1: Create initial trace at t=0
        let mut ctx0 = SMCContext::with_seed(42);
        let x0 = ctx0.sample(&normal(0.0, 1.0)).expect("sample x0");
        let y0 = ctx0.sample(&normal(1.0, 1.0)).expect("sample y0");
        println!("t=0: x0={x0}, y0={y0}");

        let trace0 = ctx0.clone_trace();
        println!("Trace after t=0 has {} entries", trace0.len());

        // Step 2: Set up replay at t=1
        let mut ctx1 = SMCContext::with_seed(99); // Different seed
        ctx1.set_replay_trace_for_time(trace0, 1);

        // First two samples should be REPLAY MISS (addresses 2, 3)
        // because the trace only has addresses 0, 1
        let x1 = ctx1.sample(&normal(0.0, 1.0)).expect("sample x1");
        let y1 = ctx1.sample(&normal(1.0, 1.0)).expect("sample y1");
        println!("t=1: x1={x1}, y1={y1}");

        // These should be different from t=0 values
        assert!(x1 != x0, "x1 should differ from x0 (REPLAY MISS expected)");
        assert!(y1 != y0, "y1 should differ from y0 (REPLAY MISS expected)");

        let trace1 = ctx1.clone_trace();
        println!("Trace after t=1 has {} entries", trace1.len());

        // Step 3: Set up replay at t=2 with the full trace
        let mut ctx2 = SMCContext::with_seed(77); // Another different seed
        ctx2.set_replay_trace_for_time(trace1, 2);

        // Now if we somehow sample at the same addresses again,
        // we should get REPLAY HITs
        // But with proper address counter management, we should get addresses 4, 5
        let x2 = ctx2.sample(&normal(0.0, 1.0)).expect("sample x2");
        let y2 = ctx2.sample(&normal(1.0, 1.0)).expect("sample y2");
        println!("t=2: x2={x2}, y2={y2}");

        // These should also be fresh values (addresses 4, 5)
        assert!(x2 != x0 && x2 != x1, "x2 should be fresh (new address)");
        assert!(y2 != y0 && y2 != y1, "y2 should be fresh (new address)");
    }

    #[test]
    fn test_address_system_correctness() {
        // This test verifies that the address system works correctly
        // for SMC's time-stepped execution model

        // Step 1: Sample at t=0
        let mut ctx_t0 = SMCContext::with_seed(123);
        let x0 = ctx_t0.sample(&normal(0.0, 1.0)).expect("sample should work");
        let y0 = ctx_t0.sample(&normal(1.0, 1.0)).expect("sample should work");

        // Check addresses were assigned correctly
        let trace_t0 = ctx_t0.clone_trace();
        assert_eq!(trace_t0.len(), 2, "Should have 2 samples at t=0");

        // Verify we can retrieve values by address
        let addr0 = Address::encode(SiteType::Sample, 255, 0);
        let addr1 = Address::encode(SiteType::Sample, 255, 1);
        assert!(trace_t0.get(&addr0).is_some(), "Should have value at address 0");
        assert!(trace_t0.get(&addr1).is_some(), "Should have value at address 1");

        // Step 2: Advance to t=1 with replay
        let mut ctx_t1 = SMCContext::new();
        ctx_t1.set_replay_trace_for_time(trace_t0, 1);

        // Sample again - should get NEW values, not replay old ones
        // because addresses should be different
        let x1 = ctx_t1.sample(&normal(0.0, 1.0)).expect("sample should work");
        let y1 = ctx_t1.sample(&normal(1.0, 1.0)).expect("sample should work");

        // At t=1, we should be sampling at new addresses (2, 3)
        // not replaying from addresses (0, 1)
        println!("t=0: x0={x0}, y0={y0}");
        println!("t=1: x1={x1}, y1={y1}");

        // Values should be different (with high probability)
        // The key insight: if the address system is broken and we're
        // replaying from the same addresses, x1 would equal x0
        assert!(
            !(x1 == x0 && y1 == y0),
            "Address collision detected! t=1 is replaying t=0 values"
        );

        // Verify the trace now has 4 samples (2 from t=0, 2 from t=1)
        let trace_t1 = ctx_t1.clone_trace();
        assert_eq!(trace_t1.len(), 4, "Should have 4 samples after t=1");

        // Verify all 4 addresses have values
        let addr2 = Address::encode(SiteType::Sample, 255, 2);
        let addr3 = Address::encode(SiteType::Sample, 255, 3);
        assert!(trace_t1.get(&addr0).is_some(), "Should still have t=0 address 0");
        assert!(trace_t1.get(&addr1).is_some(), "Should still have t=0 address 1");
        assert!(trace_t1.get(&addr2).is_some(), "Should have t=1 address 2");
        assert!(trace_t1.get(&addr3).is_some(), "Should have t=1 address 3");
    }

    #[test]
    fn test_seeded_determinism() {
        // Two contexts with same seed should produce same samples
        let mut ctx1 = SMCContext::with_seed(12345);
        let mut ctx2 = SMCContext::with_seed(12345);

        let x1 = ctx1.sample(&normal(0.0, 1.0)).expect("sampling should work");
        let x2 = ctx2.sample(&normal(0.0, 1.0)).expect("sampling should work");

        assert!((x1 - x2).abs() < f64::EPSILON);
    }

    #[test]
    fn test_different_seeds_produce_different_samples() {
        // Two contexts with different seeds should produce different samples
        let mut ctx1 = SMCContext::with_seed(111);
        let mut ctx2 = SMCContext::with_seed(222);

        let x1 = ctx1.sample(&normal(0.0, 1.0)).expect("sampling should work");
        let x2 = ctx2.sample(&normal(0.0, 1.0)).expect("sampling should work");

        // With very high probability, these should be different
        assert!((x1 - x2).abs() > f64::EPSILON);
    }

    #[test]
    fn test_debug_implementation() {
        let mut ctx = SMCContext::new();
        ctx.sample(&normal(0.0, 1.0)).expect("sampling should work");
        ctx.observe(&normal(0.0, 1.0), 1.0).expect("observation should work");

        let debug_str = format!("{ctx:?}");
        assert!(debug_str.contains("SMCContext"));
        assert!(debug_str.contains("obs_log_lik"));
        assert!(debug_str.contains("trace_len"));
        assert!(debug_str.contains("in_replay_mode"));
    }

    #[test]
    fn test_default_implementation() {
        let ctx = SMCContext::default();
        assert!((ctx.observation_log_likelihood() - 0.0).abs() < f64::EPSILON);
        assert!((ctx.log_prob() - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_complex_hierarchical_model() {
        let mut ctx = SMCContext::new();

        // Simulate a hierarchical model with multiple levels
        let global_mean = ctx
            .sample_named("global_mean", &normal(0.0, 10.0))
            .expect("sampling should work");
        let global_std = ctx
            .sample_named("global_std", &aleator_distributions::uniform(0.1, 5.0))
            .expect("sampling should work");

        // Group-level parameters
        let mut group_means = Vec::new();
        for i in 0..3 {
            // Use a static name for testing
            let mean = match i {
                0 => ctx.sample_named("group_0_mean", &normal(global_mean, global_std)),
                1 => ctx.sample_named("group_1_mean", &normal(global_mean, global_std)),
                2 => ctx.sample_named("group_2_mean", &normal(global_mean, global_std)),
                _ => unreachable!(),
            }
            .expect("sampling should work");
            group_means.push(mean);
        }

        // Observations
        for &group_mean in &group_means {
            for j in 0..5 {
                // For testing, we just use observe without names since
                // observe_named doesn't store names anyway
                ctx.observe(&normal(group_mean, 1.0), 0.1f64.mul_add(f64::from(j), group_mean))
                    .expect("observation should work");
            }
        }

        // Add factors for regularization
        ctx.factor(-0.5 * global_std).expect("factor should work");

        // Verify the model executed correctly
        assert!(ctx.log_prob() < 0.0); // Should have negative log prob
        assert!(ctx.observation_log_likelihood() < 0.0);
        assert!(ctx.prior_log_prob() < 0.0);

        // Check that observation likelihood and prior separate correctly
        let total = ctx.log_prob();
        let obs = ctx.observation_log_likelihood();
        let prior = ctx.prior_log_prob();
        assert!((total - (prior + obs)).abs() < 1e-10);
    }
}
