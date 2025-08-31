//! SMC-specific context that tracks observation likelihoods separately
//!
//! This module provides `SMCContext`, a context implementation for Sequential
//! Monte Carlo that tracks observation log-likelihood contributions separately
//! from prior probabilities. This separation is essential for correct SMC
//! weight calculations.

use crate::particles::storage::{SMCTrace, TraceArena, TraceGenerator};
use aleator_address::IntoAddress;
use aleator_distributions::Distribution;
use aleator_distributions::sampling::new_rng_seeded;
use aleator_model::{Context, ContextError};
use fastrand::Rng;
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
        }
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
    }

    /// Set a trace for replay with a custom generator.
    ///
    /// The generator will provide values for addresses not present in the original trace.
    pub fn set_replay_trace_with_generator(&mut self, mut trace: SMCTrace, generator: Box<dyn TraceGenerator>) {
        trace.set_generator(generator);
        self.replay_trace = Some(trace);
        self.trace = SMCTrace::with_arena(Arc::clone(&self.arena));
        self.obs_log_lik = 0.0;
    }

    /// Clear the context for reuse
    ///
    /// Resets the trace and observation likelihood while preserving
    /// the RNG state.
    pub fn clear(&mut self) {
        self.trace.clear();
        self.obs_log_lik = 0.0;
        self.replay_trace = None;
    }
}

impl Default for SMCContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Context for SMCContext {
    fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let addr = address.into_address();

        // Check if we're in replay mode
        let value = if let Some(replay_trace) = &self.replay_trace {
            // Try to get value from replay trace
            match replay_trace.get(&addr) {
                Some(v) => v,
                None => {
                    // Not in trace - this is a new dynamic address
                    // Sample fresh value
                    distribution.sample(&mut self.rng)
                }
            }
        } else {
            // Sample from distribution
            distribution.sample(&mut self.rng)
        };

        // Compute log probability
        let log_prob = distribution.log_prob(value);

        // Add to trace
        self.trace.add_sample(addr, value, log_prob)?;

        Ok(value)
    }

    fn observe<A, D>(&mut self, address: A, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let addr = address.into_address();

        // Calculate observation likelihood
        let log_lik = distribution.log_prob(value);

        // Track it separately for weight calculation
        self.obs_log_lik += log_lik;

        // Add to trace
        self.trace.add_observation(addr, value, log_lik)?;

        Ok(())
    }

    fn factor<A>(&mut self, address: A, log_prob: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
    {
        // Validate input for numerical stability
        if !log_prob.is_finite() {
            return Err(ContextError::Custom(format!(
                "Factor log probability must be finite, got: {log_prob}"
            )));
        }

        let addr = address.into_address();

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
    #![allow(clippy::expect_used)]

    use super::*;
    use aleator_address::auto;
    use aleator_distributions::normal;

    #[test]
    fn test_observation_tracking() {
        let mut ctx = SMCContext::new();

        // Sample shouldn't affect observation likelihood
        let x = ctx.sample(auto(), &normal(0.0, 1.0)).expect("sampling should work");
        assert!((ctx.observation_log_likelihood() - 0.0).abs() < f64::EPSILON);

        // Observe should track likelihood
        ctx.observe(auto(), &normal(x, 1.0), x + 1.0)
            .expect("observation should work");
        let obs_lik = ctx.observation_log_likelihood();
        assert!(obs_lik < 0.0); // Should be negative (log of probability < 1)

        // Second observation should accumulate
        ctx.observe(auto(), &normal(x, 1.0), x)
            .expect("observation should work");
        assert!(ctx.observation_log_likelihood() < obs_lik); // More negative
    }

    #[test]
    fn test_prior_log_prob() {
        let mut ctx = SMCContext::new();

        // Sample from prior
        let x = ctx.sample(auto(), &normal(0.0, 1.0)).expect("sampling should work");
        let prior_log_prob = ctx.log_prob();

        // Add observation
        ctx.observe(auto(), &normal(x, 1.0), 0.0)
            .expect("observation should work");

        // Check separation
        assert!((ctx.prior_log_prob() - prior_log_prob).abs() < f64::EPSILON);
        assert!((ctx.log_prob() - (prior_log_prob + ctx.observation_log_likelihood())).abs() < f64::EPSILON);
    }

    #[test]
    fn test_reset_observation_likelihood() {
        let mut ctx = SMCContext::new();

        let x = ctx.sample(auto(), &normal(0.0, 1.0)).expect("sampling should work");
        ctx.observe(auto(), &normal(x, 1.0), 0.0)
            .expect("observation should work");

        assert!(ctx.observation_log_likelihood() != 0.0);

        ctx.reset_observation_likelihood();
        assert!((ctx.observation_log_likelihood() - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_trace_replay() {
        let mut ctx1 = SMCContext::new();

        // Execute program once
        let x1 = ctx1.sample("x", &normal(0.0, 1.0)).expect("sampling should work");
        let y1 = ctx1.sample("y", &normal(x1, 1.0)).expect("sampling should work");

        // Get trace
        let trace = ctx1.clone_trace();

        // Replay in new context
        let mut ctx2 = SMCContext::new();
        ctx2.set_replay_trace(trace);

        // Should get same values
        let x2 = ctx2.sample("x", &normal(0.0, 1.0)).expect("replay should work");
        let y2 = ctx2.sample("y", &normal(x2, 1.0)).expect("replay should work");

        assert!((x1 - x2).abs() < f64::EPSILON);
        assert!((y1 - y2).abs() < f64::EPSILON);
    }
}
