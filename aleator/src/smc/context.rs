//! SMC-specific context that tracks observation likelihoods separately
//!
//! This module provides `SMCContext`, a thin wrapper around `Context` that
//! intercepts observation calls to track their log-likelihood contributions
//! separately from prior probabilities. This separation is essential for
//! correct SMC weight calculations.

use crate::core::ContextError;
use crate::core::IntoAddress;
use crate::metropolis_hastings::context::MCMCContext;
use crate::metropolis_hastings::trace::ExecutionTrace;
use aleator_core::distributions::Distribution;

/// Context for Sequential Monte Carlo that tracks observation likelihoods
///
/// `SMCContext` wraps the standard `Context` and adds tracking of observation
/// log-likelihoods separately from prior probabilities. This is necessary for
/// SMC because particle weights should only include observation likelihoods,
/// not prior probabilities.
///
/// # Example
///
/// ```rust,ignore
/// let mut ctx = SMCContext::new();
///
/// // Sampling works exactly like Context
/// let x = ctx.sample("x", &normal(0.0, 1.0))?;
///
/// // Observations are tracked separately
/// ctx.observe("y", &normal(x, 0.1), data)?;
///
/// // Get just the observation likelihood
/// let weight = ctx.observation_log_likelihood();
/// ```
pub struct SMCContext {
    /// The underlying context for trace and RNG management
    inner: MCMCContext,

    /// Accumulated log-likelihood from observations only
    obs_log_lik: f64,
}

impl SMCContext {
    /// Create a new SMC context with default RNG
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: MCMCContext::new(),
            obs_log_lik: 0.0,
        }
    }

    /// Create a new SMC context with seeded RNG
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        Self {
            inner: MCMCContext::with_seed(seed),
            obs_log_lik: 0.0,
        }
    }

    /// Sample from a distribution
    ///
    /// This passes through directly to the underlying context.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying context sample fails.
    pub fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        self.inner.sample(address, distribution)
    }

    /// Observe a value from a distribution
    ///
    /// This records the observation in the underlying context AND
    /// tracks the log-likelihood contribution separately for weight calculation.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying context observe fails.
    pub fn observe<A, D>(&mut self, address: A, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        // Calculate observation likelihood
        let log_lik = distribution.log_prob(value);

        // Track it separately
        self.obs_log_lik += log_lik;

        // Also record in underlying context
        self.inner.observe(address, distribution, value)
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
    pub const fn log_prob(&self) -> f64 {
        self.inner.log_prob()
    }

    /// Get just the prior log probability (excluding observations)
    ///
    /// This is computed as total log prob minus observation likelihood.
    #[must_use]
    pub fn prior_log_prob(&self) -> f64 {
        self.inner.log_prob() - self.obs_log_lik
    }

    /// Clone the execution trace
    #[must_use]
    pub fn clone_trace(&self) -> ExecutionTrace {
        self.inner.clone_trace()
    }

    /// Set the execution trace for replay
    pub fn set_trace(&mut self, trace: ExecutionTrace) {
        self.inner.set_trace(trace);
        // Note: This includes observations, so obs_log_lik may be incorrect
        // Users should call reset_observation_likelihood() if needed
    }

    /// Set trace for replay (samples only, no observations)
    pub fn set_replay_trace(&mut self, trace: ExecutionTrace) {
        self.inner.set_replay_trace(trace);
        self.obs_log_lik = 0.0; // No observations in replay mode
    }

    /// Create from existing context
    ///
    /// Useful for converting a regular Context to `SMCContext`.
    /// Note: The observation likelihood will be set to 0.
    #[must_use]
    pub const fn from_context(context: MCMCContext) -> Self {
        Self {
            inner: context,
            obs_log_lik: 0.0,
        }
    }

    /// Get reference to inner context
    ///
    /// Useful for operations that don't need SMC-specific tracking.
    #[must_use]
    pub const fn inner(&self) -> &MCMCContext {
        &self.inner
    }

    /// Get mutable reference to inner context
    ///
    /// Warning: Direct modifications may break observation tracking.
    pub const fn inner_mut(&mut self) -> &mut MCMCContext {
        &mut self.inner
    }
}

impl Default for SMCContext {
    fn default() -> Self {
        Self::new()
    }
}

// Manual Debug implementation since Context doesn't implement Debug
impl std::fmt::Debug for SMCContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SMCContext")
            .field("obs_log_lik", &self.obs_log_lik)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]

    use super::*;
    use aleator_core::distributions::normal;

    #[test]
    fn test_observation_tracking() {
        let mut ctx = SMCContext::new();

        // Sample shouldn't affect observation likelihood
        let x = ctx.sample("x", &normal(0.0, 1.0)).expect("sampling should work");
        assert!((ctx.observation_log_likelihood() - 0.0).abs() < f64::EPSILON);

        // Observe should track likelihood
        ctx.observe("y", &normal(x, 1.0), x + 1.0)
            .expect("observation should work");
        let obs_lik = ctx.observation_log_likelihood();
        assert!(obs_lik < 0.0); // Should be negative (log of probability < 1)

        // Second observation should accumulate
        ctx.observe("y2", &normal(x, 1.0), x).expect("observation should work");
        assert!(ctx.observation_log_likelihood() < obs_lik); // More negative
    }

    #[test]
    fn test_prior_log_prob() {
        let mut ctx = SMCContext::new();

        // Sample from prior
        let x = ctx.sample("x", &normal(0.0, 1.0)).expect("sampling should work");
        let prior_log_prob = ctx.log_prob();

        // Add observation
        ctx.observe("y", &normal(x, 1.0), 0.0).expect("observation should work");

        // Check separation
        assert!((ctx.prior_log_prob() - prior_log_prob).abs() < f64::EPSILON);
        assert!((ctx.log_prob() - (prior_log_prob + ctx.observation_log_likelihood())).abs() < f64::EPSILON);
    }

    #[test]
    fn test_reset_observation_likelihood() {
        let mut ctx = SMCContext::new();

        let x = ctx.sample("x", &normal(0.0, 1.0)).expect("sampling should work");
        ctx.observe("y", &normal(x, 1.0), 0.0).expect("observation should work");

        assert!(ctx.observation_log_likelihood() != 0.0);

        ctx.reset_observation_likelihood();
        assert!((ctx.observation_log_likelihood() - 0.0).abs() < f64::EPSILON);
    }
}
